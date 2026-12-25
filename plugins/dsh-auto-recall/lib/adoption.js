import { humanTurnId } from './human-turn.js';
import { continuity, currentTurnRestricted, matchesTurnEvent, messageIdOf, protectedIds } from './group-turn.js';
import { preflightGate } from './auth-gate.js';
import { saidAt } from './assistant-replies.js';
import { randomUUID } from 'node:crypto';
import { getMessageSourceKind } from '../conversation.js';
import { fingerprint, findLatestUserTurn, originalText, validatedSessionId } from './message.js';
import { guardContextText } from './injection-format.js';

const expired = '[memory result expired]';
const PENDING_TTL_MS = 90_000;
const COOLDOWN_MS = 900_000;
const COOLDOWN_TURNS = 8;
function alreadyExpired(block) {
  if (block.type === 'text') return block.text === expired && Object.keys(block).length === 2;
  if (block.type !== 'tool-result' && block.role !== 'tool') return false;
  // A sentinel in one field must not mask another copy of the original body.
  const fields = ['output','result','content','text','evidence','coldMatches'].filter(key => Object.hasOwn(block,key));
  if (fields.length !== 1) return false;
  const output = block[fields[0]];
  return output === expired || (output?.type === 'text' && output.value === expired && Object.keys(output).length === 2);
}

export function admission(exposure, text, sid, turn, attempt = 1) {
  const policy = exposure?.policy;
  return {
    profile_id: policy?.profile_id,
    identity_scope: policy?.identity_scope,
    binding_epoch: policy?.binding_epoch,
    session_id: sid,
    current_user_text: text,
    said_at: saidAt(turn, 0) || null,
    requestId: randomUUID(),
    turnId: humanTurnId(turn),
    attempt,
    authVersion: policy?.authVersion,
    recallCacheKey: exposure?.recallCacheKey,
    policyVersion: policy?.authVersion,
    defer_confirmation: true,
  };
}

const successfulEnds = new Set(['completed', 'stop', 'end_turn', 'tool-calls', 'tool_calls']);
const failures = new Set(['abort', 'aborted', 'error', 'failed', 'cancelled', 'canceled', 'timeout', 'refused', 'refusal', 'interrupted']);
function observeOutput(state, event) {
  const part = event?.chunk ?? event;
  if (!part || state.finish) { state.failed = true; return; }
  const reasons = [part.reason, part.outcome, part.finishReason, part.status]
    .filter(v => v != null).map(v => v.kind ?? v);
  if (part.error || part.aborted || part.cancelled || part.refused || part.suppressed || part.interrupted
      || event?.aborted || failures.has(event?.type)
      || failures.has(part.type) || reasons.some(r => failures.has(r))) state.failed = true;
  if (part.type === 'finish') {
    if (!(part.reason ?? part.outcome ?? part.finishReason) || !reasons.every(r => successfulEnds.has(r))) state.failed = true;
    else state.finish = reasons[0];
  }
  if (['text-delta', 'text', 'assistant-text', 'assistant/message'].includes(part.type)
      && !part.hidden && (!part.role || part.role === 'assistant')) {
    const content = part.data?.message?.content ?? part.content;
    const delta = part.text ?? part.delta ?? (Array.isArray(content)
      ? content.filter(b => b?.type === 'text' && !b.hidden).map(b => b.text).join('') : content);
    if (typeof delta === 'string' && state.text.length < 8)
      state.text += delta.replace(/[\s\p{Cf}]/gu, '').slice(0, 8-state.text.length);
  }
  if (part.isError || part.ok === false || part.success === false) return;
  if (part.type === 'tool-call-delta' || (part.type === 'block-end' && part.block?.type === 'tool-call')) state.tool = true;
  if (['tool-result', 'step/end', 'finish-step'].includes(part.type)
      && (part.type === 'tool-result' || part.success || reasons.some(r => successfulEnds.has(r)))) {
    const output = part.output ?? part.result;
    if (typeof output === 'string' ? output.trim() : output && !output.error && output.ok !== false
        && Object.keys(output).length) state.tool = true;
  }
}

// Session logs may be replayed without pre-step. Keep the payload only in RAM.
export function createAdoption({ctx,runtimeConfig:config,counters,resolveMoodExposure,createUserMessage,matchesPrivateKeyword,getWorker}) {
  const pending = new Map();
  const observed = new Map();
  // The clock advances on human turns, including turns without retrieval.
  // Only successful adoption writes a memory ID.
  const delivered = new Map();
  function history(sid, generation) {
    let entry = delivered.get(sid);
    if (!entry || entry.generation !== generation) {
      entry = { generation, turn: 0, ids: new Map() };
      delivered.set(sid, entry);
      if (delivered.size > 128) delivered.delete(delivered.keys().next().value);
    }
    return entry;
  }
  function deliveryScope(worker, exposure, result, allowPrivate) {
    const policy = exposure.policy;
    return JSON.stringify([counters.privacyRevision, exposure.recallCacheKey, exposure.authVersion,
      policy?.profile_id, policy?.identity_scope, policy?.binding_epoch, policy?.forgetEpoch,
      worker?.getForgetEpoch?.(), result?.forgetEpoch, allowPrivate, exposure.workLocked]);
  }
  function recentIds(sid, worker, exposure, result, allowPrivate) {
    const entry = delivered.get(sid);
    if (!entry) return;
    if (entry.worker !== worker || exposure.privateMode || exposure.shielded
        || exposure.noTrace || worker?.isForgetFrozen?.()
        || entry.scope !== deliveryScope(worker, exposure, result, allowPrivate)) {
      entry.ids.clear();
      return;
    }
    const now = Date.now();
    for (const [id, hit] of entry.ids) {
      if (hit.until <= now || entry.turn - hit.turn >= COOLDOWN_TURNS) entry.ids.delete(id);
    }
    if (entry.ids.size) return new Set(entry.ids.keys());
  }
  function rememberDelivery(sid, x) {
    const entry = delivered.get(sid);
    if (!entry || x.remembered || x.turnRequest?.clock !== entry.turn
        || x.turnRequest.generation !== entry.generation) return;
    x.remembered = true;
    const { worker, exposure, result, params } = x;
    if (!result || !x.ids?.length) return;
    recentIds(sid, worker, exposure, result, params.allow_private);
    entry.worker = worker;
    entry.scope = deliveryScope(worker, exposure, result, params.allow_private);
    const hit = { turn: entry.turn, until: Date.now() + COOLDOWN_MS };
    for (const id of x.ids) entry.ids.set(id, hit);
  }
  function track(sid, fp, request, { anonymous, noTrace } = {}) {
    if (noTrace) delivered.delete(sid);
    else {
      const entry = history(sid, request.generation);
      const userId = request.userId ?? fp;
      if (entry.userId !== userId) {
        entry.userId = userId;
        entry.turn++;
      }
      request.clock = entry.turn;
    }
    observed.set(sid, {fp, request, anonymous});
    if (observed.size > 128) observed.delete(observed.keys().next().value);
  }
  function stage(value) {
    if (value.params == null) value = { ...value, params: {} };
    if (!Object.hasOwn(value, 'worker')) value = { ...value, worker: getWorker?.() };
    const sid = value.sessionId;
    const current = (pending.get(sid) || []).filter(x => x.fp === value.fp && x.until > Date.now());
    if (value.params.requestId && current.some(x => x.sent && x.params.requestId === value.params.requestId && x.toolCallId === value.toolCallId)) return;
    const list = current.filter(x => x.active || value.active);
    if (value.active && list.some(x => x.active && x.params.requestId === value.params.requestId && x.toolCallId === value.toolCallId && x.rendered === value.rendered)) return;
    pending.set(sid, [...list, { ...value, exposure:{...value.exposure}, revision:counters.privacyRevision,
      forgetEpoch:value.result?.forgetEpoch ?? value.worker?.getForgetEpoch?.(), until:Date.now()+PENDING_TTL_MS }].slice(-5));
    if (pending.size > 128) pending.delete(pending.keys().next().value);
  }
  ctx.on('session/event', (session,e,replay) => {
    if (!replay && e?.type === 'turn/end') {
      const sid = validatedSessionId(session?.id);
      const req = observed.get(sid)?.request ?? pending.get(sid)?.at(-1)?.turnRequest;
      if (!sid || !matchesTurnEvent(req, session, e)) return;
      pending.delete(sid);
      const entry = delivered.get(sid);
      if (entry && observed.get(sid)?.anonymous) delete entry.userId;
      observed.delete(sid);
    }
  }, {global:true});
  const enabled = () => config.enabled && !config.paused && !config.privateMode && !config.shadow;
  function restrict(sid, request) {
    pending.delete(sid);
    observed.set(sid, { request });
  }
  function blocked(sid, turn, request = observed.get(sid)?.request, generation = request?.generation) {
    return !sid || currentTurnRestricted(ctx, sid, request, messageIdOf(turn), protectedIds(ctx, sid, generation));
  }
  function valid(x,sid,turn) {
    const tracked = observed.get(sid)?.request;
    if (x.sessionId !== sid || x.turnRequest?.groupRestricted || x.requestCurrent?.() === false
        || (x.active && tracked && !tracked.ended && tracked !== x.turnRequest)
        || blocked(sid, turn, x.turnRequest, x.generation) || (getWorker && getWorker() !== x.worker)) return false;
    if (!turn || !enabled() || x.until <= Date.now() || x.fp !== fingerprint(turn) || x.revision !== counters.privacyRevision
        || x.turnRequest?.generationCurrent?.() === false
        || getMessageSourceKind(turn) !== (x.autonomous ? x.turnKind : 'user')
        || matchesPrivateKeyword(originalText(turn)) || x.worker?.isForgetFrozen?.()
        || x.forgetEpoch != null && x.worker?.getForgetEpoch && x.worker.getForgetEpoch() !== x.forgetEpoch
        || x.params.turnId != null && humanTurnId(turn) !== String(x.params.turnId)) return false;
    const current = resolveMoodExposure(sid, { readOnly: true });
    if (!current || typeof current !== 'object' || current.unavailable || current.privateMode) return false;
    const moodScoped = current.hasMoodPlugin === true || x.exposure.hasMoodPlugin === true
      || 'policy' in current || 'policy' in x.exposure;
    return (!moodScoped || preflightGate(current, config) !== 'unavailable')
      && current.recallCacheKey === x.exposure.recallCacheKey && current.authVersion === x.exposure.authVersion
      && ['noTrace','shielded','workLocked'].every(k=>!!current[k]===!!x.exposure[k])
      && ['profile_id','identity_scope','binding_epoch'].every(k=>x.params[k]==null || x.params[k]===current.policy?.[k]);
  }
  ctx.on('llm/stream', (options,next) => {
    if (!Array.isArray(options?.messages)) return next();
    const sid = validatedSessionId(options.sessionId);
    const {message:turn,index:turnIndex} = findLatestUserTurn(options.messages);
    const restricted = blocked(sid, turn);
    const allowed = (options.purpose ? [] : pending.get(sid) || []).filter(x => !options.signal?.aborted && !restricted && valid(x,sid,turn));
    const auto = allowed.find(x => !x.active);
    const adopted = [];
    const calls = new Set();
    const retained = new Map();
    let changed = false;
    let historicalCleanup = true;
    const messages = [];
    for (const [index,m] of options.messages.entries()) {
      if (getMessageSourceKind(m) === 'auto-recall') {
        if (index >= turnIndex) historicalCleanup = false;
        if (auto?.message === m) { messages.push(m); adopted.push(auto); }
        else changed = true;
        continue;
      }
      if (m.role === 'assistant' && Array.isArray(m.content)) {
        for (const b of m.content) if (b.type==='tool-call' && (b.toolName ?? b.name)==='dsh_memory_search') {
          // Desktop uses id on the call block and toolCallId on the result message.
          const id = b.id ?? b.toolCallId;
          if (id!=null) calls.add(id);
        }
      }
      if (m.role === 'tool' || m.type === 'tool-result' || m.content?.some?.(b=>b.type==='tool-result')) {
        const filter = b => {
          const callId = b.toolCallId ?? b.tool_call_id ?? m.toolCallId ?? m.tool_call_id;
          const name = b.toolName ?? b.name ?? m.toolName ?? m.name;
          if ((name && name!=='dsh_memory_search') || alreadyExpired(b)) return b;
          const payload = b.output ?? b.result ?? b.text ?? b.content;
          const value = payload?.value ?? payload;
          let data = value;
          if (typeof data==='string') {
            try { data=JSON.parse(data); } catch { data=null; }
          }
          const requestId = b.requestId ?? m.requestId;
          const resultId = data?.requestId;
          const rows = [...(Array.isArray(data?.evidence)?data.evidence:[]),
            ...(Array.isArray(data?.coldMatches)?data.coldMatches:[])];
          if (data?.status === 'disabled' && Object.keys(data).length === 1) return b;
          if (!rows.length && ['no_match','blocked','invalid_query','already_loaded','timeout','unavailable','limit_reached'].includes(data?.status)) return b;
          const hit = allowed.find(x=>{
            if (!x.active || index<=turnIndex || [b.turnId,m.turnId,data?.turnId]
                .some(id=>id!=null && String(id)!==String(x.params.turnId))) return false;
            if (resultId!=null && resultId!==x.params.requestId) return false;
            // Compaction can remove rows or fields. It cannot introduce another result's IDs.
            if (x.bodies && rows.some(row=>row?.archive_id!=null
              ? !x.bodies.some(body=>body.archiveId===row.archive_id)
              : row?.id!=null && !x.bodies.some(body=>body.chunk===row.id))) return false;
            if (requestId!=null && requestId!==x.hostRequestId && requestId!==x.params.requestId) return false;
            if (callId!=null && x.toolCallId!=null && x.toolCallId!==callId) return false;
            return resultId!=null || requestId!=null || (callId!=null && x.toolCallId===callId)
              || (x.toolCallId==null && value===x.rendered);
          });
          if (hit) {
            adopted.push(hit);
            if (hit.bodies) {
              const present = body => rows.some(row=>row?.text===body.text && (body.archiveId!=null
                ? row.archive_id===body.archiveId : row.id===body.chunk))
                || !data && typeof value==='string' && value.includes(body.text);
              const kept = hit.bodies.filter(present);
              retained.set(hit,{mem_ids:hit.ids.filter(id=>kept.some(x=>x.id===id)),
                archive_ids:hit.archiveIds.filter(id=>kept.some(x=>x.archiveId===id))});
            }
            return b;
          }
          if (!name && !calls.has(callId) && !rows.length) return b;
          historicalCleanup = false;
          changed=true;
          if (b.type==='tool-result') {
            const {output,result,content,text,evidence,coldMatches,...meta} = b;
            return {...meta,...(output!==undefined ? {output:{type:'text',value:expired}} : {result:expired})};
          }
          return b===m ? {role:m.role,toolCallId:callId,content:[{type:'text',text:expired}]} : {type:'text',text:expired};
        };
        if (Array.isArray(m.content) && m.type !== 'tool-result') {
          let content;
          for (const [i,block] of m.content.entries()) {
            if (block.type !== 'tool-result' && m.role !== 'tool') continue;
            const replacement = filter(block);
            if (replacement === block) continue;
            content ??= m.content.slice();
            content[i] = replacement;
          }
          messages.push(content ? {...m,content} : m);
        } else messages.push(filter(m));
        continue;
      }
      messages.push(m);
    }
    if (auto && !adopted.includes(auto)) {
      auto.message ??= createUserMessage({source:{kind:'auto-recall'},content:[{type:'text',text:guardContextText(auto.text)}]});
      messages.splice(messages.indexOf(turn)+1,0,auto.message);
      adopted.push(auto);
      changed = true;
    }
    const tracked = observed.get(sid);
    if (!restricted && !options.purpose && turn && tracked?.fp === fingerprint(turn)) {
      tracked.request.streamObserved = true;
      // Marker names appear in ordinary system instructions. Only inspect
      // trusted sources or complete injected envelopes, never arbitrary fields.
      const injected = messages.some(m => {
        const kind = getMessageSourceKind(m);
        if (kind !== 'auto-recall' && m.role !== 'system') return false;
        const text = originalText(m);
        return /^<!--\s*dsh-memory:(?:auto-recall|hot-fallback)\s*-->[ \t]*\r?\n\s*\S/mu.test(text);
      });
      if (adopted.some(x => x.active || x.ids?.length) || injected) {
        tracked.request.restricted = true;
      }
    }
    const clone = changed ? { ...options, messages } : options;
    let downstream;
    if (changed) {
      const llm = ctx.get?.('llm') ?? ctx.llm;
      if (historicalCleanup && !adopted.length && (llm?.stream || Object.isFrozen(options))) continuity(ctx)?.registerTrustedStreamClone?.(options, clone);
      if (llm?.stream) downstream = llm.stream(clone);
      else if (Object.isFrozen(options)) downstream = next(clone);
      else { options.messages = messages; downstream = next(); }
    } else downstream = next();
    if (!adopted.length || !downstream?.[Symbol.asyncIterator]) return downstream;
    return (async function* () {
      const state = { text: '', tool: false, failed: false, finish: null };
      for await (const event of downstream) {
        observeOutput(state, event);
        yield event;
      }
      // A thrown stream or early iterator return never reaches this commit point.
      const visible = state.text;
      if (options.signal?.aborted || state.failed || !state.finish
          || (!state.tool && (!visible || /^<no_op/iu.test(visible)))) return;
      for (const x of new Set(adopted)) {
        if (x.sent || x.autonomous || !valid(x,sid,findLatestUserTurn(clone.messages).message) || !pending.get(sid)?.includes(x)) continue;
        if (!x.active && !x.exposure.noTrace && !x.exposure.shielded) {
          rememberDelivery(sid,x);
        }
        if (!x.result?.binding || !x.result?.confirmation_id || x.exposure.noTrace) continue;
        const {binding,confirmation_id} = x.result;
        const ids = retained.get(x) ?? {mem_ids:x.ids,archive_ids:x.archiveIds||[]};
        if (!ids.mem_ids.length && !ids.archive_ids.length) continue;
        const confirmation={...x.params,...binding,confirmation_id,...ids,
          delivery_outcome:state.finish, delivered_output:true};
        x.sent = true;
        let ack;
        try { ack=Promise.resolve(x.worker.call('recall.confirm',confirmation,500)).catch(()=>null); }
        catch { continue; }
        if (x.turnRequest?.light && confirmation.association_mid===x.turnRequest.light.mid) {
          x.turnRequest.mention=()=>ack.then(result=>{
            if (result?.confirmed && valid(x,sid,turn)) return x.worker.call('recall.confirm',
              {...confirmation,association_mentioned:true},500);
          }).catch(()=>{});
        }
      }
    })();
  },{global:true});
  return {stage,track,restrict,recentIds,clear:()=>{ pending.clear(); observed.clear(); delivered.clear(); }};
}
