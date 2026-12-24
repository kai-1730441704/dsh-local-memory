import { isDeepStrictEqual } from 'node:util';
import { canDisclose, matchesScope } from './exposure.js';
import { compactStream } from './compaction.js';
import { maskCheckpoint } from './privacy.js';
import { CAPSULE_NAME, staleCapsule, requestHasCapsule, veilContinuity } from '../capsule.js';
import { assistantCompleted, eventMessage } from '../runtime.js';
import { messageText } from '../sanitizer.js';
import { fallbackIsAgentLoopRequest, isNoOpAssistant, pending } from './rules.js';

function rank(message) {
  const source = message?.source;
  if (source?.kind !== 'runtime-context') return;
  if (!source.plugin) return -1;
  return source.plugin === 'dsh-continuity' ? 0 : 1;
}

const lastHuman = ms => ms.findLastIndex(m => m?.role === 'user' && ['user', 'user-question-reply'].includes(m.source?.kind ?? 'user'));

function samePrefix(before, after, key) {
  let i = 0;
  for (const m of before.slice(0, lastHuman(before) + 1)) {
    const n = after[i], clean = m !== n && rank(m) != null ? veilContinuity([m])[0] : m;
    if (!clean || m !== n && (m.source?.kind === 'auto-recall' || rank(m) != null && m.source.plugin === 'dsh-auto-recall')) continue;
    if (m !== n && (rank(m) != null ? clean === m || !isDeepStrictEqual(clean, n)
      : !m.id || m.id !== n?.id || m.role !== n.role || m.source?.kind !== n.source?.kind || m.source?.rpcId !== n.source?.rpcId
        || !isDeepStrictEqual(m.content, n.content) || !isDeepStrictEqual(m.text, n.text))) return false;
    i++;
  }
  return i > 0 && i === lastHuman(after) + 1 && (!key?.humanMessageId || key.humanMessageId === after[i - 1].id);
}

// Never move an earlier turn's contexts across a real message. A sorted
// request keeps its identity so the waterfall does not dispatch it again.
export function assembleContinuityTail(messages, additions = []) {
  if (!Array.isArray(messages)) return messages;
  let start = messages.length, sorted = true;
  while (start && rank(messages[start - 1]) != null) {
    if (rank(messages[start - 1]) > rank(messages[start])) sorted = false;
    start--;
  }
  if (sorted && !additions.length) return messages;
  const tail = messages.slice(start);
  for (const m of additions) if (rank(m) != null && !tail.some(old => rank(old) === rank(m))) tail.push(m);
  tail.sort((a, b) => rank(a) - rank(b));
  return [...messages.slice(0, start), ...tail];
}

export const streamMethods = {
  isTrustedStreamRequest(o) {
    const t = this.streamTokens?.get(o), live = this.live?.get(o?.sessionId);
    return !!t && !this.closed && !o.purpose && !o.signal?.aborted && this.now() < t.until && !(t.position?.step > 1)
      && live?.restrictedTurn === t.key && live?.position === t.position && t.session.surface?.replaceGeneration === t.generation
      && ['sessionId', 'signal', 'provider', 'model', 'step', ...Object.keys(t.key ?? {})].every(k => o[k] === t.root[k])
      && Array.isArray(o.messages) && samePrefix(t.root.messages, o.messages, t.key)
      && (!t.anchor || isDeepStrictEqual(t.anchor, o.messages[lastHuman(o.messages)])) && !this.exposure(o.sessionId).hidden;
  },

  registerTrustedStreamClone(parent, clone) {
    const token = this.streamTokens?.get(parent);
    if (!clone?.messages || parent === clone || token?.pending || !this.isTrustedStreamRequest(parent)) return;
    this.streamTokens.delete(parent);
    this.streamTokens.set(clone, { ...token, pending: true });
  },

  stream(ctx, options, next) {
    if (!options || this.closed) return next();
    if (options.purpose === 'compaction') return compactStream(this, ctx, options, next);
    let claim;
    let cloned;
    const parent = options, token = this.streamTokens?.get(options);
    const transferred = token?.pending;
    if (transferred) token.pending = false;
    else this.streamTokens?.delete(options);
    this.guard(options.sessionId, () => {
      const session = ctx.sessions.get(options.sessionId);
      if (!this.canTrack(session) || options.sessionId !== session.id || options.signal?.aborted) return;
      const active = this.inFlightClaims.get(session.id);
      const policy = this.exposure(session.id);
      // The host marks the original request by identity. Cleaning historical
      // sections creates a new object but the outer call still owns admission.
      const agentLoop = !options.purpose && this.isAgentLoopRequest?.(options);
      if (!options.purpose) {
        const masked = maskCheckpoint(this, session, options.messages, policy);
        if (masked !== options.messages) {
          cloned = Object.freeze({ ...options, messages: Object.freeze(masked) });
          options = cloned;
        }
      }
      const live = this.live.get(session.id);
      if (!transferred && agentLoop === true && this.isAgentLoopRequest !== fallbackIsAgentLoopRequest && !policy.hidden && Array.isArray(parent.messages)) {
        const key = live?.restrictedTurn;
        try {
          // A nested content block may still be mutable even when options are frozen.
          const anchor = key?.humanMessageId ? structuredClone(parent.messages[lastHuman(parent.messages)]) : undefined;
          (this.streamTokens ??= new WeakMap()).set(parent, { root: parent, anchor, session,
            generation: key?.generation ?? session.surface?.replaceGeneration, key, position: live?.position, until: this.now() + 30_000 });
        } catch { /* A non-cloneable group anchor cannot authorize a handoff. */ }
      }
      const rendered = live?.rendered;
      const stale = live && !matchesScope(live.scope, policy.scope) || rendered?.workExpiresAt != null
        && (this.now() < rendered.workRenderedAt || this.now() >= rendered.workExpiresAt);
      const workOnly = policy.workOnly && rendered?.workOnly && !live?.restrictedTurn && !live?.protectedTurn && !live?.queuedRestriction;
      const blocked = !canDisclose(policy, live) && !workOnly || stale || rendered?.workOnly && !policy.workOnly;
      const authorized = !blocked && matchesScope(rendered?.scope, policy.scope) && rendered?.capsule;
      if (blocked || workOnly || staleCapsule(options.messages, authorized)) {
        this.clearClaim(active);
        // A replacement can leave older runtime sections in the same request.
        // Preserve only the latest verified rendering, never a stale generation.
        const current = authorized && options.messages?.findLast(m => m?.source?.kind === 'runtime-context'
          && messageText(m).includes(authorized) && !staleCapsule([m], authorized)
          && (!workOnly || messageText(m) === authorized
            || m.source.sections?.some(s => s.name === CAPSULE_NAME && s.text === authorized)));
        const messages = veilContinuity(options.messages, current);
        if (messages !== options.messages) {
          cloned = Object.freeze({ ...options, messages: Object.freeze(messages) });
          options = cloned;
        }
      }
      if (!options.purpose) {
        const ordered = assembleContinuityTail(options.messages);
        if (ordered !== options.messages) {
          cloned = Object.freeze({ ...options, messages: Object.freeze(ordered) });
          options = cloned;
        }
      }
      if (!agentLoop || workOnly || blocked) return;
      const record = this.record(session);
      const trigger = this.store.trigger(session.id);
      // A wrapper may clone the request and re-enter this hook during next().
      // The outer observer still owns the stream, abort listener and acknowledgement.
      if (active && this.inFlightClaims.get(session.id) === active && active.record === record && active.position === record.position
        && active.gen === trigger?.pending_gen && !active.completed && !active.signal?.aborted) return;
      this.clearClaim(active);
      if (pending(trigger) && requestHasCapsule(options.messages, trigger.pending_gen, trigger.reason)) {
        claim = this.claim(record, options, trigger, ctx.sessions);
      }
    });
    try {
      if (cloned) this.registerTrustedStreamClone(parent, cloned);
      // Cordis next() keeps its original arguments. Redispatching the clone re-enters the waterfall and prepares a new call.
      const stream = cloned ? ctx.llm.stream(cloned) : next();
      return claim ? this.observeStream(stream, claim) : stream;
    } catch (error) {
      this.clearClaim(claim);
      throw error;
    }
  },

  claim(record, options, trigger, sessions) {
    const signal = options.signal;
    const claim = {
      scope: this.exposure(record.session.id).scope, record, sessions, signal, sessionId: record.session.id,
      gen: trigger.pending_gen, kind: trigger.reason, position: record.position, startSeq: record.lastSeq,
      completed: false, settling: false,
    };
    claim.abort = () => this.clearClaim(claim);
    this.inFlightClaims.set(claim.sessionId, claim);
    signal?.addEventListener('abort', claim.abort, { once: true });
    if (signal?.aborted) this.clearClaim(claim);
    return claim;
  },

  clearClaim(claim, { unlessSettling = false } = {}) {
    if (!claim || (unlessSettling && claim.settling)) return;
    claim.signal?.removeEventListener('abort', claim.abort);
    if (this.inFlightClaims.get(claim.sessionId) === claim) this.inFlightClaims.delete(claim.sessionId);
  },

  async *observeStream(stream, claim) {
    let success = true;
    try {
      for await (const chunk of stream) {
        const finish = chunk?.chunk ?? chunk;
        if (finish?.type === 'finish') {
          const reason = finish.reason ?? finish.finishReason;
          const kind = reason?.kind ?? reason;
          if (['error', 'failed', 'aborted', 'max-tokens', 'interrupted'].includes(kind)) {
            success = false;
            this.clearClaim(claim);
          }
        }
        yield chunk;
      }
      claim.completed = success;
    } finally {
      if (!claim.completed) this.clearClaim(claim);
    }
  },

  acceptAssistant(record, event) {
    if (isNoOpAssistant(event.data)) return;
    const message = eventMessage(event.data);
    const hasOtherContent = Array.isArray(message?.content) && message.content.some((block) =>
      block?.type && block.type !== 'text' && block.type !== 'reasoning');
    if (!hasOtherContent && !messageText(message).trim()) return;
    const id = record.session.id;
    const claim = this.inFlightClaims.get(id);
    if (!claim || claim.record !== record || claim.settling || event.seq <= claim.startSeq) return;
    const { turn, step } = event.data ?? {};
    if ((claim.position?.turn != null && turn !== claim.position.turn)
        || (claim.position?.step != null && step !== claim.position.step)) return;
    if (!assistantCompleted(event.data) || !claim.completed || claim.signal?.aborted) return this.clearClaim(claim);
    claim.settling = true;
    void this.guard(id, async () => {
      try {
        // Wait until every synchronous session/event observer has enqueued the event.
        await Promise.resolve();
        const before = this.exposure(id);
        if (this.closed || !canDisclose(before, record) || !matchesScope(claim.scope, before.scope)
            || claim.signal?.aborted || this.inFlightClaims.get(id) !== claim) return;
        let durable;
        try {
          durable = typeof claim.sessions.flush === 'function' && await claim.sessions.flush(record.session) !== false;
        } catch {
          durable = false;
        }
        if (!durable) {
          this.failure(id, 'continuity_session_flush_failed');
          return;
        }
        const policy = this.exposure(id);
        if (!this.closed && canDisclose(policy, record) && matchesScope(claim.scope, policy.scope)
          && !claim.signal?.aborted && this.inFlightClaims.get(id) === claim) {
          this.store.acknowledge(id, claim.gen, event.seq, this.now());
        }
      } finally {
        this.clearClaim(claim);
      }
    });
  },
};
