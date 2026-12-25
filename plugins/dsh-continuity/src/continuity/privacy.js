import { isDeepStrictEqual } from 'node:util';
import { eventFieldsMatch, eventMessage, eventsSince, protectedEvent, replaceOp, service } from '../runtime.js';
import { dialogueText, isHumanMessage, messageText, privateRecord } from '../sanitizer.js';
import { hasCredential } from '../_shared/credentials.js';
import { CAPSULE_NAME } from '../capsule.js';
import { canDisclose, matchesScope } from './exposure.js';
import { isNoOpAssistant } from './rules.js';
import { stripRecentMessages } from './journal.js';

export const MASK = '[早期对话摘要已因遗忘操作隐藏，请以当前对话和最新记忆库为准]';
export const checkpoint = message => message?.source?.kind === 'compact-checkpoint';
const isToolResultReplace = event => event?.type === 'tool/result' && replaceOp(event) === 'replace';
export const isPruneEvent = event => event?.type === 'compaction/prune' || isToolResultReplace(event);

function shadowedRange(event) {
  const range = event.shadowedRange ?? event.data?.shadowedRange ?? event.surfaceOp ?? event.meta?.surfaceOp ?? event.data?.surfaceOp;
  const start = range?.start ?? range?.startSeq, end = range?.end ?? range?.endSeq;
  if (Number.isSafeInteger(start) && Number.isSafeInteger(end)) return { start, end };
}

function excludedSource(plugin, event, excluded) {
  if (!excluded.size) return false;
  const data = event.data ?? {};
  const range = shadowedRange(event);
  const refs = [event.sourceEventSeqs, data.sourceEventSeqs, event.shadowedSeqs, data.shadowedSeqs];
  if (refs.some(list => Array.isArray(list) && list.some(n => excluded.has(n)))) return true;
  if (range) {
    if (range.start === range.end) return excluded.has(range.start);
    for (const n of excluded) if (n >= range.start && n <= range.end) return true;
  }
  return !range && !refs.some(Array.isArray) && !isPruneEvent(event)
    && (checkpoint(eventMessage(data)) || plugin.isReplacement(event, {}));
}

export function forgetVector(plugin, policy) {
  const worker = service(plugin.ctx, plugin.config.workerService);
  const epoch = worker?.getForgetEpoch?.() ?? 0;
  const scoped = Number(policy.scope?.forgetEpoch ?? 0);
  const localForgetRevision = plugin.forgetRevision ?? 0;
  if (![epoch, scoped, localForgetRevision].every(n => Number.isSafeInteger(n) && n >= 0))
    throw new Error('unavailable forget epoch');
  return { workerForgetEpoch: Math.max(epoch, scoped), localForgetRevision };
}

// Scalar compatibility only. Authorization always uses the two independent counters.
export function forgetEpoch(plugin, policy) {
  const vector = forgetVector(plugin, policy);
  return Math.max(vector.workerForgetEpoch, vector.localForgetRevision);
}

export function sameForgetVector(left, right) {
  return left.workerForgetEpoch === right.workerForgetEpoch && left.localForgetRevision === right.localForgetRevision;
}

export function eventAt(session, seq) {
  return session.eventAt ? session.eventAt(seq) : session.events?.[seq];
}

export function derive(session, event) {
  if (session.deriveEventMessage) return session.deriveEventMessage(event);
  return eventMessage(event?.data);
}

export function checkpointSeq(session) {
  const nodes = session.surface?.nodes;
  if (!nodes?.length) return;
  const first = eventAt(session, nodes[0]);
  const seq = first?.type === 'system/message' ? nodes[1] : nodes[0];
  if (seq != null && checkpoint(eventMessage(eventAt(session, seq)?.data))) return seq;
}

const strippedCheckpoints = new WeakSet();
function withoutRecent(message, inspect) {
  const content = stripRecentMessages(messageText(message), inspect).trim();
  const text = typeof message.text === 'string' ? stripRecentMessages(message.text, inspect).trim() : undefined;
  return { ...message, ...(text !== undefined && { text }),
    ...('content' in message && { content: Array.isArray(message.content) ? [{ type: 'text', text: content }] : content }) };
}

export function staleCheckpoint(session, epoch, meta, scope = undefined, messages = undefined) {
  if (!epoch) return false;
  const seq = checkpointSeq(session);
  const mismatch = seq != null && seq !== meta?.replace_seq;
  if ((epoch.workerForgetEpoch || epoch.localForgetRevision) && messages?.some(checkpoint)) {
    // A fresh head cannot attest another checkpoint carried by a mixed request.
    const heads = messages.filter(checkpoint);
    if (heads.length !== 1 || seq == null) return true;
    const original = derive(session, eventAt(session, seq));
    // Redispatch re-enters the stream hook. Recheck our own clone against the current log.
    if (!isDeepStrictEqual(heads[0], strippedCheckpoints.has(heads[0]) ? withoutRecent(original) : original)) return true;
  }
  if (scope && meta?.source_scope && !matchesScope(meta.source_scope, scope)) return true;
  if (mismatch || meta?.worker_forget_epoch == null || meta?.local_forget_revision == null) {
    // A legacy maximum cannot attest either dimension after any forget.
    return Boolean(epoch.workerForgetEpoch || epoch.localForgetRevision || meta?.forget_epoch);
  }
  return epoch.workerForgetEpoch !== meta.worker_forget_epoch || epoch.localForgetRevision !== meta.local_forget_revision;
}

export function maskCheckpoint(plugin, session, messages, policy) {
  if (!Array.isArray(messages) || !messages.some(checkpoint)) return messages;
  try {
    const excluded = protectedSeqs(plugin, session);
    const stale = staleCheckpoint(session, forgetVector(plugin, policy), plugin.store.checkpointMeta(session.id), policy.scope, messages)
      || excluded.size && (checkpointSeq(session) == null || excluded.has(checkpointSeq(session)));
    if (!stale) {
      let result = messages;
      for (const [i, m] of messages.entries()) {
        if (!checkpoint(m)) continue;
        let strip = false;
        const clean = withoutRecent(m, body => {
          strip ||= excluded.size > 0 || (body.trim() !== '' && !dialogueText(body)) || restrictedTurnText(plugin, body);
        });
        if (!strip) continue;
        if (result === messages) result = messages.slice();
        strippedCheckpoints.add(clean);
        result[i] = clean;
      }
      return result;
    }
  } catch { /* An unreadable epoch cannot authorize replay. */ }
  if (!messages.some(m => checkpoint(m) && (messageText(m) !== MASK || 'text' in m && m.text !== MASK))) return messages;
  return messages.map(m => !checkpoint(m) ? m : { ...m, ...('text' in m && { text: MASK }),
    content: typeof m.content === 'string' ? MASK : [{ type: 'text', text: MASK }] });
}

function hasSerializedCredential(value) {
  if (value == null) return false;
  if (typeof value === 'string') return hasCredential(value);
  try {
    return hasCredential(JSON.stringify(value));
  } catch {
    return true;
  }
}

export function restrictedMessage(plugin, message) {
  const text = messageText(message);
  if (hasCredential(text, message?.text)) return true;
  if (hasSerializedCredential(message?.arguments) || hasSerializedCredential(message?.args)) return true;
  if (Array.isArray(message?.content) && message.content.some(part =>
    (part?.type === 'tool-result' || part?.type === 'tool-call') && hasSerializedCredential(part))) return true;
  if (message && toolResult(message) && hasSerializedCredential(message.result ?? message.output ?? '')) return true;
  if (message?.role !== 'user' || !isHumanMessage(message)) return false;
  return restrictedTurnText(plugin, text);
}

function restrictedTurnText(plugin, text) {
  const checker = plugin?.dependencies?.isRestrictedTurnText ?? plugin?.config?.isRestrictedTurnText;
  if (typeof checker === 'function') return Boolean(checker(text));
  return /(?<!别|不要|不许|没有|没|不会)忘掉|(?:别|不要|不许)(?:再)?记(?!得)|不想聊/u.test(text);
}

export function blocked(value) {
  return privateRecord(value) || value?.private === true || value?.excluded || value?.restricted || value?.credentialBlocked
    || value?.bystanderFrozen || value?.no_trace || value?.privacy === 'restricted';
}

export function blockedEvent(event, message) {
  return eventFieldsMatch(event, blocked, message);
}

export function restrictedEvent(plugin, event, policy = {}) {
  return policy.restricted || policy.bystanderFrozen || blockedEvent(event) || restrictedMessage(plugin, eventMessage(event.data));
}

export function excludePosition(record, seq) {
  if (record.excluded.has(seq)) return;
  record.excluded.add(seq);
  if (record.prefix?.seq >= seq) record.prefix = undefined;
}

const humanEvent = event => event.type === 'user/message' && isHumanMessage(eventMessage(event.data), event.data);
function turnIdentity(event) {
  const data = event.data ?? {}, message = eventMessage(data);
  return { turn: data.turn ?? event.turn, humanMessageId: data.humanMessageId ?? data.messageId ?? message?.messageId
      ?? (event.type === 'user/message' ? message?.id : undefined),
    rpcId: data.rpcId ?? message?.source?.rpcId ?? data.source?.rpcId };
}

function associated(queued, start) {
  const key = turnIdentity(start);
  return queued && ['turn', 'humanMessageId', 'rpcId'].every(k =>
    key[k] == null || queued[k] == null || key[k] === queued[k]);
}

function endsTurn(key, event) {
  const { turn, startSeq } = event.data ?? {};
  return (!key || (startSeq == null || startSeq === key.startSeq)
    && (turn === key.turn || turn == null && startSeq === key.startSeq));
}

// Some logs queue humans before turn/start. Match explicit identities first
// and never search through a prior turn or a standalone reply.
function queuedBefore(session, event) {
  for (let seq = event.seq - 1; seq >= 0; --seq) {
    const prior = eventAt(session, seq);
    if (!prior || ['turn/end', 'turn/start', 'assistant/message'].includes(prior.type)) break;
    if (humanEvent(prior) && associated(turnIdentity(prior), event)) return prior;
  }
}

// No writes while no-trace is active. Keep positions only, across scope changes,
// then seal the gaps on the first public event or compaction.
export function deferPrivacy(plugin, id) {
  if (!plugin.pendingPrivacy.has(id)) plugin.pendingPrivacy.set(id, { seqs: new Map(), commits: [] });
  return plugin.pendingPrivacy.get(id);
}

export function sealPrivacy(plugin, id, verify) {
  const pending = plugin.pendingPrivacy.get(id);
  if (!pending || plugin.exposure(id).excluded) return false;
  try {
    const store = plugin.store;
    store.withoutBusyWait(() => store.transaction(() => {
      if (pending.invalidateFrom != null) store.invalidateSnapshot(id, pending.invalidateFrom);
      for (const [seq, kind] of pending.seqs) {
        store.redact(id, seq, kind);
        store.exclude(id, seq);
      }
      for (const entry of pending.commits) store.commitCheckpoint(id, entry.seq, entry.now, entry.stats);
      if (verify && !verify.every(seq => store.statement(`SELECT 1 FROM continuity_redacted_seq JOIN continuity_excluded_event
        USING (key, seq) WHERE key = ? AND seq = ? AND kind = 'restricted'`).get(store.key(id), seq)))
        throw new Error('restriction not sealed');
    }));
    plugin.pendingPrivacy.delete(id);
    return true;
  } catch {
    plugin.log('continuity_privacy_seal_failed');
    return false;
  }
}

export function protectedSeqs(plugin, session) {
  const id = session.id;
  if (session.header && !plugin.live.has(id) && plugin.canTrack(session)) plugin.record(session);
  const live = plugin.live.get(id);
  return new Set([...plugin.store.excluded(id), ...plugin.store.redacted(id).keys(),
    ...(live?.restrictedTurn?.startSeq != null && session.seq && !isPruneEvent(eventAt(session, session.seq - 1)) ? [session.seq - 1] : []),
    ...(live?.excluded ?? []), ...(plugin.pendingPrivacy.get(id)?.seqs.keys() ?? [])]);
}

export const privacyMethods = {
  restrictGroupTurn({ sessionId: id, startSeq, humanMessageId, turn, generation, rpcId, seqs = [], channel, bindingInstanceId, bindingEpoch }) {
    const record = this.live.get(id) ?? this.record(service(this.ctx, 'sessions').get(id));
    const start = eventAt(record.session, startSeq);
    if (start?.type !== 'turn/start' || start.seq !== startSeq || turn != null && start.data.turn !== turn
        || generation != null && generation !== record.replaceGen) return false;
    const log = eventsSince(record.session);
    const boundary = log.findLast(e => e.seq < startSeq && e.type === 'turn/end')?.seq ?? -1;
    const tail = log.filter(e => e.seq > startSeq || e.seq > boundary && humanMessageId
      && humanEvent(e) && turnIdentity(e).humanMessageId === humanMessageId);
    if (tail.some(e => e.type === 'turn/start' || e.type === 'turn/end')) return false;
    const positions = [startSeq, ...seqs, ...tail.map(e => e.seq)];
    if (positions.some(n => !Number.isSafeInteger(n) || n < 0 || eventAt(record.session, n)?.seq !== n)) return false;
    record.restrictedTurn = { sessionId: id, startSeq, humanMessageId, turn: start.data.turn, generation, rpcId, channel, bindingInstanceId, bindingEpoch };
    record.queuedRestriction = undefined;
    if (humanMessageId) record.protectedIds.add(String(humanMessageId));
    this.clearClaim(this.inFlightClaims.get(id));
    return this.saveRestricted(record, positions.filter(n => !isPruneEvent(eventAt(record.session, n))), true);
  },
  saveRestricted(record, seqs, verify = false, kind = 'restricted') {
    const id = record.session.id;
    const pending = deferPrivacy(this, id);
    if (seqs.some(n => (verify || n < record.lastSeq || n <= record.saved?.source_seq)
        && eventAt(record.session, n)?.type === 'user/message')) {
      Object.assign(record, this.beforeQueuedTurn(record, seqs));
    }
    for (const seq of seqs) {
      excludePosition(record, seq);
      if (pending.seqs.get(seq) !== 'private') pending.seqs.set(seq, kind);
    }
    return !record.protectedTurn && !seqs.some(n => protectedEvent(eventAt(record.session, n)))
      && sealPrivacy(this, id, verify && seqs);
  },
  isGroupRestrictedTurn(id, meta = {}) {
    const record = this.live.get(id);
    const key = record?.restrictedTurn ?? record?.queuedRestriction;
    return !!key && (meta?.startSeq == null || meta.startSeq === key.startSeq)
      && Object.keys(key).every(k => meta?.[k] == null || meta[k] === key[k]);
  },
  getProtectedMessageIds(id) {
    const record = this.live.get(id), session = record?.session ?? service(this.ctx, 'sessions')?.get(id);
    const ids = new Set(record?.protectedIds);
    if (session) for (const seq of this.guard(id, () => protectedSeqs(this, session)) ?? eventsSince(session).map(e => e.seq)) {
      const msg = eventMessage(eventAt(session, seq)?.data);
      if (msg?.id ?? msg?.messageId) ids.add(String(msg.id ?? msg.messageId));
    }
    return ids;
  },
  trackRestricted(record, event, replay, policy = {}) {
    const { type, seq, data = {} } = event;
    // A prune rewrites history. Even a persisted denial belongs to this position
    // alone and must never start or extend a restriction in the appending turn.
    if (isPruneEvent(event)) {
      if (record.excluded.has(seq) || replay?.has(seq)) {
        excludePosition(record, seq);
        return true;
      }
      if (!excludedSource(this, event, record.excluded) && !restrictedEvent(this, event)) return false;
      const kind = protectedEvent(event) ? 'private' : 'restricted';
      if (replay || policy.excluded || record.protectedTurn || kind === 'private') {
        excludePosition(record, seq);
        deferPrivacy(this, record.session.id).seqs.set(seq, kind);
      } else this.saveRestricted(record, [seq]);
      return true;
    }
    const human = humanEvent(event);
    const direct = replay?.get(seq) === 'restricted' || (!policy.excluded && !protectedEvent(event)
      && !record.protectedTurn && ['turn/start', 'user/message', 'assistant/message', 'assistant/attempt', 'tool/call', 'tool/result'].includes(type)
      && restrictedEvent(this, event, policy));
    const implicitReply = !record.inTurn && type === 'assistant/message'
      && (record.queuedRestriction || record.excluded.has(queuedBefore(record.session, event)?.seq));
    const positions = [seq];
    if (type === 'turn/start') {
      const prior = queuedBefore(record.session, event);
      const queued = prior ? record.excluded.has(prior.seq) && turnIdentity(prior)
        : associated(record.queuedRestriction, event) && record.queuedRestriction;
      if (direct && prior && !queued) positions.unshift(prior.seq);
      record.inTurn = { startSeq: seq, turn: data.turn };
      const key = record.restrictedTurn;
      if (!key || key.startSeq !== seq || key.turn !== data.turn) {
        const restricted = queued || direct || replay && record.excluded.has(seq) && replay.get(seq) !== 'private';
        record.restrictedTurn = restricted ? { ...queued, ...record.inTurn } : undefined;
      }
      record.queuedRestriction = undefined;
    } else if (human && !record.inTurn) {
      const identity = turnIdentity(event);
      record.queuedRestriction = direct && Object.values(identity).some(v => v != null) ? identity : undefined;
    }
    const key = record.restrictedTurn;
    if (implicitReply || type === 'turn/end' && associated(record.queuedRestriction, event)) record.queuedRestriction = undefined;
    if (type === 'turn/end' && endsTurn(key, event)) record.inTurn = record.restrictedTurn = undefined;
    if (!replay && (policy.excluded || protectedEvent(event) || record.protectedTurn)) return false;
    if (!key && !direct && !implicitReply
        && (!excludedSource(this, event, record.excluded) || this.attestedReplacement?.(record, event, replay, policy))) return false;
    if (direct && !key && record.inTurn) {
      record.restrictedTurn = record.inTurn;
      const start = eventAt(record.session, record.inTurn.startSeq);
      const prior = start && queuedBefore(record.session, start);
      if (prior) positions.push(prior.seq);
      for (let n = record.inTurn.startSeq; n < seq; ++n) {
        if (!isPruneEvent(eventAt(record.session, n))) positions.push(n);
      }
    }
    if (replay) {
      for (const n of positions) {
        excludePosition(record, n);
        if (!replay.has(n)) deferPrivacy(this, record.session.id).seqs.set(n,
          protectedEvent(eventAt(record.session, n)) ? 'private' : 'restricted');
      }
    } else this.saveRestricted(record, positions);
    return true;
  },
};

// Surface indices are positions, not log sequence numbers. A prior replacement
// can even have a larger sequence number than the raw turns following it.
function matchPrefix(session, region, system) {
  const nodes = session.surface?.nodes;
  if (!nodes?.length) return;
  const first = eventAt(session, nodes[0]);
  const head = first?.type === 'system/message';
  if (head && !isDeepStrictEqual(derive(session, first), system)) return;
  if (!head && system) return;
  const rows = [];
  for (let i = head ? 1 : 0; i < nodes.length && rows.length < region.length; i++) {
    const seq = nodes[i];
    const event = eventAt(session, seq);
    if (!event || event.seq !== seq) return;
    const message = derive(session, event);
    if (message === null) continue;
    if (!isDeepStrictEqual(message, region[rows.length])) return;
    rows.push({ seq, event, message });
  }
  return rows.length === region.length ? rows : undefined;
}

// Include off-surface boundaries and the remainder of a partially retained turn.
// A user message can be queued just before its turn/start.
export function groupTurns(plugin, session, rows, excluded) {
  const bySeq = new Map(), origins = new Map();
  let start = Infinity;
  let end = -1;
  for (const row of rows) {
    if (checkpoint(row.message)) continue;
    const { seq } = row;
    const event = row.event ?? eventAt(session, seq);
    if (isToolResultReplace(event)) {
      origins.set(shadowedRange(event)?.start, undefined);
      continue;
    }
    bySeq.set(seq, row);
    start = Math.min(seq, start);
    end = Math.max(seq, end);
  }
  while (start > 0 && start <= end) {
    const type = eventAt(session, start - 1)?.type;
    if (!type || type === 'turn/end') break;
    start--;
  }
  let group = {};
  let open = false;
  const queued = new Map();
  for (let seq = start; seq < (session.seq ?? session.events?.length ?? end + 1); seq++) {
    const event = eventAt(session, seq);
    if (!event) throw new Error('surface gap');
    if (isToolResultReplace(event)) continue;
    const row = bySeq.get(seq);
    if (event.type === 'turn/start') {
      const match = !open && queued.get(queuedBefore(session, event)?.seq);
      if (seq > end && !match) break;
      group = match || {};
      queued.clear();
      group.started = { startSeq: seq, turn: event.data?.turn };
      open = true;
    }
    if (!open && humanEvent(event)) {
      if (seq > end) break;
      group = {};
      queued.set(seq, group);
    }
    if (row) row.group = group;
    if (origins.has(seq)) origins.set(seq, group);
    if (!event.type.startsWith('compaction/') && !checkpoint(eventMessage(event.data))
      && (excluded.has(seq) || row?.blocked || restrictedEvent(plugin, event))) group.blocked = true;
    if (!open && queued.size && event.type === 'assistant/message') {
      group.paired = true;
      group = {};
      queued.clear();
    }
    if (event.type === 'turn/end' && endsTurn(group.started, event)) {
      if (seq >= end) break;
      open = false;
      queued.clear();
      group = {};
    }
  }
  // A replacement inherits the original turn's visibility. Its own redaction
  // stays local to the result, including legacy tags from an unrelated turn.
  if (origins.size) {
    let assistant;
    for (const row of rows) {
      const { message } = row;
      const results = resultParts(message);
      if (!bySeq.has(row.seq) && !checkpoint(message)) {
        const origin = shadowedRange(row.event ?? eventAt(session, row.seq))?.start;
        const calls = assistant?.message.content;
        const paired = Array.isArray(calls) && calls.some(b => b.type === 'tool-call' && callId(b) != null
          && results.some(r => callId(r) === callId(b)));
        row.group = origins.get(origin) ?? (paired ? assistant.group : {});
      }
      if (!results.length) assistant = message.role === 'assistant' ? row : undefined;
    }
  }
  if (rows.some(row => !row.group && !checkpoint(row.message))) throw new Error('unmatched turn');
}

const recallPlugins = new Set(['dsh-auto-recall', 'dsh-memory', 'dsh-memory-search']);
const recallKinds = new Set(['auto-recall', 'dsh-auto-recall', 'memory-recall', 'memory-tool-result', 'dsh-recall-slim']);
const toolResult = m => m.role === 'tool' || m.type === 'tool-result'
  || m.source?.kind === 'tool-result' || m.source?.kind === 'tool';
const memoryTool = part => (part?.toolName ?? part?.name ?? part?.source?.toolName) === 'dsh_memory_search';
const callId = part => (part?.type === 'tool-call' ? part.id : undefined)
  ?? part?.toolCallId ?? part?.tool_call_id ?? part?.source?.callId ?? part?.id;
const nonempty = block => block?.type === 'text' || block?.type === 'reasoning' ? block.text?.trim() : block;

function resultParts(message) {
  const blocks = Array.isArray(message.content) ? message.content.filter(b => b?.type === 'tool-result') : [];
  return blocks.length || !toolResult(message) ? blocks : [message];
}

// DSH serializes block.id on the assistant and one message.toolCallId per
// result. Only expand alternate shapes after the privacy and pairing passes.
function wireMessages(message) {
  if (message.role === 'assistant' && Array.isArray(message.content)) {
    if (!message.content.some(b => b?.type === 'tool-call' && b.id == null)) return [message];
    return [{ ...message, content: message.content.map(b => b?.type === 'tool-call' && b.id == null
      ? { ...b, id: callId(b) } : b) }];
  }
  const results = resultParts(message);
  if (!results.length || results[0] === message && message.role === 'tool'
      && message.toolCallId != null && Array.isArray(message.content)) return [message];
  const messages = results.map(part => {
    const value = part.content ?? part.result ?? part.output ?? part.text ?? '';
    const content = Array.isArray(value) ? value
      : [{ type: 'text', text: typeof value === 'string' ? value : JSON.stringify(value) }];
    return { role: 'tool', toolCallId: callId(part), content, ...(part.isError != null && { isError: part.isError }),
      source: part.source ?? { kind: 'tool-result', callId: callId(part) } };
  });
  if (!toolResult(message)) {
    const content = message.content.filter(b => b?.type !== 'tool-result');
    if (content.length) messages.push({ ...message, content });
  }
  return messages;
}

function revoked(source, policy) {
  return source?.expired === true || source?.revoked === true
    || (source?.authVersion != null && source.authVersion !== policy.authVersion)
    || (source?.bindingInstanceId != null && source.bindingInstanceId !== policy.scope?.bindingInstanceId);
}

// The host can put our capsule in a shared runtime snapshot and omit names on
// tool results. Match sections and paired call IDs, never the words of a user.
function filterDerived(region, drop, stale, policy) {
  const calls = new Set();
  const expired = new Set();
  const edited = new Map();
  for (const m of region) {
    const blocks = Array.isArray(m.content) ? m.content : [];
    for (const part of [m, ...blocks]) {
      if (!(part?.type === 'tool-call' || part?.type === 'tool-result' || toolResult(m))) continue;
      const id = callId(part) ?? callId(m);
      if (id == null) continue;
      if (memoryTool(part) || memoryTool(m) || recallPlugins.has(m.source?.plugin)) calls.add(id);
      if (stale || revoked(m.source, policy) || revoked(part, policy) || revoked(part.source, policy)) expired.add(id);
    }
  }
  for (const [i, m] of region.entries()) {
    if (drop.has(i)) continue;
    const source = m.source;
    const invalid = stale || revoked(source, policy);
    if (invalid && (checkpoint(m) || recallKinds.has(source?.kind)
        || (recallPlugins.has(source?.plugin) && ['recall', 'memory', 'plugin'].includes(source.kind)))) {
      drop.add(i);
      continue;
    }
    if (invalid && source?.kind === 'runtime-context') {
      if (source.plugin === 'dsh-continuity' || recallPlugins.has(source.plugin)) {
        drop.add(i);
        continue;
      }
      if (Array.isArray(source.sections)) {
        const sections = source.sections.filter(s => s?.name !== CAPSULE_NAME
          && s?.plugin !== 'dsh-continuity' && !recallPlugins.has(s?.plugin));
        if (sections.length !== source.sections.length) {
          const text = sections.map(s => s?.text).filter(Boolean).join('\n\n');
          if (!text) drop.add(i);
          else edited.set(i, { ...m, ...('text' in m && { text }), source: { ...source, sections },
            content: typeof m.content === 'string' ? text : [{ type: 'text', text }] });
        }
      }
    }
    const invalidTool = part => {
      const id = callId(part) ?? callId(m);
      return (calls.has(id) && expired.has(id))
        || (invalid || revoked(part, policy)) && (memoryTool(part) || memoryTool(m) || recallPlugins.has(source?.plugin));
    };
    if (toolResult(m) && invalidTool(m)) drop.add(i);
    else if (Array.isArray(m.content)) {
      const content = m.content.filter(b => !['tool-call', 'tool-result'].includes(b?.type) || !invalidTool(b));
      if (content.length !== m.content.length) {
        if (content.some(nonempty)) edited.set(i, { ...m, content });
        else drop.add(i);
      }
    }
  }
  return edited;
}

// The adapter merges a run of results into one wire user message. Consume
// each ID once in both directions, without changing the host's surface.
function repairToolPairing(region, drop, edited) {
  const messageAt = i => edited.get(i) ?? region[i];
  let touched = false, changed;
  function rewrite(i, content) {
    const message = messageAt(i);
    if (content && content.length === message.content.length) return;
    changed = touched = true;
    if (content?.some(nonempty)
        && (!toolResult(message) || content.some(b => b?.type === 'tool-result'))) {
      edited.set(i, { ...message, content });
    } else {
      drop.add(i);
      edited.delete(i);
    }
  }
  do {
    changed = false;
    const pending = new Set(), matched = new Set();
    let assistant;
    function consume(result) {
      const id = callId(result);
      if (!pending.delete(id)) return false;
      matched.add(id);
      return true;
    }
    // The final boundary also closes an assistant at the end of the slice.
    for (let i = 0; i <= region.length; ++i) {
      if (drop.has(i)) continue;
      const message = messageAt(i);
      const results = message && resultParts(message);
      if (results?.length) {
        if (results[0] === message) {
          if (!consume(message)) rewrite(i);
          continue;
        }
        const content = message.content.filter(b => b?.type !== 'tool-result' || consume(b));
        rewrite(i, content);
        // Any user prose left after the result blocks ends this run.
        if (drop.has(i) || toolResult(message) || content.every(b => b?.type === 'tool-result')) continue;
      }
      if (assistant != null) {
        rewrite(assistant, messageAt(assistant).content.filter(b => b?.type !== 'tool-call' || matched.delete(callId(b))));
        assistant = undefined;
        pending.clear();
        matched.clear();
      }
      if (message?.role !== 'assistant' || !Array.isArray(message.content)) continue;
      for (const block of message.content) if (block?.type === 'tool-call') {
        assistant = i;
        const id = callId(block);
        if (typeof id === 'string' && id.trim()) pending.add(id);
      }
    }
  } while (changed);
  return touched;
}

function filterNoOp(region, rows, drop) {
  for (const [i, m] of region.entries()) {
    if (drop.has(i)) continue;
    const event = rows?.[i]?.event;
    if (m?.role === 'assistant' && (isNoOpAssistant(m) || (event && isNoOpAssistant(event.data)))) {
      drop.add(i);
    }
  }
}

export function publicSlice(plugin, session, region, system, stale, policy) {
  const excluded = protectedSeqs(plugin, session);
  const head = session.surface?.nodes?.[0];
  if (system && blockedEvent(head == null ? undefined : eventAt(session, head), system)) return { neutral: true };
  const floor = plugin.forgetFloors.get(session.id) ?? 0;
  const hits = region.map(m => blockedEvent(null, m) || restrictedMessage(plugin, m));
  const risk = floor || excluded.size || hits.some(Boolean) || policy.bystanderFrozen || policy.restricted;
  let rows;
  try { rows = matchPrefix(session, region, system); } catch { /* Handle mapping failures below. */ }
  if (!rows) {
    if (risk) return { neutral: true };
    for (const event of eventsSince(session)) if (restrictedEvent(plugin, event)) return { neutral: true };
  }
  const drop = new Set();
  if (rows) {
    rows.forEach((row, i) => {
      if (row.seq < floor) excluded.add(row.seq);
      row.blocked = hits[i] || excluded.has(row.seq) || blockedEvent(row.event, row.message)
        || isToolResultReplace(row.event) && excludedSource(plugin, row.event, excluded);
    });
    groupTurns(plugin, session, rows, excluded);
    rows.forEach((row, i) => {
      if (row.blocked && !excluded.has(row.seq)) {
        const record = plugin.live.get(session.id);
        const kind = protectedEvent(row.event) || privateRecord(row.message) ? 'private' : 'restricted';
        const start = isToolResultReplace(row.event) ? undefined : row.group?.started?.startSeq;
        const positions = start == null || excluded.has(start) ? [row.seq] : [start, row.seq];
        if (record) plugin.saveRestricted(record, positions, false, kind);
        excluded.add(row.seq);
      }
      if (row.blocked || row.group?.blocked) drop.add(i);
    });
  }
  const privacyDrop = drop.size > 0;
  const live = plugin.live.get(session.id);
  const invalid = stale || !canDisclose(policy, live) || live?.scopeChanged
    || (live?.scope && !matchesScope(live.scope, policy.scope));
  const edited = filterDerived(region, drop, invalid, policy);
  filterNoOp(region, rows, drop);
  let touched = repairToolPairing(region, drop, edited) || privacyDrop;
  const kept = [], positions = [];
  for (const [i, original] of region.entries()) {
    if (drop.has(i)) continue;
    const effective = edited.get(i) ?? original;
    for (const message of wireMessages(effective)) {
      if (message !== effective) touched = true;
      kept.push(message);
      positions.push(i);
    }
  }
  const conversational = m => m.role === 'assistant' || (m.role === 'user' && isHumanMessage(m));
  const changed = touched || drop.size > 0 || edited.size > 0;
  if (changed && !kept.some(conversational)) return { neutral: true };
  // Keep the verified log positions aligned with the exact public slice.
  return { kept, drop, touched, changed, positions, rows: rows && positions.map(i => rows[i]) };
}
