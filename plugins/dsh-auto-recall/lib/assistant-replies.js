import { getMessageSourceKind } from '../conversation.js';
import { isNoOpOrSuppressedAssistant } from './conversation-rules.js';
import { currentTurnRestricted, matchesTurnEvent, messageIdOf } from './group-turn.js';
import { preflightGate } from './auth-gate.js';
import { extractTextFromMessage, isLifeAutoSession, normalizeSessionId, originalText } from './message.js';

export function saidAt(msg, fallback = Date.now()) {
  const raw = msg?.said_at ?? msg?.timestamp ?? msg?.createdAt ?? msg?.created_at ?? msg?.meta?.timestamp ?? fallback;
  const n = Number(raw);
  const stamp = Number.isFinite(n) ? n : Date.parse(raw);
  return stamp > 0 ? (stamp >= 1e11 ? stamp / 1000 : stamp) : fallback / 1000;
}

export function registerAssistantReplies({
  ctx, runtimeConfig, counters, turnRequests, getWorker, notifyV2, resolveMoodExposure, matchesPrivateKeyword,
}) {
  ctx.on('session/event', (session, event, replay) => {
    if (replay || !session?.id || isLifeAutoSession(session.id)) return;
    if (event?.type !== 'assistant/message' && event?.type !== 'turn/end') return;
    const req = turnRequests.get(session);
    const sid = normalizeSessionId(session.id);
    if (!req || req.sessionId !== sid || !matchesTurnEvent(req, session, event)) return;
    const msg = event.data?.message ?? event.data;
    const id = event.type === 'assistant/message' ? (messageIdOf(msg) ?? null) : req.pendingReply?.id;
    if (req.generationCurrent?.() === false || currentTurnRestricted(ctx, sid, req, id)) {
      req.groupRestricted = true;
      delete req.pendingReply;
      delete req.completedReply;
      if (event.type === 'turn/end') req.ended = true;
      return;
    }
    if (!req?.recordable || req.ended || req.revision !== counters.privacyRevision) return;
    const data = event?.data;
    if (event?.type === 'assistant/message') {
      const text = extractTextFromMessage(msg, true).trim();
      const kind = getMessageSourceKind(msg);
      const invalid = msg?.aborted || data?.aborted || msg?.toolOnly || msg?.autoWake || data?.autoWake
        || (kind && !['assistant','model'].includes(kind)) || !text || isNoOpOrSuppressedAssistant(msg)
        || /^<NO_OP>|<proactive|dsh-memory:/iu.test(originalText(msg))
        || matchesPrivateKeyword(text);
      req.pendingReply = invalid ? null : { text, id, said_at: saidAt(msg, event.time ?? event.timestamp) };
      return;
    }
    if (event?.type !== 'turn/end') return;
    req.ended = true;
    const reply = req.pendingReply;
    delete req.pendingReply;
    const exposure = resolveMoodExposure(sid, { readOnly: true });
    if (!reply || (data?.reason?.kind ?? data?.reason) !== 'completed' || data?.aborted || data?.autoWake
        || runtimeConfig.shadow || !runtimeConfig.enabled || runtimeConfig.paused || preflightGate(exposure, runtimeConfig)
        || (exposure.policy?.binding_epoch != null && req.scope.binding_epoch !== exposure.policy.binding_epoch)) return;
    if (req.light && reply.text.includes(req.light.phrase) && !exposure.shielded) void req.mention?.();
    const meta = { turn_id: String(reply.id ?? req.userId), said_at: reply.said_at, completed: true,
      aborted: false, tool_only: false, auto_wake: false,
      had_restricted_injection: req.restricted === true || !req.streamObserved };
    if (!meta.had_restricted_injection) req.completedReply = { ...meta, text: reply.text };
    void notifyV2(getWorker(), 'memory.turn', {
      ...req.scope, ...meta, session_id: sid, text: reply.text, source_kind: 'assistant', privateMode: false,
    }, req.revision, undefined, req);
  }, { global: true });

  ctx.on('session/disposed', (session) => {
    turnRequests.delete(session);
    if (!session?.id || isLifeAutoSession(session.id)) return;
    const sessionId = normalizeSessionId(session.id);
    const exposure = resolveMoodExposure(sessionId, { readOnly: true });
    if (!exposure.hasMoodPlugin) void notifyV2(getWorker(), 'session.close', {
      session_id: sessionId, privateMode: exposure.privateMode, noTraceMode: exposure.noTrace,
    });
  }, { global: true });
}
