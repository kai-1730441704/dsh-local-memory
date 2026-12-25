import { humanTurnId, bodyOf } from './human-turn.js';
import { deniesMemoryWrite, preflightGate, protectedTurnPreflight, sameExposureGrant } from './auth-gate.js';
import { admitGroup, currentTurnRestricted, isQqGroupTurn, messageIdOf, protectedIds } from './group-turn.js';
import { saidAt } from './assistant-replies.js';
import { getMessageSourceKind } from '../conversation.js';
import { isProactiveTriggerMessage } from './conversation-rules.js';
import { awaitCorrection } from './correction.js';
import { RECALL_POLICY } from './policy-tuning.js';
import { HARD_TIMEOUT_MS } from './limits.js';
import {
  extractLatestUserQuestion, findLatestUserTurn, fingerprint, isLifeAutoSession, originalText,
  previousAssistantReply, qqProjection, resolveSessionId, sanitizeQueryText, stripQqPlaceholders, validatedSessionId,
} from './message.js';
import { buildAuthorizedRecallPlan } from './recall-plan.js';
import { executeReadOnlyRetrieval, recallTraceIds, retrievalTraceFields } from './recall-fetch.js';
import { commitPostAuthAdoption } from './recall-commit.js';

export function registerPreStep({ adoption,
  ctx, config, runtimeConfig, runtimeState, counters, isQqOrigin, createUserMessage, pushTrace: trace, turnRequests,
  recallByTurn, v2DetectedWorkers, getWorker, isV2, notifyV2, recallWithHardTimeout,
  resolveMoodExposure: readExposure, matchesPrivateKeyword, filterAllowedRecallItems, traceQueryValue,
  readHotFilesLocal,
}) {
  const isShadowMode = () => Boolean(runtimeConfig.shadow || runtimeConfig.retrieval_profile === 'c1_shadow');
  const isPrivateTurn = text => matchesPrivateKeyword(text) || matchesPrivateKeyword(bodyOf(text));
  const resolveMoodExposure = (...args) => {
    try { return readExposure(...args); } catch { return null; }
  };
  // Also cover hosts that send independent payloads with only a session ID.
  const inFlight = new Map();
  // Active searches share this plugin's trace counters, including on hosts without a pre-step turn.
  counters.retrievalTraceFields = (params, result) => retrievalTraceFields(params, result, runtimeState);

  function authorized(plan, postExposure, result) {
    const { exposure, startForgetEpoch, worker, session, sessionId, turnRequest, sameTurn } = plan;
    try {
      return sameExposureGrant(exposure, postExposure, runtimeConfig) && !currentTurnRestricted(ctx, sessionId, turnRequest)
        && getWorker() === worker && !worker?.isForgetFrozen?.() && worker?.getForgetEpoch?.() === startForgetEpoch
        && (!result || result.forgetEpoch === startForgetEpoch)
        && runtimeConfig.enabled && !runtimeConfig.paused
        && isShadowMode() === plan.isShadow
        && inFlight.get(sessionId) === turnRequest
        && (!session || turnRequests.get(session) === turnRequest) && sameTurn();
    } catch { return false; }
  }

  const planning = { ctx, config, runtimeConfig, isShadowMode, isV2, matchesPrivateKeyword };
  const retrieval = { ctx, runtimeConfig, authorized, resolveMoodExposure, recallWithHardTimeout, readHotFilesLocal };
  const delivery = {
    ctx, runtimeConfig, runtimeState, authorized, resolveMoodExposure, isV2, v2DetectedWorkers,
    matchesPrivateKeyword, filterAllowedRecallItems, traceQueryValue, adoption, recallByTurn,
  };

  ctx.on('agent/pre-step', async (payload = {}, next) => {
    const { message: incoming, index: incomingIndex } = findLatestUserTurn(payload?.messages);
    const enteringFingerprint = fingerprint(incoming);
    const incomingId = incoming && humanTurnId(incoming);
    const preSid = resolveSessionId(payload, payload.decision, incoming);
    const entering = incoming && getMessageSourceKind(incoming) === 'user' && !isLifeAutoSession(preSid);
    const session = payload?.agent?.session ?? payload?.session;
    const initial = turnRequests?.get(session);
    const turnNumber = payload.turn;
    const sameSession = (decision, message) => (payload.agent?.session ?? payload.session) === session
      && payload.turn === turnNumber
      && [session?.id, payload.agent?.sessionId, payload.sessionId, decision?.sessionId, message?.sessionId]
        .every(id => id == null || validatedSessionId(id) === preSid);
    const generationOf = () => session?.surface?.replaceGeneration ?? session?.replaceGeneration ?? payload?.replaceGeneration;
    const gen = generationOf();
    const sameRequest = incoming && initial && !initial.ended && initial.generation === gen && initial.sessionId === preSid
      && initial.turn === payload.turn && initial.turnId === (messageIdOf(incoming) ?? incoming) && initial.fp === enteringFingerprint;
    const req = sameRequest ? initial : { turnId: messageIdOf(incoming) ?? incoming, turn: payload.turn, generation: gen,
      sessionId: preSid, fp: enteringFingerprint, generationCurrent: () => generationOf() === gen };
    const preflight = (sid, message, projection) => {
      const text = originalText(message);
      return resolveMoodExposure(sid, { preTurn: true, turnId: humanTurnId(message), projection,
        current_user_text: text, sensitive: isPrivateTurn(text), bindingEpoch: message.source?.bindingEpoch,
        identityScope: message.source?.identityScope, profileId: message.source?.profileId });
    };
    const lock = () => {
      req.groupRestricted = true;
      if (session) turnRequests.set(session, req);
      adoption?.restrict?.(preSid, req);
      return req;
    };
    const ticket = Symbol();
    const grant = entering && sameSession(payload.decision, incoming) && !req.groupRestricted && admitGroup(ctx, payload, session, incoming, lock);
    let decision, initialGate;
    try {
      if (entering) {
        inFlight.set(preSid, ticket);
        if (!req.groupRestricted && currentTurnRestricted(ctx, preSid, req)) lock();
      }
      if (entering && sameSession(payload.decision, incoming) && !req.groupRestricted) {
        initialGate = preflightGate(preflight(preSid, incoming, qqProjection(ctx, preSid, incoming)), runtimeConfig);
      }
      decision = typeof next === 'function' ? await next() : payload?.decision;
      // A later human can complete its entire pre-step while this hook is inside next().
      if (entering && inFlight.get(preSid) !== ticket) return decision;
    } finally {
      if (grant) {
        const humans = (decision?.messages ?? payload.messages).filter(m => getMessageSourceKind(m) === 'user');
        if (!decision || decision.kind === 'reject' || decision.abort || decision.allowed === false || humans.length !== 1
            || fingerprint(humans[0]) !== enteringFingerprint || !req.generationCurrent()
            || !sameSession(decision, humans[0]) || resolveSessionId(payload, decision, humans[0]) !== preSid || inFlight.get(preSid) !== ticket) grant.abort();
      }
      if (inFlight.get(preSid) === ticket) inFlight.delete(preSid);
    }
    if (initialGate === 'unavailable' || decision?.kind === 'reject' || decision?.abort || decision?.allowed === false) return decision;
    // Intercept autonomous sessions on the very first line before any pushTrace or sendTurn.
    const liveMessages = decision?.messages || (Array.isArray(payload?.messages) ? payload.messages : []);
    const turnIndex = findLatestUserTurn(liveMessages).index;
    const turn = liveMessages[turnIndex];
    const sessionId = resolveSessionId(payload, decision, turn);
    if (isLifeAutoSession(sessionId) || !req.generationCurrent() || sessionId !== preSid
        || !sameSession(decision, turn) || !sameSession(payload.decision, incoming)) return decision;
    const fp = fingerprint(turn);
    const turnHumanId = turn ? humanTurnId(turn) : null;
    const strippedProactive = Boolean(
      incoming && !entering && isProactiveTriggerMessage(incoming)
      && turn && getMessageSourceKind(turn) === 'user'
      && Array.isArray(payload?.messages)
      && payload.messages.slice(0, incomingIndex).some((m) => (
        m === turn || (fingerprint(m) === fp && humanTurnId(m) === turnHumanId)
      )),
    );
    // Some hosts supply the first visible human only in next()'s result, or strip a trailing proactive trigger.
    if ((!incoming || strippedProactive) && turn) {
      req.turnId = messageIdOf(turn) ?? turn;
      req.fp = fp;
    }
    const ids = protectedIds(ctx, sessionId, gen);
    if (!req.groupRestricted && currentTurnRestricted(ctx, sessionId, req, messageIdOf(turn), ids)) lock();
    const privateSkip = (gate = 'private_mode') => {
      trace({ gate, injected: 0, injectedCount: 0, candidates: 0 }, { noTrace: true });
      return decision;
    };
    if (req.groupRestricted) {
      const action = protectedTurnPreflight(isQqGroupTurn(ctx, sessionId, req), ids, runtimeConfig);
      if (action === 'private_mode') return privateSkip();
      if (action === 'check_keyword' && turn) {
        const trusted = getMessageSourceKind(turn) === 'user';
        const original = originalText(turn);
        const projection = trusted ? qqProjection(ctx, sessionId, turn) : null;
        if (trusted && (isPrivateTurn(original) || (projection?.isolated && projection.policyKind !== 'control'))) {
          const gate = preflightGate(resolveMoodExposure(sessionId, { readOnly: true }), runtimeConfig);
          if (gate === 'private_mode' || gate === 'no_trace_mode') return privateSkip(gate);
          if (!gate) {
            const rpcId = payload?.rpcId ?? payload?.source?.rpcId ?? turn?.source?.rpcId ?? payload?.agent?.latestUserMessage?.source?.rpcId ?? payload?.agent?.rpcId;
            const srcCh = String(payload?.channel || payload?.source?.platform || payload?.agent?.channel || payload?.agent?.session?.channel || 'web').toLowerCase();
            trace({ channel: isQqOrigin(srcCh, sessionId, rpcId) ? 'qq' : srcCh, query: '[REDACTED]', gate: 'private_keyword', injected: 0, elapsedMs: 0, fallback: false, items: [] }, { noTrace: true });
          }
        }
      }
      return decision;
    }
    if (runtimeConfig.privateMode) return privateSkip();
    const original = originalText(turn);
    if (incoming && !strippedProactive && (fp !== enteringFingerprint || turnHumanId !== incomingId)) {
      resolveMoodExposure(sessionId,{preTurn:true,turnId:turnHumanId,current_user_text:original,sensitive:true});
      return decision;
    }
    const trusted = getMessageSourceKind(turn) === 'user';
    const projection = trusted ? qqProjection(ctx, sessionId, turn) : null;
    const exposure = trusted ? preflight(sessionId, turn, projection) : resolveMoodExposure(sessionId, { readOnly: true });
    const gate = preflightGate(exposure, runtimeConfig) || initialGate;
    if (gate === 'private_mode' || gate === 'no_trace_mode') return privateSkip(gate);
    if (gate) return decision;
    const observable = trusted && sessionId && !projection?.isolated
      && !exposure.shielded && !isPrivateTurn(original);
    const observedWorker = observable ? getWorker() : null;
    const revision = counters.privacyRevision;
    observedWorker?.observeTurn?.();
    const pushTrace = (entry, suppress = false) => trace(entry, {
      noTrace: Boolean(typeof suppress === 'object' ? suppress?.noTrace : suppress)
        || runtimeConfig.noTraceMode || revision !== counters.privacyRevision,
    });
    const event = { ...payload, decision };

    // 0. Explicit opt-in switch (B3): default false -> zero retrieval, zero injection
    if (!runtimeConfig.enabled) {
      runtimeState.status = 'DISABLED';
      return decision;
    }

    const t0 = performance.now();
    let end = t0 + HARD_TIMEOUT_MS;
    const extracted = extractLatestUserQuestion(event, decision, gen != null && initial && initial.generation !== gen ? null : ids);
    const { sourceKind, rawText, hasPriorSession, priorMessages = [], platform } = extracted;

    const sourceChannel = String(
      payload?.channel ||
        payload?.source?.platform ||
        payload?.agent?.channel ||
        payload?.agent?.session?.channel ||
        platform ||
        'web'
    ).toLowerCase();
    const rpcId = payload?.rpcId ?? payload?.source?.rpcId ?? extracted.rpcId ??
      payload?.agent?.latestUserMessage?.source?.rpcId ?? payload?.agent?.rpcId;
    const isQq = isQqOrigin(sourceChannel, sessionId, rpcId);
    const channel = isQq ? 'qq' : sourceChannel;

    const skip = (gate, query = '[MASKED]') => {
      pushTrace({
        ...(observable && gate !== 'private_keyword' && recallTraceIds({ turnId: turnHumanId })),
        channel, query, gate, injected: 0,
        elapsedMs: Number((performance.now() - t0).toFixed(2)),
        fallback: false, items: [],
      }, gate === 'private_keyword');
      return decision;
    };
    if (runtimeConfig.paused) {
      runtimeState.status = 'PAUSED';
      return skip('paused');
    }
    if (!trusted || sourceKind !== 'user') return skip('non_user_source', `[SKIP:${sourceKind}]`);

    // Check both human and cleaned views before creating a turn request.
    const bodyText = projection?.directHumanText ?? bodyOf(rawText);
    const humanQuery = isQq ? stripQqPlaceholders(bodyText) : bodyText;
    const cleanedQuery = sanitizeQueryText(humanQuery);
    const turnText = cleanedQuery;

    if (
      isPrivateTurn(original) || isPrivateTurn(rawText) ||
      (projection?.isolated && projection.policyKind !== 'control') ||
      matchesPrivateKeyword(bodyText) || matchesPrivateKeyword(humanQuery) ||
      matchesPrivateKeyword(cleanedQuery) || matchesPrivateKeyword(turnText)
    ) {
      return skip('private_keyword', '[REDACTED]');
    }
    if (isQq && !turnText) return skip('qq_empty_after_strip');
    if (!turnText) return decision;

    if (turnIndex >= 0 && liveMessages.slice(turnIndex + 1).some((message) => getMessageSourceKind(message) === 'auto-recall')) {
      return decision;
    }
    const worker = observedWorker ?? getWorker();
    const previous = turnRequests.get(session);
    const userId = turn?.turn_id ?? turn?.turnId ?? turn?.id ?? payload?.turnId ?? turn?.messageId ?? turn?.meta?.turnId;
    const anonymous = (userId ?? turn?.timestamp ?? turn?.time ?? turn?.seq) == null;
    const turnId = humanTurnId(turn);
    // Subsequent tool steps keep their original adoption and reply guards.
    if (sameRequest && payload.step > 1 && req.revision === revision) return decision;
    const turnRequest = { turnId: messageIdOf(turn) ?? turn, userId: String(userId ?? turnId), sessionId, revision, fp,
      turn: payload.turn, generation: gen, generationCurrent: req.generationCurrent };
    const previousTail = findLatestUserTurn(session?.deriveMessages?.());
    const tailFingerprint = fingerprint(previousTail.message);
    const tailId = previousTail.message && humanTurnId(previousTail.message);
    const sameTurn = () => {
      if (payload?.signal?.aborted || revision !== counters.privacyRevision || !turnRequest.generationCurrent()
          || !sameSession(decision, turn) || resolveSessionId(payload, decision, turn) !== sessionId) return false;
      const source = findLatestUserTurn(payload?.messages);
      const latest = findLatestUserTurn(decision?.messages || payload?.messages);
      if (source.index !== incomingIndex || source.message !== incoming || fingerprint(incoming) !== enteringFingerprint
          || (incoming && humanTurnId(incoming) !== incomingId)
          || latest.index !== turnIndex || latest.message !== turn || fingerprint(turn) !== fp || humanTurnId(turn) !== turnId
          || matchesPrivateKeyword(originalText(turn))) return false;
      // Session history may be cloned, and the host can append this turn after pre-step.
      const tail = findLatestUserTurn(session?.deriveMessages?.());
      const currentId = tail.message && humanTurnId(tail.message);
      return (tail.index === previousTail.index && currentId === tailId && fingerprint(tail.message) === tailFingerprint)
        || (tail.index > previousTail.index && currentId === turnId && tailId !== turnId && fingerprint(tail.message) === fp);
    };

    const plan = buildAuthorizedRecallPlan({
      payload, decision, session, sessionId, turn, turnRequest, fp, anonymous, worker, sameTurn,
      original, humanQuery, cleanedQuery, hasPriorSession, priorMessages, isQq, event, exposure,
    }, planning);
    if (!plan) return decision;
    const { queryPlan, params, privateQuery, correcting, isShadow } = plan;
    // Reserve the turn for concurrent hooks. Delivery history is touched only at commit.
    if (session && typeof session === 'object') turnRequests.set(session, turnRequest);
    inFlight.set(sessionId, turnRequest);

    const sendTurn = () => {
      if (isShadow || !authorized(plan, resolveMoodExposure(sessionId, { readOnly: true })) || deniesMemoryWrite(original)) return;
      const completed = previous?.completedReply;
      const adjacent = liveMessages[turnIndex - 1];
      const reply = completed && previous.scope.binding_epoch === params.binding_epoch
        && previous.scope.identity_scope === params.identity_scope && previous.scope.profile_id === params.profile_id
        && adjacent?.role === 'assistant' && completed.text === previousAssistantReply(
          liveMessages, turnIndex, previous, sessionId, revision, matchesPrivateKeyword, protectedIds(ctx, sessionId, gen)).trim() ? completed : null;
      turnRequest.recordable = true;
      turnRequest.scope = {profile_id:params.profile_id,identity_scope:params.identity_scope,binding_epoch:params.binding_epoch};
      return notifyV2(worker, 'memory.turn', {
        profile_id:params.profile_id,identity_scope:params.identity_scope,binding_epoch:params.binding_epoch,
        session_id: sessionId, turn_id: turnRequest.userId, said_at: saidAt(turn), text: turnText, source_kind: 'user', privateMode: false,
        ...(reply && { previous_assistant: reply }),
        switch: queryPlan.intentSignals?.includes('topic_switch'),
      }, revision, correcting ? RECALL_POLICY.correctionTimeoutMs : undefined, turnRequest);
    };

    try {
      // Corrections must quarantine contested rows before searching. These existing
      // turn writes are separate from both planning and the read-only worker call.
      if (correcting) {
        const started = performance.now();
        const priorItems = previous?.sessionId === sessionId && previous.revision === revision
          ? previous.recall?.items : undefined;
        turnRequest.correction = await awaitCorrection(sendTurn, priorItems);
        end += performance.now() - started;
      }
      if (!authorized(plan, resolveMoodExposure(sessionId, { readOnly: true }))) return decision;
      const outcome = await executeReadOnlyRetrieval(plan, end, retrieval);
      return commitPostAuthAdoption(plan, outcome, {
        t0, end, pushTrace, channel, sendTurn: correcting || privateQuery ? null : sendTurn,
      }, delivery);
    } finally {
      if (inFlight.get(sessionId) === turnRequest) inFlight.delete(sessionId);
    }
  }, { global: true });
}
