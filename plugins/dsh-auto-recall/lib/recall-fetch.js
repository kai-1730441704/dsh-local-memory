import { RECALL_POLICY } from './policy-tuning.js';
import { sanitizeTraceItems } from './decision.js';
import { containsCredential } from './auth-gate.js';

// Older workers may omit the echo. Validate host-supplied IDs even on skipped calls.
function traceId(value) {
  const id = typeof value === 'string' ? value.trim() : '';
  return id && [...id].length <= 64 && !containsCredential(id) ? id : null;
}

export function recallTraceIds(params, result) {
  return {
    requestId: traceId(result?.request_id ?? params?.requestId),
    turnId: traceId(params?.turnId),
  };
}

export function retrievalTraceFields(params, result, runtimeState, fallbackReason = null) {
  const level = result?.level ?? null;
  const embedFallback = result?.embed_fallback ?? null;
  const rerankFallback = result?.rerank_fallback ?? null;
  if (runtimeState) {
    runtimeState.lastLevel = level;
    runtimeState.lastFallback = embedFallback || rerankFallback || fallbackReason;
  }
  return { ...recallTraceIds(params, result), level, embedFallback, rerankFallback };
}

function resolveAuthorizedRoute(payload, agent) {
  // A route must be a complete pair from one live source.
  for (const route of [payload, payload?.route, payload?.llmRoute, agent?.currentRoute, agent?.route]) {
    const { provider, model } = route ?? {};
    if (typeof provider === 'string' && provider.trim() && typeof model === 'string' && model.trim()) {
      return { provider, model };
    }
  }
  return null;
}

// Stage 2. Execute read-only recall with optional hot-file fallback.
export async function executeReadOnlyRetrieval(plan, end, {
  ctx, runtimeConfig, authorized, resolveMoodExposure, recallWithHardTimeout, readHotFilesLocal,
}) {
  const { request, payload, worker, sessionId, exposure, original, priorMessages, isShadow } = plan;
  if (!request) return {};
  if (!exposure.privateMode && !exposure.noTrace && !exposure.workLocked && !exposure.shielded
      && !runtimeConfig.noTraceMode && !isShadow) {
    try {
      const route = resolveAuthorizedRoute(payload, payload?.agent);
      const mood = exposure.dshMood ?? ctx.get?.('dshMood') ?? ctx.dshMood;
      if (route && typeof mood?.preflightTurn === 'function') {
        void Promise.resolve(mood.preflightTurn(sessionId, {
          // Mood validates the admitted human tail before extracting Judge history.
          turnId: plan.params.turnId,
          rawText: original, messages: [...priorMessages, plan.turn],
          provider: route.provider, model: route.model, signal: payload?.signal,
          preAuthVersion: exposure.policy?.preAuthVersion, authVersion: exposure.authVersion,
        })).catch(() => {});
      }
    } catch {
      // A synchronous failure in the optional service must not cancel recall.
    }
  }
  const reserve = request.small_talk_skip ? 12 : RECALL_POLICY.fallbackReserveMs;
  const guardMs = Math.max(0, Math.floor(end - performance.now() - reserve));
  const outcome = await recallWithHardTimeout(worker, request, guardMs);
  const state = outcome.res?.recall_state;
  const fallback = outcome.timedOut || state === 'busy' || state === 'deadline';
  if (!fallback || request.small_talk_skip) return outcome;

  // Do not start a second read under a revoked grant. Commit rechecks after this await too.
  let rawItems = [];
  if (!plan.correcting && request.retrieval_profile !== 'c1_live'
      && !exposure.shielded && end - performance.now() > 8
      && authorized(plan, resolveMoodExposure(sessionId, { readOnly: true }), outcome.res)) {
    let timer;
    try {
      const wait = Math.max(0, end - performance.now() - 7);
      rawItems = await Promise.race([
        readHotFilesLocal(request.query, plan.compact ? 2 : 4, { shielded: exposure.shielded }),
        new Promise((resolve) => { timer = setTimeout(() => resolve([]), wait); }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }
  return { ...outcome, fallback, rawItems };
}

// Sample the deadline once after formatting. Staging and the trace must agree.
export function recallTiming(t0, end, formatted) {
  const elapsedMs = Number((performance.now() - t0).toFixed(2));
  const onTime = performance.now() < end;
  const included = onTime && formatted.hintState ? formatted.includedItems : [];
  return { elapsedMs, onTime, included };
}

export function traceRecallOutcome(plan, outcome, {
  channel, pushTrace, intent, state, candidates, formatted, timing,
}, { runtimeConfig, runtimeState, traceQueryValue, isV2 }) {
  const { worker, cleanedQuery, queryPlan, isShadow, canAssociate } = plan;
  const { elapsedMs, onTime, included } = timing;
  const { fallback, rawItems, grade, associationDrops } = candidates;
  if (runtimeConfig.privateMode || runtimeConfig.noTraceMode || plan.exposure?.privateMode || plan.exposure?.noTrace) return;
  if (!fallback) {
    runtimeState.status = 'READY';
    runtimeState.lastError = null;
  }
  runtimeState.lastLatencyMs = elapsedMs;

  const hasPrivateItems = rawItems.some((it) => it?.privacy === 'private');
  const fallbackReason = outcome.fallbackReason || (fallback ? state : null);
  pushTrace({
    channel,
    ...retrievalTraceFields(plan.params, outcome.res, runtimeState, fallbackReason),
    query: traceQueryValue(cleanedQuery, hasPrivateItems || runtimeConfig.privateMode, worker),
    queryMode: queryPlan.mode,
    ...intent,
    contextFocused: outcome.res?.context_focused === true,
    gate: !onTime ? 'deadline' : !grade.items.length
      ? 'weak_evidence' : isShadow ? (fallback ? 'shadow_hot_fallback' : 'shadow') : fallback ? 'hot_fallback' : 'recalled',
    hintState: onTime ? formatted.hintState : null,
    evidenceRejected: grade.rejected,
    rejectedReasons: grade.rejectedReasons,
    ...(canAssociate && { associationDrops: { ...associationDrops, grading: grade.rejectedReasons } }),
    snapshotRetries: outcome.res?.snapshot_retries ?? 0,
    backendUsed: outcome.res?.backend_used || 'auto',
    prewarmHit: outcome.res?.prewarm_hit === true,
    embedMs: outcome.res?.embed_ms ?? null,
    rerankPrepMs: outcome.res?.rerank_prep_ms ?? null,
    rerankModelUsed: outcome.res?.rerank_model_used || null,
    rerankMs: outcome.res?.rerank_ms ?? null,
    injected: isShadow ? 0 : included.length,
    shadowCandidates: isShadow ? included.length : 0,
    tokens: onTime ? formatted.tokens : 0,
    elapsedMs,
    fallback,
    fallbackReason,
    recallState: state || null,
    items: sanitizeTraceItems(included, runtimeConfig.logRawText && !isV2(worker)),
  });
}
