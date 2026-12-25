import { association } from './experiments.js';
import { gradeRecallItems, gradeZoneOnly } from '../evidence.js';
import { hasStrongHit } from './hot-ranking.js';
import { CORRECTION_CUE, withoutContested } from './correction.js';
import { formatBoundedInjection } from './injection-format.js';
import { recallTiming, recallTraceIds, traceRecallOutcome } from './recall-fetch.js';

function gradeCandidates(plan, outcome, postExposure, { runtimeConfig, filterAllowedRecallItems }) {
  const { allowPrivate, correcting, turnRequest, queryPlan, cleanedQuery, topK } = plan;
  const { query, anchors, contextualTerms, currentQuery = query } = queryPlan;
  const fallback = Boolean(outcome.fallback);
  let rawItems = fallback ? outcome.rawItems : Array.isArray(outcome.res?.items) ? outcome.res.items : [];
  const effectiveAllowPrivate = !postExposure.shielded && !postExposure.noTrace && allowPrivate;
  if (correcting) rawItems = withoutContested(rawItems, turnRequest.correction);
  const filtered = filterAllowedRecallItems(rawItems, effectiveAllowPrivate, postExposure);
  const associationDrops = { privacy: rawItems.length - filtered.length };
  const allowedItems = filtered
    .filter(item => hasStrongHit(query, item))
    .filter(item => !queryPlan.care || item.parts?.rr >= 0.25)
    .slice(0, topK);
  const workerContext = outcome.res?.evidence_context;
  const evidenceContext = {
    ...(workerContext && typeof workerContext === 'object' ? workerContext : {}),
    purpose: 'auto',
    ...(postExposure.moodRuntime && { mode: postExposure.moodRuntime.mode }),
    privateMode: Boolean(runtimeConfig.privateMode),
    noTraceMode: postExposure.noTrace,
    allowPrivateRecall: effectiveAllowPrivate && workerContext?.allowPrivateRecall !== false,
    shielded: postExposure.shielded,
    workLocked: postExposure.workLocked,
    suppressWork: postExposure.suppressWork,
    w_work: postExposure.wWork,
  };
  const grade = runtimeConfig.retrieval_profile === 'c1_live' || runtimeConfig.recallEvidenceGate
    ? gradeRecallItems(allowedItems, query, currentQuery, {
      intent: queryPlan.intentScore ?? 0, anchors, contextualTerms,
      indexOnly: queryPlan.unresolvedDecision === true, currentQuestion: cleanedQuery,
      exposure: evidenceContext,
    }) : gradeZoneOnly(allowedItems, evidenceContext);
  return { fallback, rawItems, effectiveAllowPrivate, associationDrops, evidenceContext, grade };
}

// Stage 3. No awaits between the final grant check, formatting and staging.
export function commitPostAuthAdoption(plan, outcome, { t0, end, pushTrace, channel, sendTurn }, services) {
  const { runtimeConfig, authorized, resolveMoodExposure, v2DetectedWorkers,
    matchesPrivateKeyword, traceQueryValue, adoption, recallByTurn } = services;
  const { sessionId, decision, turn, turnRequest, worker, fp, anonymous, exposure,
    params, queryPlan, cleanedQuery, privateQuery, correcting, allowPrivate,
    isShadow, compact, compressed, canAssociate, sharingOnly, maxTokens } = plan;
  const { query, mode: queryMode } = queryPlan;
  const intent = { intentScore: queryPlan.intentScore ?? 0, intentSignals: queryPlan.intentSignals ?? [] };
  const postExposure = resolveMoodExposure(sessionId, { readOnly: true });
  const state = outcome.res?.recall_state;
  if (!authorized(plan, postExposure, outcome.res)) {
    const protectedTurn = !postExposure || postExposure.unavailable || postExposure.privateMode || postExposure.noTrace
      || runtimeConfig.privateMode || runtimeConfig.noTraceMode || exposure.privateMode || exposure.noTrace;
    const gate = !runtimeConfig.enabled
      ? 'disabled_post_recall'
      : runtimeConfig.privateMode
        ? 'private_mode_post_recall'
        : runtimeConfig.paused ? 'paused_post_recall' : 'turn_changed';
    pushTrace({
      channel,
      ...(!protectedTurn && recallTraceIds(params, outcome.res)),
      query: '[MASKED]',
      queryMode,
      ...intent,
      gate,
      injected: 0,
      elapsedMs: Number((performance.now() - t0).toFixed(2)),
      fallback: Boolean(outcome.timedOut),
      items: [],
    }, true);
    return decision;
  }
  if (state === 'stale' || state === 'aborted') {
    pushTrace({ channel, ...recallTraceIds(params, outcome.res), gate: state,
      snapshotRetries: outcome.res?.snapshot_retries ?? 0, injected: 0, items: [] });
    return decision;
  }

  if (worker && outcome.res?.evidence_context) v2DetectedWorkers.add(worker);
  if (!isShadow) adoption?.track(sessionId, fp, turnRequest, { anonymous, noTrace: exposure.shielded });
  if (sendTurn) void sendTurn();
  const stage = (text, result, ids = []) => adoption?.stage({
    text, result, ids, turnRequest, fp, sessionId, worker, exposure,
    params: { ...params, allow_private: allowPrivate, ...(turnRequest.light && { association_mid: turnRequest.light.mid }) },
  });
  if (queryPlan.gate || privateQuery) {
    pushTrace({
      channel,
      ...(!privateQuery && recallTraceIds(params, outcome.res)),
      query: traceQueryValue(cleanedQuery, privateQuery, worker),
      gate: privateQuery ? 'private_keyword' : queryPlan.reason || queryPlan.gate,
      ...(!privateQuery && intent),
      injected: 0,
      elapsedMs: Number((performance.now() - t0).toFixed(2)),
      fallback: false,
      items: [],
    }, privateQuery ? { noTrace: true } : undefined);
    return decision;
  }

  const candidates = gradeCandidates(plan, outcome, postExposure, services);
  const { fallback, effectiveAllowPrivate, associationDrops, grade } = candidates;
  if (matchesPrivateKeyword(query) || !authorized(plan, resolveMoodExposure(sessionId, { readOnly: true }), outcome.res)) return decision;
  const light = canAssociate && !fallback && !compressed && !correcting && !queryPlan.care
    && outcome.res?.turn_zone !== 'work' && association(grade.items, cleanedQuery, postExposure, Date.now(), associationDrops);
  const conversationMode = postExposure.policy?.conversationMode;
  const associationOnly = sharingOnly || (canAssociate && intent.intentScore < 3);
  const formatted = formatBoundedInjection(light ? [light.item] : associationOnly ? [] : grade.items, {
    injectBudgetRatio: runtimeConfig.injectBudgetRatio,
    recentIds: !isShadow && !fallback
      ? adoption?.recentIds?.(sessionId, worker, postExposure, outcome.res, effectiveAllowPrivate) : undefined,
    conversationMode, association: !!light,
    compressed, compact, maxTokens, currentQuestion: cleanedQuery, fallback,
    plan: {
      ...queryPlan, correcting,
      intentScore: queryPlan.intentScore ?? (/还记得|记不记得|回忆|上次|之前说|帮我查/u.test(cleanedQuery) ? 3 : 0),
    },
    active: runtimeConfig.activeRecallEnabled, evidenceGated: runtimeConfig.recallEvidenceGate,
    sourceFollowups: runtimeConfig.recallIntentGate,
    correctionCue: correcting ? CORRECTION_CUE : '',
  });

  if (light && !formatted.includedItems.some(it => !it.excerpt)) associationDrops.render_budget = 1;
  if (!authorized(plan, resolveMoodExposure(sessionId, { readOnly: true }), outcome.res)) return decision;
  const timing = recallTiming(t0, end, formatted);
  const { onTime, included } = timing;
  if (!isShadow && onTime && formatted.text) {
    const ids = included.filter(it => it.tier !== 'C').map(it => it.mem_id).filter(Number.isSafeInteger);
    if (light && included.some(x => x.mem_id === light.item.mem_id && !x.excerpt)) {
      turnRequest.light = { mid: light.item.mem_id, phrase: light.phrase };
    }
    stage(formatted.text, fallback ? null : outcome.res, [...new Set(ids)]);
  }
  if (turn && !isShadow) {
    turnRequest.recall = {
      fp, recallCacheKey: exposure.recallCacheKey, authVersion: exposure.authVersion, forgetEpoch: plan.startForgetEpoch,
      hintState: onTime ? formatted.hintState : null, items: included, referenceContext: queryPlan.referenceContext || '',
    };
    recallByTurn.set(turn, turnRequest.recall);
  }
  traceRecallOutcome(plan, outcome, {
    channel, pushTrace, intent, state, candidates, formatted, timing,
  }, services);
  return decision;
}
