import { bodyOf } from './human-turn.js';
import { sharingCue } from './experiments.js';
import { nonMeaningfulGate } from './query-plan.js';
import { saidAt } from './assistant-replies.js';
import { planRecallQuery } from '../conversation.js';
import { evidenceTerms, selectAutoFocusedQuery } from '../evidence.js';
import { continuationPlan, preflightGate } from './auth-gate.js';
import { isMemoryCorrection } from '../intent-lexicon.js';
import { admission } from './adoption.js';
import { FULL_MAX_TOKENS, QQ_MAX_TOKENS } from './limits.js';
import {
  detectLocalModel, extractTextFromMessage, hasMeaningfulQuery, isShortContinuation, stripQqPlaceholders,
} from './message.js';

// Stage 1. Snapshot the grant, including primitives from hosts that reuse policy objects.
export function buildAuthorizedRecallPlan(scope, {
  config, runtimeConfig, isShadowMode, matchesPrivateKeyword,
}) {
  const { payload, sessionId, turn, worker, sameTurn, humanQuery, cleanedQuery,
    hasPriorSession, priorMessages, isQq, event, exposure: current } = scope;
  if (preflightGate(current, runtimeConfig)) return null;
  let exposure, startForgetEpoch;
  try {
    exposure = { ...current, ...(current.policy && { policy: { ...current.policy } }) };
    startForgetEpoch = worker?.getForgetEpoch?.();
    if (worker?.isForgetFrozen?.() || !sameTurn()) return null;
  } catch { return null; }

  const admitted = admission(exposure, humanQuery, sessionId, turn);
  const params = {
    ...admitted,
    current_user_text: cleanedQuery,
    binding_epoch: admitted.binding_epoch ?? turn?.source?.bindingEpoch ?? turn?.source?.binding_epoch,
  };
  const isShadow = isShadowMode();
  const allowPrivate = !exposure.shielded && exposure.policy?.allowPrivateRecall !== false
    && (runtimeConfig.allowPrivateRecall ?? detectLocalModel(event, config)) === true;
  const c1Live = runtimeConfig.retrieval_profile === 'c1_live';
  const continuation = continuationPlan(cleanedQuery);
  const meaningful = hasMeaningfulQuery(cleanedQuery) || isMemoryCorrection(cleanedQuery);
  let queryPlan = { query: cleanedQuery, mode: 'direct' };
  if (!cleanedQuery) {
    queryPlan = { gate: 'small_talk_skip' };
  } else if (continuation) {
    queryPlan = continuation;
  } else if (isShortContinuation(cleanedQuery, hasPriorSession)) {
    queryPlan = { gate: 'session_only_skip' };
  } else if (!meaningful && !hasPriorSession) {
    queryPlan = { gate: nonMeaningfulGate(cleanedQuery) };
  } else if (runtimeConfig.contextualRecall) {
    queryPlan = planRecallQuery(cleanedQuery, priorMessages, {
      readMessage: (message) => extractTextFromMessage(message, true),
      clean: isQq ? stripQqPlaceholders : bodyOf,
      isPrivate: matchesPrivateKeyword,
    }, {
      intentGate: runtimeConfig.recallIntentGate, exposure,
      careStateTopic: c1Live && runtimeConfig.careStateTopic,
      scope: {
        sid: sessionId, epoch: params.binding_epoch, identity: params.identity_scope, qq: isQq,
        now: saidAt(turn), task: turn.source?.taskId ?? payload?.activeTaskId,
      },
      focusedRecall: runtimeConfig.focusedRecall, aliasesPath: config?.aliasesPath,
    });
  }
  const canAssociate = c1Live && runtimeConfig.groundedAssociationEnabled && !exposure.shielded && !exposure.noTrace
    && !exposure.privateMode && !exposure.workLocked && sharingCue(cleanedQuery);
  const sharingOnly = canAssociate && ['low_intent_skip', 'small_talk_skip'].includes(queryPlan.gate);
  if (sharingOnly) queryPlan = { query: cleanedQuery, currentQuery: cleanedQuery, mode: 'direct', intentScore: 0 };
  const { query, anchors, contextualTerms, currentQuery = query } = queryPlan;
  const privateQuery = matchesPrivateKeyword(query ?? '');
  const correcting = isMemoryCorrection(cleanedQuery) && !privateQuery;
  const plan = {
    ...scope, exposure, startForgetEpoch, params, queryPlan, isShadow,
    allowPrivate, privateQuery, correcting, canAssociate, sharingOnly,
  };
  if (queryPlan.gate || privateQuery) {
    return { ...plan, request: null };
  }

  const compact = isQq && runtimeConfig.qqCompact;
  const topK = compact ? Math.min(runtimeConfig.defaultK, 3) : runtimeConfig.defaultK;
  const maxTokens = compact
    ? Math.min(runtimeConfig.defaultBudget, QQ_MAX_TOKENS)
    : Math.min(runtimeConfig.defaultBudget, FULL_MAX_TOKENS);
  const compressed = false;
  const termsFor = (text) => evidenceTerms(text);
  const request = {
    query, ...params,
    retrieval_profile: runtimeConfig.retrieval_profile,
    association_check: canAssociate,
    suppress_work: exposure.suppressWork,
    focused_query: [...selectAutoFocusedQuery(queryPlan, currentQuery)].slice(0, 220).join(''),
    purpose: 'auto',
    shadow: isShadow,
    session_id: sessionId,
    privateMode: false,
    noTraceMode: false,
    shielded: exposure.shielded,
    ...(exposure.moodRuntime ? { mood_runtime: exposure.moodRuntime } : {}),
    ...(anchors?.length ? { context_anchors: anchors } : {}),
    ...(contextualTerms ? { contextual_terms: contextualTerms } : {}),
    query_terms: termsFor(query),
    current_terms: termsFor(currentQuery),
    allow_private: allowPrivate,
    k: topK,
    mode: 'auto',
    budget: maxTokens,
    session_only: false,
  };
  return { ...plan, compact, compressed, topK, maxTokens, request };
}
