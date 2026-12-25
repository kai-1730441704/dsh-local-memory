import { saidAt } from './assistant-replies.js';
import { currentTurnRestricted, messageIdOf, protectedIds } from './group-turn.js';
import { admission } from './adoption.js';
import { fingerprint, originalText, stripQqPlaceholders, qqProjection } from './message.js';
import {
  getMessageSourceKind, planRecallQuery, recallAnchors, recentMessages, withSpecificTerms,
} from '../conversation.js';
import {
  answersRequestedDetail, corroborates, evidenceMatcher, evidenceTerms, gradeRecallItems, normalizeEvidence,
} from '../evidence.js';
import { allowsZoneEvidence, preflightGate } from './auth-gate.js';
import { answerWindow, retainedBody } from '../window.js';
import { sanitizeTraceItems } from './decision.js';
import { retrievalTraceFields } from './recall-fetch.js';
import { withoutContested } from './correction.js';
import { withProvenance } from './hot-ranking.js';
import { formatAttributionStamp } from './injection-format.js';
import {
  ACTIVE_FILTER_CHARS, ACTIVE_MAX_QUERIES, ACTIVE_QUERY_CHARS,
  ACTIVE_TIMEOUT_MS,
} from './limits.js';
import {
  extractTextFromMessage, findLatestRealHumanTurn, findLatestUserTurn, visibleMessages,
  isLifeAutoSession, validatedSessionId, sanitizeQueryText,
} from './message.js';
import { boundedSearch, renderBoundedSearchResult } from './search-render.js';
import { isProactiveSourceKind } from './_shared/proactive-protocol.js';

const ACTIVE_ACTOR_CHARS = Math.min(ACTIVE_FILTER_CHARS, 48);

function actorNameMatches(candActor, queryActor) {
  const ca = normalizeEvidence(candActor).trim();
  const qa = normalizeEvidence(queryActor).trim();
  if (!ca || !qa) return false;
  if (ca === qa) return true;
  const cParts = ca.split(/\s+/u);
  const qParts = qa.split(/\s+/u);
  return Boolean(cParts.length && qParts.length && (cParts[0] === qa || qParts[0] === ca));
}

export function resolveToolDeferCapability(provider, model) {
  return ['deepseek','deepseek-account','deepseek-official'].includes(provider)
    && ['deepseek-flash','deepseek-v4-flash'].includes(model);
}

// Only an explicitly opted-in auxiliary tool can be deferred. The sole
// current registration is core and always projects its complete schema.
export function projectToolLoading(tool, provider, model) {
  const { deferLoading, ...full } = tool;
  if (tool.name !== 'dsh_memory_search' && deferLoading === true && resolveToolDeferCapability(provider, model)) {
    return { ...full, deferLoading:true };
  }
  return full;
}

export function createActiveTool({ adoption,
  ctx, config, runtimeConfig, counters, turnRequests, recallByTurn, getWorker, isQqOrigin,
  resolveMoodExposure, matchesPrivateKeyword, filterAllowedRecallItems, containsCredential,
  pushTrace, runtimeState,
}) {
  let registered = false;
  const available = () => runtimeConfig.enabled === true && runtimeConfig.activeRecallEnabled
    && !runtimeConfig.paused && !runtimeConfig.privateMode && !runtimeConfig.shadow;
  function syncActiveTool() {
    if (registered) return;
    const attempts = new WeakMap();
    const tool = {
      name: 'dsh_memory_search',
      host: 'independent',
      description: '补查长期记忆。每轮最多四次调用、两次不同查询，每次至多五条原文。可用英文技术词或中英混合检索。若需按人物筛选可填 actor，若返回 hasMore 可用 offset 翻页；若自动回忆索引或相对路径已指向具体文件和小节（如 svg-effects.md §6.4），且当前提示缺少正文，请填 source 和 section 精准调取原文。',
      timeoutMs: ACTIVE_TIMEOUT_MS + 500,
      parameters: {
        type: 'object', additionalProperties: false, required: ['query'],
        properties: {
          query: { type: 'string',
            description: `具体对象加待查属性（1-${ACTIVE_QUERY_CHARS} 字符），保留原始标识符。已指定文档时可用简短关键词。` },
          source: { type: 'string',
            description: `文档相对路径或文件名子串（1-${ACTIVE_FILTER_CHARS} 字符），如 svg-effects.md。` },
          section: { type: 'string',
            description: `小节标题子串或节号（1-${ACTIVE_FILTER_CHARS} 字符），如 License Tier 或 6.4。` },
          actor: { type: 'string',
            description: `可选人物或发言人姓名过滤（1-${ACTIVE_ACTOR_CHARS} 字符），如 Caroline。` },
          offset: { type: 'integer',
            description: '可选翻页偏移（0-24），仅在上一页返回 hasMore 时传入 nextOffset。' },
        },
      },
      output: { schema: {}, render: (_args, result) => [{ type: 'text', text: renderBoundedSearchResult(result,runtimeConfig.activeTokenBudgetEnabled) }] },
      async execute(args, exec) {
        if (!available()) return { status:runtimeConfig.privateMode ? 'blocked' : 'disabled' };
        const started = performance.now();
        const elapsed = () => Math.round(performance.now() - started);
        const status = value => ({ status:value });
        const rawQuery = typeof args?.query === 'string' ? args.query.trim() : '';
        if (!rawQuery || rawQuery.length > ACTIVE_QUERY_CHARS) return status('invalid_query');
        const query = sanitizeQueryText(rawQuery);
        if (!query) return status('invalid_query');
        const source = typeof args.source === 'string' ? args.source.trim().replace(/\\/gu, '/') : '';
        const section = typeof args.section === 'string' ? args.section.trim().replace(/^§+\s*/u, '') : '';
        const actor = typeof args.actor === 'string' ? args.actor.trim() : '';
        if ([
          ['source', source, ACTIVE_FILTER_CHARS],
          ['section', section, ACTIVE_FILTER_CHARS],
          ['actor', actor, ACTIVE_ACTOR_CHARS],
        ].some(([key, value, maxLen]) => (
          Object.hasOwn(args, key) && (!value || value.length > maxLen || value.includes('\0'))
        ))) return status('invalid_query');
        if (Object.hasOwn(args, 'offset') && (!Number.isInteger(args.offset) || args.offset < 0 || args.offset > 24)) {
          return status('invalid_query');
        }
        const offset = Object.hasOwn(args, 'offset') ? args.offset : 0;
        const hasFilter = Boolean(source || section || actor);
        const directed = Boolean(hasFilter || offset > 0);
        const explicitAnchors = recallAnchors(query);
        const queryPlan = withSpecificTerms(query, explicitAnchors, true, config?.aliasesPath);
        const requestIsPrivate = () => [rawQuery, query, queryPlan.query, source, section, actor].some(matchesPrivateKeyword);

        const session = exec?.agent?.session ?? exec?.session;
        const rawSid = session?.id;
        const sessionId = validatedSessionId(rawSid);
        if (!sessionId || [exec?.sessionId, exec?.agent?.sessionId, exec?.decision?.sessionId]
            .some(id => id != null && validatedSessionId(id) !== sessionId)) return status('blocked');
        const generationOf = () => session.surface?.replaceGeneration ?? session.replaceGeneration ?? exec?.replaceGeneration;
        const generation = generationOf();
        const initialRequest = turnRequests.get(session);
        const startRevision = counters.privacyRevision;
        const sessionCurrent = () => session.id === rawSid && generationOf() === generation
          && (exec?.replaceGeneration == null || exec.replaceGeneration === generation)
          && (exec?.generation == null || exec.generation === generation)
          && turnRequests.get(session) === initialRequest;
        const probeIds = protectedIds(ctx, sessionId, generation);
        const probedMessages = !sessionCurrent() || probeIds === null ? [] : visibleMessages(session.deriveMessages?.(), probeIds);
        const probeKind = getMessageSourceKind(findLatestUserTurn(probedMessages).message);
        const isProactiveWake = isProactiveSourceKind(probeKind);
        const request = isProactiveWake ? null : initialRequest;
        const requestCurrent = () => sessionCurrent()
          && (isProactiveWake
            ? counters.privacyRevision === startRevision
            : (request?.turn == null || exec?.turn == null || request.turn === exec.turn)
              && !request?.ended && request?.generationCurrent?.() !== false
              && (!request || request.revision === counters.privacyRevision));
        const read = () => {
          const ids = protectedIds(ctx, sessionId, generation);
          if (!requestCurrent()) return [];
          const messages = visibleMessages(session.deriveMessages?.(), ids);
          const latestTurn = isProactiveWake ? findLatestUserTurn(messages).message : null;
          const restrictionId = isProactiveWake ? messageIdOf(latestTurn) : request?.turnId;
          return currentTurnRestricted(ctx, sessionId, request, restrictionId, ids) ? [] : messages;
        };
        const turnMessages = read();
        const turnLookup = findLatestUserTurn(turnMessages);
        const turn = turnLookup.message;
        const turnKind = getMessageSourceKind(turn);
        const priorHumanTurn = isProactiveWake ? findLatestRealHumanTurn(turnMessages, turnLookup.index) : null;
        const isLifeSession = isLifeAutoSession(sessionId);
        const turnId = messageIdOf(turn) ?? turn;
        const fp = fingerprint(turn);
        const priorFp = fingerprint(priorHumanTurn);
        if (!available() || exec?.signal?.aborted || !turn
            || (turnKind !== 'user' && !isProactiveWake)
            || (isProactiveWake && (!priorHumanTurn || matchesPrivateKeyword(originalText(priorHumanTurn))))
            || matchesPrivateKeyword(originalText(turn)) || matchesPrivateKeyword(extractTextFromMessage(turn))
            || requestIsPrivate()) {
          return status('blocked');
        }
        if ((!request && generation != null && !isProactiveWake && !isLifeSession)
            || (turn.sessionId != null && validatedSessionId(turn.sessionId) !== sessionId)
            || (request && (request.turnId !== turnId || request.generation !== generation
              || request.sessionId !== sessionId || request.fp !== fp))) {
          return status('blocked');
        }
        const priorRecall = recallByTurn.get(turn) || (request?.turnId === turnId ? request.recall : null);
        const projection = qqProjection(ctx, sessionId, turn);
        if (projection?.isolated) return status('blocked');
        const humanText = isProactiveWake || isLifeSession ? ''
          : stripQqPlaceholders(projection?.directHumanText ?? extractTextFromMessage(turn,true));
        if (matchesPrivateKeyword(humanText)) return status('blocked');
        const exposure = resolveMoodExposure(sessionId, { readOnly: true });
        if (preflightGate(exposure, runtimeConfig) === 'unavailable') return status('blocked');
        const worker = getWorker();
        if (!requestCurrent() || worker?.isForgetFrozen?.()) return status('blocked');
        const forgetEpoch = worker?.getForgetEpoch?.();
        const auto = priorRecall && priorRecall.fp === fp && priorRecall.forgetEpoch === forgetEpoch
          && request?.revision === counters.privacyRevision && priorRecall.authVersion === exposure.authVersion
          && priorRecall.recallCacheKey === exposure.recallCacheKey ? priorRecall : null;
        if (exposure.privateMode) {
          return status('blocked');
        }
        const previous = attempts.get(session);
        const attempt = previous?.turnId === turnId && previous.generation === generation && previous.request === request
          ? previous : { turnId, generation, request, calls:0, remaining: ACTIVE_MAX_QUERIES, results: new Map() };
        attempts.set(session, attempt);
        if (++attempt.calls > 4) return status('limit_reached');
        // A directed lookup narrows scope and may ask for unseen sections.
        const dateDetail = /日期|哪天|几号|什么时候|时间/u.test(query);
        const topic = normalizeEvidence(query).replace(/日期|哪天|几号|什么时候|时间|[？?\s]/gu,'');
        if (!directed && !isProactiveWake && !isLifeSession && auto?.hintState === 'S1'
            && request?.recall===auto && request?.streamObserved
            && auto.items?.some(item => item.tier === 'A' && !item.excerpt && item.answersCurrentTurn
              && topic.length >= 2 && normalizeEvidence(item.text).includes(topic)
              && (!dateDetail || item.text.split(/[。！？\n]/u).some(s=>normalizeEvidence(s).includes(topic)
                && /\d{1,2}(?:月|[-/])\d{1,2}|\d{1,2}日/u.test(s))))) {
          return { status:'already_loaded', code:'S1_CONTEXT_SUFFICIENT' };
        }

        if (typeof worker?.call !== 'function' || worker.getState?.() !== 'READY') {
          return status('unavailable');
        }
        const turnText = (isProactiveWake || isLifeSession) ? query : humanText;
        const turnPlan = (isProactiveWake || isLifeSession)
          ? { intentScore: 3, currentQuery: query }
          : planRecallQuery(turnText, recentMessages(turnMessages, turnLookup.index), {
            readMessage: (message) => extractTextFromMessage(message, true), clean: stripQqPlaceholders, isPrivate: matchesPrivateKeyword,
          }, { intentGate: true, focusedRecall: true, scope:{sid:sessionId,epoch:exposure.policy?.binding_epoch ?? turn.source?.bindingEpoch,
              identity:exposure.policy?.identity_scope,qq:isQqOrigin(turn.source?.platform,sessionId,turn.source?.rpcId),
              now:saidAt(turn),task:turn.source?.taskId ?? exec?.activeTaskId} });
        // Auto-recall skips affect grading only. Keep the human turn for worker policy checks.
        const selfInitiated = !isProactiveWake && !isLifeSession
          && ['small_talk_skip', 'session_only_skip', 'low_intent_skip'].includes(turnPlan.gate);
        const independent = selfInitiated || isProactiveWake || isLifeSession || turnPlan.gate==='context_unresolved'
          || (!evidenceTerms(query).some(evidenceMatcher(humanText)) && !/那个|刚才|上次|继续/u.test(humanText));
        const key = query.normalize('NFKC').toLowerCase().replace(/\s+/gu, ' ');
        // Autonomous, shielded, or noTrace sessions strictly block private recall.
        const allowPrivate = !isLifeSession
          && !exposure.shielded
          && !exposure.noTrace
          && runtimeConfig.allowPrivateRecall === true;
        // Privacy / exposure can change between calls within the same turn.
        const revision = counters.privacyRevision;
        const cacheKey = JSON.stringify([sessionId, runtimeConfig.retrieval_profile, false, revision, runtimeConfig.shadow, exposure.noTrace, allowPrivate, exposure.shielded,
          exposure.workLocked, exposure.suppressWork, exposure.moodRuntime?.mode,
          exposure.recallCacheKey, exposure.authVersion, forgetEpoch, fp, key, source, section, actor, offset]);
        // Cache candidates only. Re-run permission, evidence and deduplication checks on every hit.
        const cached = attempt.results.get(cacheKey);
        if (!cached && attempt.remaining <= 0) return status('limit_reached');
        if (!cached) attempt.remaining--;

        const hasIdentifier = explicitAnchors.length > 0 || /\b(?:[A-Z]{2,4}|\d+)\b/u.test(query);
        const reference = !independent && auto?.referenceContext;
        const focusedQuery = ([...query].length < 16 || !hasIdentifier) && reference
          && !requestIsPrivate() && !matchesPrivateKeyword(reference)
          ? `关于${reference}，${query}` : queryPlan.focusedQuery;
        const params = cached?.params ?? { ...admission(exposure,humanText,sessionId,turn,ACTIVE_MAX_QUERIES-attempt.remaining),
          allow_private:allowPrivate };
        let result;
        try {
          const promise = cached?.promise ?? worker.call('recall.query', {
            query: queryPlan.query, focused_query: [...focusedQuery].slice(0, 220).join(''),
            mode: 'local', purpose: 'active',
            retrieval_profile:runtimeConfig.retrieval_profile, k: 8, budget: 1200, allow_private: allowPrivate,
            shadow: Boolean(runtimeConfig.shadow),
            autonomous: isProactiveWake || isLifeSession,
            ...params,
            suppress_work: exposure.suppressWork,
            session_id: sessionId, privateMode: Boolean(runtimeConfig.privateMode),
            noTraceMode: Boolean(exposure.noTrace),
            shielded: exposure.shielded,
            ...(exposure.moodRuntime ? { mood_runtime: exposure.moodRuntime } : {}),
            ...(isLifeSession ? { turn_zone: 'daily' } : (exposure.workLocked ? { turn_zone: 'work' } : {})),
            ...(source ? { source_filter: source } : {}), ...(section ? { section_filter: section } : {}),
            ...(actor ? { actor_filter: actor } : {}), ...(offset > 0 ? { offset } : {}),
            context_anchors: queryPlan.anchors, query_terms: evidenceTerms(queryPlan.query),
            contextual_terms: queryPlan.contextualTerms,
            current_terms: evidenceTerms(query), deadline_ts: (Date.now() + ACTIVE_TIMEOUT_MS - 40) / 1000,
          }, ACTIVE_TIMEOUT_MS);
          attempt.results.set(cacheKey,{promise,params});
          result = await promise;
        } catch {
          attempt.results.delete(cacheKey);
          return status('unavailable');
        }
        const latestMessages = read();
        const latestLookup = findLatestUserTurn(latestMessages);
        const latest = latestLookup.message;
        const latestHuman = isProactiveWake ? findLatestRealHumanTurn(latestMessages, latestLookup.index) : null;
        if (!requestCurrent() || getWorker() !== worker) return status('blocked');
        if (!available() || revision !== counters.privacyRevision || exec?.signal?.aborted || (messageIdOf(latest) ?? latest) !== turnId
            || fingerprint(latest) !== fp || fingerprint(latestHuman) !== priorFp
            || matchesPrivateKeyword(originalText(latestHuman)) || matchesPrivateKeyword(originalText(latest))
            || requestIsPrivate() || matchesPrivateKeyword(extractTextFromMessage(latest))) {
          return status('blocked');
        }

        const postExposure = resolveMoodExposure(sessionId, { readOnly: true });
        if (preflightGate(postExposure, runtimeConfig) === 'unavailable' || postExposure.privateMode
            || postExposure.recallCacheKey !== exposure.recallCacheKey
            || postExposure.authVersion !== exposure.authVersion || worker.isForgetFrozen?.()
            || worker.getForgetEpoch?.() !== forgetEpoch
            || forgetEpoch != null && result?.forgetEpoch != null && result.forgetEpoch !== forgetEpoch) return status('blocked');
        if (['aborted','stale'].includes(result?.recall_state)) return status('unavailable');
        const permitted = !isLifeSession
          && !postExposure.shielded
          && !postExposure.noTrace
          && runtimeConfig.allowPrivateRecall === true;
        const terms = evidenceTerms(query);
        const { anchors, contextualTerms } = queryPlan;
        const turnNames = independent ? [] : evidenceTerms(turnPlan.referenceContext || turnPlan.currentQuery || turnText);
        const focusNames = [...new Set([
          ...explicitAnchors.map(normalizeEvidence),
          ...turnNames.filter((term) => /^[a-z][a-z0-9._-]{4,}$/u.test(term) && terms.includes(term)),
        ])];
        const sectionNumber = /^[0-9]+(?:\.[0-9]+)*$/u.test(section)
          ? new RegExp(`(?<![0-9.])${section.replace(/\./gu, '\\.')}(?![0-9A-Za-z]|\\.[0-9])`, 'u') : null;
        const actorKey = actor ? normalizeEvidence(actor) : '';
        const actorMatcher = actorKey
          ? new RegExp(
            `${/^[a-z0-9_]/u.test(actorKey) ? '(?<![a-z0-9_])' : ''}${actorKey.replace(/[.*+?^$()|[\]\\]/gu, '\\$&')}${/[a-z0-9_]$/u.test(actorKey) ? '(?![a-z0-9_])' : ''}`,
            'u',
          ) : null;
        const inScope = (item) => {
          if (hasFilter) {
            const heading = String(item.heading_full || '');
            return (!source || String(item.source || '').replace(/\\/gu, '/').toLowerCase().includes(source.toLowerCase()))
              && (!section || (sectionNumber ? sectionNumber.test(heading) : heading.toLowerCase().includes(section.toLowerCase())))
              && (!actorMatcher || actorNameMatches(item.speaker, actor)
                || actorMatcher.test(normalizeEvidence(item.text || '')));
          }
          return !focusNames.length || item.routes?.includes('linked_section')
            || focusNames.some(evidenceMatcher(`${item.source || ''}\n${item.heading_full || item.subject || item.heading || ''}\n${item.text}`));
        };
        const activeEvidenceCtx = {
          ...(result?.evidence_context && typeof result.evidence_context === 'object' ? result.evidence_context : {}),
          ...(postExposure.moodRuntime && { mode: postExposure.moodRuntime.mode }),
          purpose: 'active',
          autonomous: isLifeSession || isProactiveWake,
          allowPrivateRecall: permitted && result?.evidence_context?.allowPrivateRecall !== false,
          fallback: Boolean(result?.evidence_context?.fallback || result?.fallback || result?.rerank_fallback
            || ['L2','L3'].includes(result?.level)),
          turnZone: result?.turn_zone === 'work' ? 'work' : result?.evidence_context?.turnZone ?? result?.turn_zone,
          privateMode: Boolean(runtimeConfig.privateMode),
          noTraceMode: postExposure.noTrace,
          shielded: postExposure.shielded,
          workLocked: postExposure.workLocked,
          suppressWork: postExposure.suppressWork,
          w_work: postExposure.wWork,
        };
        const currentItems = (items) => request?.turnId === turnId && request.revision === revision
          && Object.hasOwn(request, 'correction')
          ? withoutContested(items || [], request.correction) : items;
        if (runtimeConfig.retrieval_profile === 'c1_shadow') return status('no_match');
        const allowed = filterAllowedRecallItems(currentItems(result?.items), permitted, postExposure)
          .filter((item) => inScope(item));
        const admitted = gradeRecallItems(allowed, queryPlan.query, query, {
            selfInitiated: independent, intent: independent ? 3 : (turnPlan.intentScore ?? 3), anchors, contextualTerms,
            currentQuestion: independent ? query : turnText, activeLookup: true,
            exposure: activeEvidenceCtx,
          }).items;
        // Older hosts may only supply a turn-local list. It can suppress a
        // duplicate, but never supply reference text or an authorization.
        const shown = auto ?? (priorRecall?.fp == null ? priorRecall : null);
        const alreadyShown = (shown?.items || []).flatMap((item) => [item, item.renderedSibling].filter(Boolean));
        const comparable = (value) => normalizeEvidence(value).replace(/\s+/gu, ' ').trim();
        const seen = new Set(alreadyShown.map(({ text }) => comparable(text)));
        const seenIds = new Set(alreadyShown.map(item=>item.id).filter(id=>id!=null));
        const windowOptions = { anchors: explicitAnchors, currentTerms: terms, queryTerms: evidenceTerms(queryPlan.query), maxChars: 900 };
        const items = admitted.filter(({ tier }) => tier !== 'C')
          .toSorted((a, b) => a.tier.localeCompare(b.tier))
          .flatMap((item) => {
            if (seenIds.has(item.id)) return [];
            const window = answerWindow(item,item.text,windowOptions);
            const body = comparable(window.text);
            if (!body || !inScope({ ...item, text: window.text }) || [...seen].some((text) => text.includes(body))) return [];
            let text = window.text;
            if ([...seen].some((shown) => shown && body.includes(shown))) {
              text = text.split(/\r?\n|(?<=[。！？])|(?<=[.!?])\s+/u)
                .filter((line) => line.trim() && ![...seen].some((shown) => shown.includes(comparable(line))))
                .join('\n');
              if (!text.trim() || (!hasFilter
                  && !terms.some(evidenceMatcher(text)) && !answersRequestedDetail(text, query))) return [];
            }
            if (!retainedBody(item,text,windowOptions)) return [];
            if (item.id != null) seenIds.add(item.id);
            seen.add(comparable(text));
            const hasStamp = Boolean(formatAttributionStamp(item));
            return [{ ...item, text: hasStamp ? text : withProvenance(item, text), excerpt: text !== window.text || window.excerpt || item.window?.excerpt }];
          });
        const seenArchives = new Set();
        const coldMatches = Array.isArray(result?.cold_matches)
          ? currentItems(result.cold_matches).filter((item) => allowsZoneEvidence(item, activeEvidenceCtx)
            && (permitted || item.privacy !== 'private')
            && inScope(item) && corroborates(item.text, query, item.parts, item.heading_full || item.heading || item.subject || '')
            && retainedBody(item,item.text,windowOptions)
            && !containsCredential(item.subject, item.text)).filter(item=>{
              const body = comparable(item.text);
              if (!Number.isSafeInteger(item.archive_id) || seenArchives.has(item.archive_id)
                  || [...seen].some(t=>t && (t.includes(body) || body.includes(t)))) return false;
              seenArchives.add(item.archive_id);
              seen.add(body);
              return true;
            }) : undefined;
        const rawWorkerItems = Array.isArray(result?.items) ? result.items : [];
        const workerIndexById = new Map();
        for (let i = 0; i < rawWorkerItems.length; i += 1) {
          const id = rawWorkerItems[i]?.id;
          if (id != null && !workerIndexById.has(id)) workerIndexById.set(id, i);
        }
        let eligibleMaxIdx = -1;
        for (const item of items) {
          const idx = workerIndexById.get(item.id);
          if (idx !== undefined && idx > eligibleMaxIdx) eligibleMaxIdx = idx;
        }
        const replyStatus = items.length || coldMatches?.length ? 'found'
          : result?.recall_state === 'deadline' ? 'timeout'
            : result?.recall_state === 'busy' ? 'unavailable' : 'no_match';
        const baseReply = {
          status: replyStatus,
          requestId:params.requestId,
          evidence: items.map(item => {
            const { id, source, heading_full, heading, text, retrieval_rank, tier, excerpt } = item;
            return { id, source, heading: heading_full || heading || '', text,
              rank: retrieval_rank, tier, excerpt: Boolean(excerpt) };
          }),
          ...(coldMatches ? { coldMatches } : {}),
          ...(offset > 0 ? { offset } : {}),
          ...(replyStatus === 'no_match' && hasFilter ? { hint: { retry: 'drop_filter' } } : {}),
        };
        // Keep non-sensitive attribution and structural metadata available to the
        // trimmer without including private classification fields in the tool response.
        const boundOpts = {
          ...windowOptions,
          originals: new Map(items.map(item => [item.id, {
            id: item.id,
            kind: item.kind,
            subject: item.subject,
            heading: item.heading,
            heading_full: item.heading_full,
            source: item.source,
            text: item.text,
            observed_at: item.observed_at ?? null,
            speaker: item.speaker ?? null,
            provenance: item.provenance ?? null,
          }])),
        };
        const computePagination = (ids) => {
          if (!ids.length) return {};
          let maxSurvivingIdx = -1;
          for (const id of ids) {
            const idx = workerIndexById.get(id);
            if (idx !== undefined && idx > maxSurvivingIdx) maxSurvivingIdx = idx;
          }
          const truncated = maxSurvivingIdx >= 0 && maxSurvivingIdx < eligibleMaxIdx;
          if (!truncated && result?.has_more !== true) return {};
          const workerNext = Number.isInteger(result?.next_offset) && result.next_offset > offset
            ? result.next_offset
            : offset + rawWorkerItems.length;
          const nextPos = truncated ? offset + maxSurvivingIdx + 1 : workerNext;
          return nextPos <= 24 ? { hasMore: true, nextOffset: nextPos } : {};
        };
        const initialPage = replyStatus === 'found' && items.length && result?.has_more === true
          ? {
            hasMore: true,
            ...(Number.isInteger(result.next_offset) && result.next_offset >= 0 && result.next_offset <= 24
              ? { nextOffset: result.next_offset } : {}),
          }
          : {};
        let bound = boundedSearch({ ...baseReply, ...initialPage }, runtimeConfig.activeTokenBudgetEnabled, boundOpts);
        let appliedPage = initialPage;
        for (let pass = 0; pass < 2; pass += 1) {
          const nextPage = computePagination(bound.survivingIds);
          if (nextPage.hasMore === appliedPage.hasMore && nextPage.nextOffset === appliedPage.nextOffset) break;
          const nextBound = boundedSearch({ ...baseReply, ...nextPage }, runtimeConfig.activeTokenBudgetEnabled, boundOpts);
          if (bound.survivingIds.length > 0 && nextBound.survivingIds.length === 0) break;
          appliedPage = nextPage;
          bound = nextBound;
        }
        const { rendered, value: pruned, survivingIds, archiveIds } = bound;
        const hot = survivingIds.flatMap((id,i)=>{
          const item = items.find(it=>it.id!=null && it.id===id);
          return item ? [{...item,...pruned.evidence[i]}] : [];
        });
        const cold = archiveIds.map(id=>coldMatches.find(it=>it.archive_id===id)).filter(Boolean);
        const survivors = [...hot,...cold];
        if (!isLifeSession && !cached && !exposure.noTrace && !postExposure.noTrace
            && !runtimeConfig.noTraceMode && !runtimeConfig.privateMode) {
          const turnPlatform = turn.source?.platform ?? turn.meta?.source?.platform;
          const fields = (counters.retrievalTraceFields ?? retrievalTraceFields)(params, result, runtimeState);
          pushTrace({
            ...fields,
            channel: isQqOrigin(turnPlatform, sessionId, turn.source?.rpcId ?? turn.meta?.source?.rpcId)
              ? 'qq' : String(turnPlatform || 'tool'),
            query: survivors.some((item) => item.privacy === 'private') ? '[REDACTED]' : '[MASKED]',
            gate: 'active_search',
            backendUsed: result?.backend_used || null,
            rerankModelUsed: result?.rerank_model_used || null,
            rerankMs: result?.rerank_ms ?? null,
            injected: 0, evidenceCount: survivors.length, elapsedMs: elapsed(),
            fallback: Boolean(fields.rerankFallback || fields.embedFallback || ['L2', 'L3'].includes(fields.level)),
            items: sanitizeTraceItems(survivors, false),
          });
        }
        if (survivors.length) {
          const autonomous = isLifeSession || isProactiveWake;
          adoption.stage({ active:true,sessionId,fp,worker,params,exposure,rendered,autonomous,turnKind,
            turnRequest:request, requestCurrent, generation,
            toolCallId:exec?.callId ?? exec?.toolCallId ?? exec?.toolCall?.id, hostRequestId:exec?.requestId,
            result:autonomous ? {forgetEpoch:result?.forgetEpoch} : result,
            bodies:[...hot.map(x=>({id:x.mem_id,chunk:x.id,text:x.text})),
              ...(pruned.coldMatches ?? []).map(x=>({archiveId:x.archive_id,text:x.text}))],
            ids:hot.map(x=>x.mem_id).filter(Number.isSafeInteger),
            archiveIds:cold.filter(x=>x.can_reactivate).map(x=>x.archive_id).filter(Number.isSafeInteger) });
        }
        return pruned;
      },
    };
    const definition = projectToolLoading(tool, config?.provider, config?.model);
    for (const property of Object.values(definition.parameters.properties)) Object.freeze(property);
    Object.freeze(definition.parameters.properties);
    Object.freeze(definition.parameters.required);
    Object.freeze(definition.parameters);
    Object.freeze(definition.output.schema);
    Object.freeze(definition.output);
    Object.freeze(definition);
    if (typeof ctx.inject === 'function') {
      ctx.inject(['tools'], toolCtx => toolCtx.tools?.register?.(definition));
    } else if (typeof ctx.tools?.register === 'function') {
      const dispose = ctx.tools.register(definition);
      if (typeof dispose === 'function') ctx.on?.('dispose', dispose);
    } else return;
    registered = true;
  }

  return syncActiveTool;
}
