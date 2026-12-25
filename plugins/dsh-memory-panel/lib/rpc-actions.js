import { protectedExposure, redactWriteResult } from './exposure.js';

export function createRpcActions({
  sandbox, worker, getAutoRecallSnapshot, updateLocalRecallConfig, buildDegradedOverview,
  getPanelExposure, getDshMood, governance, state, broadcastPanelEvent, syncProspectiveCache,
  isPanelPrivateMode,
}) {
  // The health audit is global. Share only the outstanding RPC across SSE refreshes.
  let pendingHealth = null;

  async function dispatchAction(endpoint, payload, autoRecall, privateMode, sandboxParams) {
    if (state?.reconnecting && !['overview', 'worker_retry', 'cloud_route_status', 'effective_config',
      'recall_config', 'auto_recall_config', 'forget', 'retire'].includes(endpoint)) {
      try { await state.reconnecting; } catch {}
    }
    const sid = payload?.session_id ?? payload?.sessionId ?? 'desktop';
    const exposure = () => getPanelExposure?.(sid) ?? {};
    const isFrozen = (exp) => Boolean(state?.forgetFrozen || exp?.forgetFrozen || exp?.policy?.forgetFrozen);
    const forgetFrozenError = () => Object.assign(new Error('forget_frozen'), { code: -32002 });
    const protectedView = (exp = exposure()) => Boolean(privateMode || payload?.private_mode
      || payload?.privateMode || payload?.shielded || protectedExposure(exp));
    const overviewPolicy = () => {
      const exp = exposure();
      return {
        supportsV2: sandbox,
        shielded: protectedView(exp) || isFrozen(exp),
        workLocked: exp.workLocked,
        session_id: sid,
        forgetEpoch: state?.forgetEpoch ?? 0,
      };
    };
    const governanceCall = async (method, params, timeout = 4000, { allowDuringForget = false } = {}) => {
      const exp = exposure();
      if (!allowDuringForget && isFrozen(exp)) {
        throw forgetFrozenError();
      }
      if (protectedView(exp)) {
        throw Object.assign(new Error('protected_view'), { code: -32002 });
      }
      const forgetRev = state?.forgetRevision;
      const result = await worker.call(method, params, timeout);
      const postExp = exposure();
      const frozenMidFlight = !allowDuringForget && (isFrozen(postExp) || forgetRev !== state?.forgetRevision);
      return frozenMidFlight || protectedView(exp) || protectedView(postExp) ? redactWriteResult(result) : result;
    };

    switch (endpoint) {
      case 'overview': {
        try {
          pendingHealth ??= Promise.resolve(worker.call('health.status', {}, 4500))
            .finally(() => { pendingHealth = null; });
          const health = await pendingHealth;
          return {
            ...health,
            ...overviewPolicy(),
            local_models: health.local_models ?? null,
            retrievalHealth: health.retrieval_health ?? null,
            degraded: health.state === 'DEGRADED',
            degradedReason: health.warmup_error || worker.getDegradedReason() || null,
            nextRetryAt: worker.getNextRetryAt(),
            autoRecall: getAutoRecallSnapshot(),
          };
        } catch (err) {
          return { ...await buildDegradedOverview(err?.message || String(err)), ...overviewPolicy() };
        }
      }
      case 'worker_retry': {
        worker.retryNow();
        return buildDegradedOverview(null);
      }
      case 'search': {
        const exp = exposure();
        const empty = { items: [], cold_items: [], total: 0, redacted: true };
        if (isFrozen(exp)) return empty;
        if (!sandbox && protectedView(exp)) return empty;
        const forgetRev = state?.forgetRevision;
        const hideAll = Boolean(exp.priv || privateMode || payload?.private_mode || payload?.privateMode);
        const result = await worker.call('memory.search', sandbox ? {
          ...sandboxParams,
          session_id: sid,
          privateMode: hideAll,
          panel_management: true,
          // Panel form fields are not a human dialogue turn.
          current_user_text: '',
          allow_private: !protectedView(exp) && (!exp.hasMood || exp.policy?.allowPrivateRecall === true),
          ...(protectedView(exp) ? { shielded: true } : {}),
        } : sandboxParams, 4000);
        const postExp = exposure();
        if (isFrozen(postExp) || forgetRev !== state?.forgetRevision || protectedView(exp) || protectedView(postExp)) {
          return empty;
        }
        return result;
      }
      case 'graph_preview': {
        const empty = { nodes: [], edges: [], redacted: true };
        const exp = exposure();
        if (isFrozen(exp) || protectedView(exp)) return empty;
        const forgetRev = state?.forgetRevision;
        const graph = await worker.call('graph.preview', sandboxParams, 4000);
        const postExp = exposure();
        return isFrozen(postExp) || forgetRev !== state?.forgetRevision || protectedView(postExp) ? empty : graph;
      }
      case 'recall_traces': {
        const exp = exposure();
        return {
          traces: autoRecall && !isFrozen(exp) && !protectedView(exp) ? autoRecall.getRecentTraces() : [],
          state: autoRecall ? autoRecall.getRuntimeState() : { status: worker.getState() },
          config: autoRecall ? autoRecall.getRuntimeConfig() : getAutoRecallSnapshot().config,
        };
      }
      case 'cloud_route_status':
        return state.routeStatus();
      case 'effective_config':
      case 'recall_config':
        return state.effective.read();
      case 'auto_recall_config': {
        // Empty legacy reads must not call updateRuntimeConfig. The panel uses explicit patches.
        if (!Object.keys(payload ?? {}).some(key => !['endpoint', 'session_id', 'sessionId'].includes(key))) {
          return state.effective.read();
        }
        const prevCfg = autoRecall ? (autoRecall.getRuntimeConfig?.() || {}) : getAutoRecallSnapshot().config;
        const prevPrivate = prevCfg.privateMode === true;
        const prevNoTrace = prevCfg.noTraceMode === true;
        const nextCfg = autoRecall
          ? autoRecall.updateRuntimeConfig(payload)
          : updateLocalRecallConfig(payload);
        const resolvedNext = nextCfg?.config || nextCfg || {};
        const nextPrivate = resolvedNext.privateMode === true;
        const nextNoTrace = resolvedNext.noTraceMode === true;
        const changed = nextPrivate !== prevPrivate || nextNoTrace !== prevNoTrace;
        const synced = changed && sandbox
          && governance.syncPrivacy('*', { privateMode: nextPrivate, noTraceMode: nextNoTrace });
        if (nextPrivate !== prevPrivate) {
          getDshMood()?.notifyPrivateMode?.(nextPrivate);
          broadcastPanelEvent('mood', { sessionId: '*', reason: 'private_mode', privateMode: nextPrivate });
          await syncProspectiveCache?.({ privateOverride: nextPrivate });
        }
        if (nextNoTrace !== prevNoTrace) {
          const moodSvc = getDshMood();
          if (moodSvc && (typeof moodSvc.isNoTraceMode !== 'function' || moodSvc.isNoTraceMode() !== nextNoTrace)) {
            moodSvc.notifyNoTraceMode?.(nextNoTrace);
          }
          broadcastPanelEvent('mood', { sessionId: '*', reason: 'no_trace_mode', noTraceMode: nextNoTrace });
        }
        if (synced && !await synced) throw new Error('privacy_sync_unavailable');
        await state.syncRuntime?.();
        // Preserve the settings UI response without echoing the user's keyword list or error text.
        const { privateKeywords: _privateKeywords, ...visible } = resolvedNext;
        return { config: visible, state: { status: nextCfg.state?.status } };
      }
      case 'retire_preview':
        return governanceCall('memory.retire_preview', payload, 4000);
      case 'forget':
      case 'retire': {
        const permanent = endpoint === 'forget';
        if (protectedView()) throw new Error('protected_view');
        const send = () => governanceCall(
          permanent ? 'memory.permanent_forget' : 'memory.retire',
          sandboxParams,
          4000,
          { allowDuringForget: sandbox },
        );
        const result = await (sandbox ? governance.erase(send) : send());
        if (permanent && result?.permanent === true) {
          const receipt = {};
          for (const key of ['ok', 'permanent', 'forgetEpoch', 'epoch', 'index_generation', 'removed', 'tombstones', 'mirrors']) {
            if (Object.hasOwn(result, key)) receipt[key] = result[key];
          }
          return receipt;
        }
        return result;
      }
      case 'unretire': {
        const res = await governanceCall('memory.unretire', sandboxParams, 4000);
        if (sandbox && !privateMode && !isPanelPrivateMode()) void syncProspectiveCache?.();
        return res;
      }
      case 'edit': {
        const result = await governanceCall('memory.edit_or_create', sandboxParams, 4000);
        if (result?.ok) {
          syncProspectiveCache?.invalidate?.();
          if (sandbox && !isPanelPrivateMode()) void syncProspectiveCache?.();
        }
        return result;
      }
      case 'hot_proposals':
      case 'oplog': {
        const proposals = endpoint === 'hot_proposals';
        const empty = { [proposals ? 'proposals' : 'entries']: [], redacted: true };
        const exp = exposure();
        if (isFrozen(exp) || protectedView(exp)) return empty;
        const forgetRev = state?.forgetRevision;
        const result = await worker.call(proposals ? 'hot.list_proposals' : 'oplog.list', payload, 4000);
        const postExp = exposure();
        return isFrozen(postExp) || forgetRev !== state?.forgetRevision || protectedView(postExp) ? empty : result;
      }
      case 'hot_propose':
        return governanceCall('hot.propose', sandboxParams, 4000);
      case 'hot_apply':
        return governanceCall('hot.apply', sandboxParams, 4000);
      case 'hot_reject':
        return governanceCall('hot.reject', sandboxParams, 4000);
      case 'rollback': {
        const res = await governanceCall('oplog.rollback', sandboxParams, 4000);
        if (sandbox && !privateMode && !isPanelPrivateMode()) void syncProspectiveCache?.();
        return res;
      }
      default:
        throw new Error(`Unknown /dsh-mem endpoint: ${endpoint}`);
    }
  }

  return dispatchAction;
}
