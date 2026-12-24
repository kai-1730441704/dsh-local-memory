// Only project named fields. Runtime configs can contain private keywords, paths and credentials.
export function createEffectiveConfig({ worker, getAutoRecall, getLocalRecallConfig, routeStatus }) {
  let first, last;

  function flags() {
    const recall = getAutoRecall()?.getRuntimeConfig?.() ?? getLocalRecallConfig?.();
    const profile = recall?.retrieval_profile ?? 'v2_safe';
    if (!['v2_safe', 'c1_live', 'c1_shadow'].includes(profile)) {
      throw new Error('runtime_config_unavailable');
    }
    const experiments = {
      careStateTopic: Boolean(recall?.careStateTopic),
      groundedAssociationEnabled: Boolean(recall?.groundedAssociationEnabled),
      activeTokenBudgetEnabled: Boolean(recall?.activeTokenBudgetEnabled),
    };
    return { retrievalProfile: profile, experiments };
  }

  function observeTurn() {
    try {
      const snapshot = flags();
      last = { observed: Boolean(snapshot), ...snapshot };
      first ??= last;
    } catch {
      // A plugin may still be loading. Never invent flags or stall a turn.
    }
  }

  async function read() {
    const current = await worker.call('effective_config', {}, 60000);
    const host = flags();
    const route = routeStatus();
    const enabled = route.enabled && current.cloudEnabled;
    const ready = enabled && route.ready && current.routeStatus === 'ready';
    return {
      ...host,
      workerProfile: current.retrievalProfile,
      profileMatched: current.retrievalProfile === host.retrievalProfile,
      modelAssets: current.modelAssets,
      vectorIndexes: current.vectorIndexes,
      cloudRoute: {
        ...route,
        enabled,
        ready,
        workerEnabled: current.cloudEnabled,
        status: !enabled ? 'disabled' : !route.ready ? route.status : current.routeStatus,
      },
      firstTurnTrace: first ? structuredClone(first) : { observed: false },
      lastTurnTrace: last ? structuredClone(last) : { observed: false },
    };
  }

  return { read, observeTurn };
}
