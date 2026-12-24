export function createPanelSync({ state, sandbox, worker, isPanelPrivateMode, broadcastPanelEvent }) {
  let cacheEpoch = 0;
  const stale = revision => state.disposed || state.forgetFrozen || revision !== state.forgetRevision;

  function syncProspectiveCache({ privateOverride = null } = {}) {
    const revision = state.forgetRevision;
    const version = ++cacheEpoch;
    const run = async () => {
      if (stale(revision) || !sandbox) return null;
      const priv = privateOverride !== null ? Boolean(privateOverride) : isPanelPrivateMode();
      if (priv) {
        state.prospectiveLoops = [];
        return state.prospectiveLoops;
      }
      if (worker.getState() !== 'READY' || !worker.proc) return null;
      try {
        const proc = worker.proc;
        const res = await worker.call('prospective.list_due', { privateMode: false }, 2000);
        if (cacheEpoch !== version) return null;
        if (stale(revision) || worker.proc !== proc || isPanelPrivateMode()) return null;
        if (res && typeof res === 'object') {
          state.prospectiveLoops = Array.isArray(res.items) ? res.items : [];
          broadcastPanelEvent('memory', { reason: 'prospective_sync' });
        }
        return state.prospectiveLoops;
      } catch {
        return null;
      }
    };
    const next = run();
    state.prospectiveSyncTail = next.catch(() => {});
    return next;
  }

  syncProspectiveCache.invalidate = () => {
    cacheEpoch++;
    state.prospectiveLoops = [];
  };

  return { syncProspectiveCache };
}
