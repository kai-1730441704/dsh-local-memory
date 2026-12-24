import { dialogueOnly, modeOffOnly, protectedExposure, workOnly } from './exposure.js';

export function createGovernance({
  state, worker, getPanelExposure, getAutoRecall, getDshMood, getContinuity, broadcastPanelEvent,
  syncProspectiveCache, clearClaims, isPanelPrivateMode, isPanelNoTraceMode,
}) {
  let pending = 0;
  let uncertain = false;
  let privacyReady = false;
  const scopes = new Map();
  state.forgetEpoch = 0;
  let retry;
  let reconciliation = 0;

  function invalidate() {
    state.forgetRevision = (state.forgetRevision ?? 0) + 1;
    syncProspectiveCache?.invalidate?.();
    clearClaims?.();
  }

  const consumers = [
    [getAutoRecall, (api, info) => api.forget?.(info)],
    [getDshMood, api => api.forgetMaterial?.(state.forgetEpoch)],
    [getContinuity, (api, info) => api.forgetMaterial?.(info.sessionIds ?? [], info)],
  ];

  function notify(info, transition = false) {
    for (const [get, forget] of consumers) {
      try {
        const api = get?.();
        if (!api) continue;
        if (transition && typeof api.onForgetStateChanged === 'function') api.onForgetStateChanged(info);
        // Older consumers still need immediate revocation. Never erase on thaw.
        else if (!transition || (info.frozen && pending > 0)) forget(api, info);
      } catch { /* An unloading plugin cannot suppress its peers. */ }
    }
  }

  function update() {
    const frozen = pending > 0 || uncertain;
    if (state.disposed || frozen === Boolean(state.forgetFrozen)) return;
    state.forgetFrozen = frozen;
    if (frozen) invalidate();
    notify({ frozen, forgetEpoch: state.forgetEpoch }, true);
    broadcastPanelEvent?.('mood', { sessionId: '*', reason: 'forget_state', forgetFrozen: frozen });
    if (!frozen) {
      void syncProspectiveCache?.();
    }
  }

  function committed(info) {
    if (state.disposed || !Number.isSafeInteger(info?.forgetEpoch) || info.forgetEpoch <= state.forgetEpoch) return;
    state.forgetEpoch = info.forgetEpoch;
    invalidate();
    notify(info);
    broadcastPanelEvent?.('mood', { sessionId: '*', reason: 'forget', forgetEpoch: state.forgetEpoch, shielded: true });
    if (!state.forgetFrozen) void syncProspectiveCache?.();
  }

  function dispose() {
    clearTimeout(retry);
    reconciliation++;
  }

  async function reconcile() {
    if (state.disposed) return;
    clearTimeout(retry);
    const ticket = ++reconciliation;
    const proc = worker.proc;
    const current = () => !state.disposed && ticket === reconciliation && proc === worker.proc;
    try {
      const info = await worker.call('privacy.status', {});
      if (!current()) return;
      if (!Number.isSafeInteger(info?.forgetEpoch) || info.forgetEpoch < state.forgetEpoch) {
        throw new Error('invalid_forget_epoch');
      }
      committed({ ...info, reconciled: true });
      uncertain = false;
      update();
    } catch {
      if (current()) {
        uncertain = true;
        update();
        retry = setTimeout(reconcile, 2000);
        retry.unref?.();
      }
    }
  }

  async function erase(send) {
    pending++;
    update();
    try {
      const result = await send();
      if (Number.isSafeInteger(result?.forgetEpoch) && result.forgetEpoch >= state.forgetEpoch) committed(result);
      else uncertain = true;
      return result;
    } catch (error) {
      uncertain = true;
      throw error;
    } finally {
      pending--;
      update();
      if (uncertain) void reconcile();
    }
  }

  function privacyLoaded() {
    try {
      const ar = getAutoRecall?.();
      if (!ar) return true;
      return Boolean(ar.getRuntimeConfig?.());
    } catch {
      return false;
    }
  }

  function syncPrivacy(sid, override, propagateError = false) {
    const global = !sid || sid === '*';
    if (global && !override && !privacyLoaded()) {
      // Preserve the durable block during plugin startup or reload.
      privacyReady = false;
      scopes.delete('*');
      worker.abortReverse?.();
      return Promise.resolve(false);
    }
    const exp = global ? null : getPanelExposure(sid);
    const p = exp?.policy;
    const hasPolicyHost = Boolean(exp?.hasMood);
    const isDlgOnly = !global && dialogueOnly(exp);
    const dlgBase = isDlgOnly && typeof p?.dialogueBase === 'string' ? p.dialogueBase : null;
    const payload = global
      ? (override ?? { privateMode: isPanelPrivateMode(), noTraceMode: isPanelNoTraceMode() })
      : {
          session_id: sid,
          binding_epoch: p?.binding_epoch,
          profile_id: p?.profile_id,
          identity_scope: p?.identity_scope,
          authVersion: p?.authVersion,
          workLock: (hasPolicyHost && !p) || protectedExposure(exp),
          workOnly: workOnly(exp),
          modeOffOnly: modeOffOnly(exp),
          dialogueOnly: isDlgOnly,
          ...(dlgBase ? {
            dialogueBase: dlgBase,
            ...(dlgBase === 'work' ? { workLocked: true } : {}),
            ...(dlgBase === 'modeOff' ? { modeOff: true } : {}),
          } : {}),
        };
    const key = global ? '*' : sid;
    const token = JSON.stringify(payload);
    const resultForCaller = entry => propagateError ? entry.promise : entry.promise.catch(() => false);
    const ensureGlobal = !global && !privacyReady && privacyLoaded() ? syncPrivacy('*', undefined, propagateError) : null;
    const withGlobal = (promise, targetEntry) => {
      const checkReady = () => (!global ? (!privacyLoaded() || privacyReady) : privacyReady) && scopes.get(key) === targetEntry;
      return ensureGlobal
        ? Promise.all([ensureGlobal, promise]).then(([g, s]) => Boolean(g && s && checkReady()))
        : promise.then(ok => Boolean(ok && checkReady()));
    };
    const existing = scopes.get(key);
    if (existing?.token === token) return withGlobal(resultForCaller(existing), existing);
    if (global) privacyReady = false;
    if (payload.privateMode || payload.noTraceMode || payload.workLock || (!global && scopes.has(key))) {
      worker.abortReverse?.(global ? undefined : sid);
    }
    const entry = { token };
    scopes.set(key, entry);
    entry.promise = worker.call('privacy.sync', payload).then(result => {
      if (scopes.get(key) !== entry) return false;
      if (global) {
        privacyReady = Number.isSafeInteger(result?.forgetEpoch);
        if (!privacyReady) {
          scopes.delete(key);
          return false;
        }
      }
      if (result.forgetEpoch > state.forgetEpoch) committed({ ...result, reconciled: true });
      return true;
    }).catch(error => {
      if (scopes.get(key) !== entry) return false;
      scopes.delete(key);
      throw error;
    });
    return withGlobal(resultForCaller(entry), entry);
  }

  function authorize(meta) {
    if (!privacyReady || !privacyLoaded() || state.forgetFrozen || meta.forgetEpoch !== state.forgetEpoch ||
        isPanelPrivateMode() || isPanelNoTraceMode()) return false;
    const exp = getPanelExposure(meta.sessionId);
    if (protectedExposure(exp)) return false;
    if (!exp.hasMood) return true;
    const p = exp.policy;
    return p?.session_id === meta.sessionId
      && p.binding_epoch === meta.bindingInstanceId
      && p.authVersion === meta.authBaseVersion;
  }

  function disconnect() {
    clearTimeout(retry);
    reconciliation++;
    privacyReady = false;
    uncertain = true;
    scopes.clear();
    update();
  }

  function reconnect() {
    if (state.disposed) return;
    disconnect();
    const attempt = Promise.all([syncPrivacy(), reconcile()]).finally(() => {
      if (state.reconnecting === attempt) state.reconnecting = null;
    });
    state.reconnecting = attempt;
  }

  return { erase, committed, reconcile, disconnect, reconnect, syncPrivacy, authorize, dispose };
}
