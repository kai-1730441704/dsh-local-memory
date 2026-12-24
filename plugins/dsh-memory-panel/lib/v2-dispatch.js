import { protectedExposure, redactWriteResult } from './exposure.js';
import { v2ReadFallbacks, v2Routes } from './routes.js';

export function createV2Dispatch({
  state, worker, getPanelExposure, NO_TRACE_BLOCKED_ENDPOINTS, isPanelPrivateMode,
  syncProspectiveCache,
}) {
  async function dispatchV2(endpoint, payload, privateMode) {
    const sid = payload.session_id ?? payload.sessionId ?? 'desktop';
    const isRead = Object.hasOwn(v2ReadFallbacks, endpoint);
    const readFallback = () => structuredClone(v2ReadFallbacks[endpoint]);
    const hidden = () => ({ ...readFallback(), supported: true, redacted: true, shielded: true });
    if (state?.reconnecting) {
      try { await state.reconnecting; } catch {}
    }
    const forgetRev = state?.forgetRevision;
    const exposure = getPanelExposure(sid);
    if (state?.forgetFrozen || exposure?.forgetFrozen || exposure?.policy?.forgetFrozen
        || payload?.forgetFrozen || payload?.forget_frozen) {
      if (isRead) return hidden();
      throw Object.assign(new Error('forget_frozen'), { code: -32002 });
    }
    privateMode = Boolean(
      privateMode || payload.privateMode === true || payload.private_mode === true
      || payload.priv === true || exposure.priv,
    );
    const noTrace = Boolean(
      exposure.noTrace || payload.noTraceMode === true || payload.no_trace_mode === true
      || payload.noTrace === true || payload.no_trace === true,
    );
    if (noTrace && NO_TRACE_BLOCKED_ENDPOINTS.has(endpoint)) {
      return { ok: false, skipped: 'no_trace_mode' };
    }
    const reqProtectedView = Boolean(
      protectedExposure(payload)
      || payload.protected === true
      || payload.protectedView === true || payload.protected_view === true
      || payload.restricted === true
      || payload.redacted === true
      || payload.shielded === true
      || payload.credentialBlocked === true || payload.credential_blocked === true
      || payload.hidden === true
      || payload.forgetFrozen === true || payload.forget_frozen === true,
    );
    const panelShielded = Boolean(
      reqProtectedView
      || exposure.shielded || exposure.modeOff || noTrace
      || exposure.workLocked || exposure.bystanderFrozen
      || exposure.policy?.shielded || exposure.policy?.workLocked
      || exposure.policy?.modeOff || exposure.policy?.noTrace,
    );
    if ((privateMode || panelShielded) && isRead) return hidden();
    if ((privateMode || panelShielded) && !isRead) return { ok: false, skipped: 'protected_view' };

    const { scoped_cache: _ignoredScopedCache, ...safePayload } = payload ?? {};
    const v2Params = {
      ...safePayload,
      session_id: sid,
      ...(endpoint === 'memory_reactivate_cold' && {
        current_user_text: '',
        allow_private: !panelShielded && (!exposure.hasMood || exposure.policy?.allowPrivateRecall === true),
      }),
      privateMode,
      profile_id: exposure.policy?.profile_id,
      identity_scope: exposure.policy?.identity_scope,
      binding_epoch: exposure.policy?.binding_epoch,
      shielded: panelShielded,
      noTraceMode: noTrace,
    };

    let result;
    try {
      const method = v2Routes[endpoint];
      result = await worker.call(method, v2Params, 4000);
    } catch (err) {
      if (isRead && (err?.code === -32601 || /method not found/iu.test(err?.message || ''))) {
        return readFallback();
      }
      throw err;
    }

    if (['prospective_consume', 'prospective_upsert'].includes(endpoint)) {
      if (!privateMode && !isPanelPrivateMode() && !state?.forgetFrozen) {
        await syncProspectiveCache?.();
      }
    }

    // Keep the stricter policy across the worker call and any subsequent sync.
    const current = getPanelExposure(sid);
    const frozenChanged = Boolean(state?.forgetFrozen || forgetRev !== state?.forgetRevision
      || current?.forgetFrozen || current?.policy?.forgetFrozen);
    const tightened = state?.disposed || frozenChanged || (!privateMode && current.priv)
      || (!noTrace && current.noTrace) || (!exposure.modeOff && current.modeOff)
      || (!panelShielded && (current.shielded || current.workLocked || current.bystanderFrozen));
    if (isRead) {
      if (tightened || privateMode || panelShielded) return hidden();
    } else if ((tightened || panelShielded || privateMode) && result) {
      return redactWriteResult(result);
    }
    return result;
  }

  return dispatchV2;
}
