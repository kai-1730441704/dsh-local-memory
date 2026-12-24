import { dialogueOnly, exposureFlags, modeOffOnly, protectedExposure, workOnly, redactWriteResult } from './exposure.js';
import { hasStrictHardBlock, hasValidAuthVersion } from './_shared/proactive-policy.js';
import { MemWorkerClient } from './worker-client.js';

const noRecall = { allowPrivateRecall: false, allow_private: false };
const refreshAfterWrite = new Set(['prospective.consume', 'prospective.upsert']);
const snapshotWrites = new Set([...refreshAfterWrite, 'memory.reactivate_cold']);
const rotationMethods = new Set(['memory.flush_window', 'memory.distill_tasks_status', 'session.rollover_owner_refs']);

export function createWorkerService({
  sandbox, worker, state, isPanelPrivateMode, isPanelNoTraceMode, NO_TRACE_BLOCKED_WORKER_METHODS,
  getDshMood, getPanelExposure, syncProspectiveCache,
}) {
  const exposure = (sid) => getPanelExposure?.(sid) ?? {};
  // The bundled client passes the third argument directly to setTimeout.
  const prewarmOptions = { timeoutMs: 2500 };
  const prewarmTimeout = worker instanceof MemWorkerClient ? prewarmOptions.timeoutMs : prewarmOptions;
  let prewarmRevision = 0;

  async function clearPrewarmRecall() {
    prewarmRevision++;
    if (!sandbox) return { ok: false };
    try {
      // Purging must still work when the normal RPC gate is frozen.
      return await worker.call('recall.clear_prewarm', {}, prewarmTimeout);
    } catch {
      return { ok: false };
    }
  }

  function prewarmPolicy(sid, params) {
    try {
      const recallCfg = state.getRecallConfig?.();
      if (recallCfg?.enabled === false || recallCfg?.paused === true) return { disabled: true };
      if (state.disposed || state.forgetFrozen || state.reconnecting || isPanelPrivateMode()
          || isPanelNoTraceMode() || protectedExposure(recallCfg)) return null;
      const mood = getDshMood?.();
      const exp = mood?.getL1PrewarmExposure ? mood.getL1PrewarmExposure(sid) : exposure(sid);
      if (!exp || exp.unavailable || protectedExposure(exp)) return null;
      if (exp.hasMood && (exp.policy?.session_id !== sid
          || exp.policy.workLocked || exp.policy.restricted || exp.policy.credentialBlocked
          || exp.moodState?.redacted)) return null;
      const profile = params.retrieval_profile ?? recallCfg?.retrieval_profile ?? state.retrievalProfile;
      return { policy: exp.policy ?? { session_id: sid }, hasMood: exp.hasMood, profile };
    } catch {
      return null;
    }
  }

  async function prewarmRecall(params = {}) {
    const denied = { ok: false, warmed: false };
    try {
      const sid = params.session_id ?? params.sessionId;
      const { query } = params;
      if (!sandbox || typeof sid !== 'string' || !sid.trim()
          || typeof query !== 'string' || query.trim().length < 4 || protectedExposure(params)) return denied;
      const initial = prewarmPolicy(sid, params);
      if (initial?.disabled) return { ...denied, reason: 'disabled' };
      const { policy, hasMood, profile } = initial ?? {};
      if (!policy || getDshMood?.()?.isRestrictedTurnText?.(query)) return denied;
      const { authVersion, binding_epoch } = policy;
      const { forgetRevision } = state;
      const revision = prewarmRevision;
      const result = await worker.call('recall.prewarm', {
        session_id: sid,
        query: query.trim().slice(0, 220),
        ...(profile ? { retrieval_profile: profile } : {}),
      }, prewarmTimeout);
      if (revision !== prewarmRevision || result?.ok !== true || result.warmed !== true) return denied;
      const fresh = prewarmPolicy(sid, params);
      if (!fresh?.policy || profile !== fresh.profile || forgetRevision !== state.forgetRevision
          || (hasMood && (authVersion !== fresh.policy.authVersion || binding_epoch !== fresh.policy.binding_epoch))) {
        void clearPrewarmRecall();
        return fresh?.disabled ? { ...denied, reason: 'disabled' } : denied;
      }
      return result;
    } catch {
      return denied;
    }
  }

  function sourceScope(sid) {
    const p = exposure(sid).policy;
    return {
      session_id: sid,
      profile_id: p?.profile_id,
      identity_scope: p?.identity_scope,
      binding_epoch: p?.binding_epoch,
      authVersion: p?.authVersion,
    };
  }

  function authorized(params) {
    const sid = params.session_id;
    const exp = exposure(sid);
    const policy = exp.policy;
    const baseAllowed = Boolean(sid) && !protectedExposure(params) && !protectedExposure(exp)
      && !isPanelPrivateMode() && !isPanelNoTraceMode();
    const current = baseAllowed && (!exp.hasMood || (
      policy?.session_id === sid && policy.authVersion != null
      && (params.policyVersion ?? params.authVersion) === policy.authVersion
      && ['profile_id', 'identity_scope', 'binding_epoch'].every(k => policy[k] != null && policy[k] === params[k])
    ));
    return {
      ...params,
      ...(policy?.authVersion != null ? { authVersion: policy.authVersion } : {}),
      ...(!current && noRecall),
    };
  }

  function currentProspectiveLoops(sessionId) {
    if (state.forgetFrozen || !sandbox || !sessionId || isPanelPrivateMode() || isPanelNoTraceMode()) return [];
    const exp = exposure(sessionId);
    if (protectedExposure(exp)) return [];
    const loops = Array.isArray(state.prospectiveLoops) ? state.prospectiveLoops : [];
    const policy = exp.policy;
    if (!exp.hasMood) {
      return structuredClone(loops.filter(item => item && (!item.session_id || item.session_id === sessionId)));
    }
    if (!policy || policy.session_id !== sessionId) return [];
    const scope = ['profile_id', 'identity_scope', 'binding_epoch', 'session_id'];
    return structuredClone(loops.filter(item =>
      item && scope.every(k => item[k] != null && item[k] === policy[k])
      && (item.authVersion == null || item.authVersion === policy.authVersion),
    ));
  }

  async function rotationCall(method, params, timeoutMs) {
    const migrate = method === 'session.rollover_owner_refs';
    const sid = migrate ? params.old_session_id : params.session_id;
    const denied = { ok: false, status: 'unauthorized', skipped: 'unauthorized' };
    const blocked = id => {
      const exp = exposure(id);
      return exp.unavailable || protectedExposure(exp) || exp.policy?.restricted || exp.policy?.credentialBlocked;
    };
    const revoked = () => state.forgetFrozen || isPanelPrivateMode() || isPanelNoTraceMode()
      || protectedExposure(params) || params.forgetFrozen || (sid && blocked(sid))
      || (migrate && (!params.new_session_id || blocked(params.new_session_id)));
    if (!sandbox || revoked()) return denied;
    if (method === 'memory.distill_tasks_status') return worker.call(method, params, timeoutMs);
    if (!sid) return denied;
    if (migrate) {
      const result = await worker.call(method, params, timeoutMs);
      if (result?.ok) {
        workerService.invalidateLoopClaims(sid);
        void Promise.resolve().then(() => syncProspectiveCache?.()).catch(() => {});
      }
      return result;
    }
    const before = sourceScope(sid);
    const exp = exposure(sid);
    if (exp.hasMood && (!before.authVersion || Object.keys(before).some(k => params[k] != null && params[k] !== before[k]))) {
      return denied;
    }
    const revision = state.forgetRevision;
    const synced = !state.syncPrivacy || await state.syncPrivacy(sid);
    if (state.reconnecting) await state.reconnecting;
    if (!synced || revoked() || revision !== state.forgetRevision
        || (exp.hasMood && sourceScope(sid).authVersion !== before.authVersion)) {
      return denied;
    }
    return worker.call(method, {
      ...params,
      ...before,
      cloud_enabled: state.routeStatus?.().enabled !== false,
    }, timeoutMs);
  }

  async function callWorker(method, params, timeoutMs) {
    const { forgetRevision: revision, forgetFrozen: frozen } = state;
    if (state.reconnecting) await state.reconnecting;
    const forgetPending = () => ({ ok: false, skipped: 'forget_pending' });
    if (frozen || state.forgetFrozen || revision !== state.forgetRevision) {
      if (rotationMethods.has(method)) return { ok: false, skipped: 'unauthorized' };
      return forgetPending();
    }
    if (rotationMethods.has(method)) return rotationCall(method, params, timeoutMs);
    if (method === 'runtime.configure') throw new Error('host_control_only');
    if (['memory.window_distill', 'llm.queue_drain'].includes(method)
        && state.routeStatus?.().enabled === false) {
      return { ok: true, skipped: 'cloud_disabled' };
    }
    if (['memory.turn', 'memory.window_distill'].includes(method)) {
      const exp = exposure(params.session_id ?? params.sessionId ?? 'desktop');
      if (isPanelNoTraceMode() || exposureFlags(exp, params).noTrace) {
        return { ok: false, skipped: 'no_trace_mode' };
      }
      if (isPanelPrivateMode() || protectedExposure(exp) || protectedExposure(params)) {
        return { ok: false, skipped: 'protected_view' };
      }
    }
    if (['recall.query', 'recall.confirm', 'memory.reactivate_cold', 'memory.search'].includes(method)) {
      params = authorized(params);
      if (method === 'recall.confirm') {
        const exp = exposure(params.session_id);
        if (!params.session_id || protectedExposure(exp)
            || (exp.hasMood && (params.policyVersion == null || params.policyVersion !== exp.policy?.authVersion))) {
          return { confirmed: false };
        }
      }
    }
    if (method === 'prospective.upsert') {
      params = { ...params, ...sourceScope(params.session_id ?? params.sessionId ?? 'desktop') };
    }
    if (state.syncPrivacy && ['memory.turn', 'memory.window_distill', 'continuity.pre_compact_flush'].includes(method)) {
      const sid = params.session_id ?? params.sessionId ?? 'desktop';
      const synced = await state.syncPrivacy(sid);
      const frozenAfterSync = state.forgetFrozen;
      if (state.reconnecting) await state.reconnecting;
      if (frozenAfterSync || state.forgetFrozen || revision !== state.forgetRevision) return forgetPending();
      if (!synced) return { ok: false, skipped: 'privacy_sync' };
      const exp = exposure(sid);
      const origin = sourceScope(sid);
      if (protectedExposure(exp) || (exp.hasMood && (!origin.authVersion
          || (params.binding_epoch != null && params.binding_epoch !== origin.binding_epoch)))) {
        return { ok: false, skipped: 'protected_view' };
      }
      if (exp.hasMood) {
        const scoped = Object.fromEntries(Object.entries(origin).filter(([, value]) => value !== undefined));
        params = { ...params, ...scoped };
      } else {
        params = { ...params, session_id: sid };
      }
    }
    if (!snapshotWrites.has(method) && !NO_TRACE_BLOCKED_WORKER_METHODS.has(method)) {
      return worker.call(method, params, timeoutMs);
    }
    const sid = params.session_id ?? params.sessionId ?? 'desktop';
    const exp = exposure(sid);
    if ((exposureFlags(exp, params).noTrace || isPanelNoTraceMode())
        && NO_TRACE_BLOCKED_WORKER_METHODS.has(method)) {
      return { ok: false, skipped: 'no_trace_mode' };
    }
    if (!snapshotWrites.has(method)) return worker.call(method, params, timeoutMs);
    const guarded = protectedExposure(exp) || protectedExposure(params);
    const result = await worker.call(method, {
      ...params,
      ...(guarded && { shielded: true }),
      ...(exp.priv && { privateMode: true }),
    }, timeoutMs);
    if (guarded || protectedExposure(exposure(sid))) return redactWriteResult(result);
    return result;
  }

  const claims = new Map();
  const workerService = {
    refreshRuntime: () => state.refreshRuntime?.(),
    observeTurn: () => state.effective?.observeTurn(),
    getEffectiveConfig: () => state.effective.read(),
    prewarmRecall,
    clearPrewarmRecall,
    clearClaims() {
      // Governance calls this synchronously on forget freeze and reconciliation.
      claims.clear();
      void clearPrewarmRecall();
    },
    syncPrivacy: sid => state.syncPrivacy?.(sid),
    getForgetEpoch: () => state.forgetEpoch ?? 0,
    isForgetFrozen: () => Boolean(state.forgetFrozen),
    async verifyOutbound(session_id, refs, epoch, origin) {
      if (!session_id || !refs || typeof refs !== 'object' || Array.isArray(refs)) return false;
      const validRefKeys = new Set(['memory_ids', 'loop_keys']);
      if (!Object.entries(refs).every(([k, v]) => validRefKeys.has(k) && Array.isArray(v))) return false;
      const emptyRefs = Object.values(refs).every(v => !v.length);
      const answer = origin === 'reply' && emptyRefs;
      const allowed = exp => {
        if (exp.unavailable || exp.configShielded || isPanelPrivateMode?.() || isPanelNoTraceMode?.()) return false;
        const inputs = [exp, exp.policy, exp.moodState];
        if (hasStrictHardBlock(...inputs)) return false;
        if (!exp.hasMood) return !protectedExposure(exp);
        if (!exp.policy) return false;
        if (!protectedExposure(exp)) return true;
        const isWork = workOnly(exp), isModeOff = modeOffOnly(exp), isDlg = dialogueOnly(exp);
        if ((isWork || isModeOff || isDlg) && !hasValidAuthVersion(exp.policy.authVersion)) return false;
        return Boolean(answer && (isWork || isModeOff || isDlg));
      };
      if (state.reconnecting) await state.reconnecting;
      const revision = state.forgetRevision;
      const exp = exposure(session_id);
      if (state.forgetFrozen || !allowed(exp)) return false;
      const authVersion = exp.policy?.authVersion;
      const unchanged = () => {
        const fresh = exposure(session_id);
        return !state.forgetFrozen && revision === state.forgetRevision && allowed(fresh)
          && (!exp.hasMood || authVersion === fresh.policy?.authVersion);
      };
      let status;
      try {
        if (state.syncPrivacy && !await state.syncPrivacy(session_id, undefined, true)) return false;
        if (!unchanged()) return false;
        status = await worker.call('privacy.status', { session_id, refs, origin, ...(authVersion != null ? { authVersion } : {}) });
      } catch (error) {
        if (!unchanged()) return false;
        throw error;
      }
      return status?.valid === true && unchanged() && Number.isSafeInteger(status.forgetEpoch)
        && status.forgetEpoch === state.forgetEpoch && epoch === status.forgetEpoch;
    },
    claimLoop(sid, id, ordinal, owner, instance) {
      const loop = currentProspectiveLoops(sid).find(x => x.id === id);
      const now = Date.now() / 1000;
      const intent = loop?.intent_type ?? 'legacy_unknown';
      if (!loop || loop.loop_instance_id !== instance || loop.cooldown_until > now
          || !['care', 'event', 'promise', 'legacy_unknown'].includes(intent)
          || (!loop.event_at && (intent === 'legacy_unknown' || !loop.due_at))
          || loop.event_at > now || loop.due_at > now || loop.expires_at <= now
          || loop.followup_count !== ordinal || ordinal >= Math.min(2, loop.followup_cap)) return false;
      id = instance ?? id;
      const previous = claims.get(id);
      if (previous && previous.ordinal === ordinal && previous.until > now) return previous.owner === owner;
      claims.set(id, { sid, owner, ordinal, until: now + 180 });
      return true;
    },
    releaseLoop(id, owner) { if (claims.get(id)?.owner === owner) claims.delete(id); },
    invalidateLoopClaims(sid) { for (const [id, c] of claims) if (c.sid === sid) claims.delete(id); },
    supportsV2: sandbox,
    call: async (method, params = {}, timeoutMs) => {
      if (method === 'recall.prewarm') return prewarmRecall(params);
      if (method === 'recall.clear_prewarm') return clearPrewarmRecall();
      const { forgetRevision: revision, forgetFrozen: frozen } = state;
      if (state.reconnecting) await state.reconnecting;
      if (frozen || state.forgetFrozen || revision !== state.forgetRevision) {
        if (rotationMethods.has(method)) return { ok: false, skipped: 'unauthorized' };
        throw new Error('forget_pending');
      }
      const result = await callWorker(method, params, timeoutMs);
      if (revision !== state.forgetRevision && ['recall.query', 'memory.search', 'continuity.fetch_enrichment'].includes(method)) {
        throw new Error('forget_changed');
      }
      if (refreshAfterWrite.has(method) && !result?.skipped && !isPanelPrivateMode()) {
        await syncProspectiveCache?.();
      }
      return result;
    },
    recall: async (params, timeoutMs) => {
      if (state.reconnecting) await state.reconnecting;
      const revision = state.forgetRevision;
      if (state.forgetFrozen) throw new Error('forget_pending');
      const res = await worker.recall(authorized(params), timeoutMs);
      if (revision !== state.forgetRevision) throw new Error('forget_changed');
      return res;
    },
    getState: () => worker.getState(),
    getDegradedReason: () => worker.getDegradedReason(),
    getNextRetryAt: () => worker.getNextRetryAt(),
    retryNow: () => worker.retryNow(),
    getProspectiveLoops: currentProspectiveLoops,
    syncProspectiveCache,
  };

  return workerService;
}
