import { service, sessionSubagent } from '../runtime.js';
import { validSessionId } from './rules.js';

export function canDisclose(policy, record) {
  return !policy.hidden && !policy.restricted && !policy.recallDenied
    && !record?.protectedTurn && !record?.restrictedTurn && !record?.queuedRestriction;
}

export function matchesScope(saved, current = {}) {
  if (!saved) return current.bindingInstanceId == null && current.authVersion == null && !current.forgetEpoch;
  return ['bindingInstanceId', 'bindingEpoch', 'authVersion', 'forgetEpoch', 'profileId', 'identityScope']
    .every(key => saved[key] === current[key]);
}

// Standalone workers return public summaries for the requested session
// without provenance fields. Never infer ownership in a bound or versioned host.
export function legacyDesktopScope(plugin, scope) {
  const provider = plugin.dependencies?.exposureProvider ?? plugin.config?.exposureProvider;
  return scope.profileId === 'default' && scope.identityScope === 'default'
    && scope.bindingInstanceId == null && scope.bindingEpoch == null && scope.authVersion == null
    && !scope.forgetEpoch && !plugin.forgetRevision && typeof provider !== 'function';
}

export const exposureMethods = {
  agent(id) {
    return service(this.ctx, 'agents')?.get?.(id);
  },

  canTrack(session, agent = this.agent(session?.id)) {
    return !this.closed && validSessionId(session?.id) && !sessionSubagent(session, agent);
  },

  exposure(sessionId, checkingForget = false) {
    try {
      const recall = service(this.ctx, 'dshAutoRecall')?.getRuntimeConfig?.();
      const provider = this.dependencies?.exposureProvider ?? this.config?.exposureProvider;
      const provided = typeof provider === 'function' ? provider(sessionId, { readOnly: true }) : null;
      const sessionInputs = [this.config, provided];
      const inputs = [this.config, recall, provided];
      const privateMode = inputs.some((p) => p?.privateMode || p?.private_mode);
      const noTrace = inputs.some((p) => p?.noTraceMode || p?.noTrace || p?.no_trace_mode || p?.no_trace);
      const worker = service(this.ctx, this.config.workerService ?? 'dshMemoryWorker');
      const forgetFrozen = worker?.isForgetFrozen?.() === true || inputs.some((p) => p?.forgetFrozen);
      const privacyShield = this.pendingPrivacy?.get(sessionId)?.invalidateFrom != null
        || forgetFrozen || inputs.some((p) => p?.veiled || p?.isVeiled || p?.redacted || p?.hidden);
      const workLocked = inputs.some((p) => p?.workLockManual || p?.workLocked || p?.workLock || p?.isWork);
      const modeOff = inputs.some((p) => p?.modeOff || p?.mode === 'off');
      const bystanderFrozen = inputs.some((p) => p?.bystanderFrozen);
      const restricted = inputs.some((p) => p?.restricted || p?.credentialBlocked);
      const shielded = privacyShield || workLocked || modeOff || bystanderFrozen
        || inputs.some((p) => p?.shielded);
      const excluded = privateMode || noTrace || inputs.some((p) => p?.excluded)
        || Boolean(!checkingForget && (forgetFrozen || this.pendingForgets?.has(sessionId)));
      const recallDenied = forgetFrozen
        || inputs.some((p) => p?.recallDenied || p?.hidden)
        || sessionInputs.some((p) => p?.allowPrivateRecall === false)
        || (provided?.session_id != null && provided.session_id !== sessionId);
      const customScope = provided?.scope;
      const scope = {
        bindingInstanceId: customScope?.bindingInstanceId ?? provided?.bindingInstanceId ?? provided?.binding_epoch,
        bindingEpoch: customScope?.bindingEpoch ?? provided?.binding_epoch,
        authVersion: customScope?.authVersion ?? provided?.authVersion,
        forgetEpoch: customScope?.forgetEpoch ?? provided?.forgetEpoch ?? 0,
        profileId: customScope?.profileId ?? provided?.profile_id ?? this.config.profileId,
        identityScope: customScope?.identityScope ?? provided?.identity_scope ?? this.config.identityScope,
      };
      // Only a local work-fold projection may cross an explicit work-only boundary.
      const workOnly = workLocked && !privacyShield && !excluded && !modeOff && !bystanderFrozen && !restricted
        && (provided?.session_id == null || provided.session_id === sessionId)
        && inputs.every((p) => !(p?.shielded || (p !== recall && p?.allowPrivateRecall === false))
          || (p?.level === 'work' && p.workLocked));
      return {
        scope, authVersion: scope.authVersion, binding_epoch: scope.bindingEpoch,
        privateMode, noTrace, workOnly, workLocked, modeOff, bystanderFrozen,
        restricted, recallDenied, forgetFrozen, shielded, excluded, hidden: excluded || shielded,
      };
    } catch {
      return { scope: {}, privateMode: true, noTrace: true, recallDenied: true, shielded: true, excluded: true, hidden: true };
    }
  },
};
