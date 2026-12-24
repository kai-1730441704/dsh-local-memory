import { v2Routes } from './routes.js';
import { isDialogueOnly, isModeOffOnly, isWorkOnly } from './_shared/proactive-policy.js';
import { exposureFlags } from './privacy-fields.js';

export { exposureFlags };

export function protectedExposure(exp) {
  const { priv, noTrace, shielded } = exposureFlags(exp);
  return priv || noTrace || shielded;
}

function policyInput(exp) {
  if (!exp || typeof exp !== 'object') return null;
  const { moodRuntime: _mr, mood_runtime: _mr2, ...rest } = exp;
  return rest;
}

// A generic shield or a second privacy reason must never inherit the work exception.
export function workOnly(exp) {
  return Boolean(exp?.policy) && isWorkOnly(policyInput(exp));
}

// Only an explicit mode-off shield without workLock or other privacy blocks may relax plain delivery.
export function modeOffOnly(exp) {
  return Boolean(exp?.policy) && isModeOffOnly(policyInput(exp));
}

// Only a positively attributed dialogueOnly shield with an open/work/modeOff base may relax source-free plain replies.
export function dialogueOnly(exp) {
  return Boolean(exp?.policy) && isDialogueOnly(policyInput(exp));
}

export function redactWriteResult(result) {
  const safe = { redacted: true, shielded: true };
  if (['committed', 'duplicate_same_payload', 'duplicate_legacy_no_digest', 'no_qualified_parts',
    'privacy_blocked', 'debug_discarded', 'payload_conflict'].includes(result?.receipt_status)) {
    safe.receipt_status = result.receipt_status;
  }
  if (typeof result?.duplicate === 'boolean') safe.duplicate = result.duplicate;
  if (typeof result?.payload_digest === 'string' && /^(?:[a-f0-9]{64})?$/.test(result.payload_digest)) {
    safe.payload_digest = result.payload_digest;
  }
  for (const key of ['ok', 'skipped', 'id', 'added', 'updated', 'inserted', 'settled', 'mode',
    'task_id', 'revision', 'index_generation']) {
    if (result && Object.hasOwn(result, key) && typeof result[key] !== 'object') safe[key] = result[key];
  }
  return safe;
}

export function createExposure({ getAutoRecall, getDshMood, getLocalRecallConfig }) {
  function readRecallConfig() {
    const ar = getAutoRecall?.();
    if (ar) return ar.getRuntimeConfig?.();
    return getLocalRecallConfig?.() ?? null;
  }

  function isPanelPrivateMode() {
    try {
      return exposureFlags(readRecallConfig()).priv;
    } catch {
      return false;
    }
  }

  function isPanelNoTraceMode() {
    try {
      if (exposureFlags(readRecallConfig()).noTrace) return true;
    } catch {}
    try {
      if (getDshMood?.()?.isNoTraceMode?.() === true) return true;
    } catch {}
    return false;
  }

  function getPanelExposure(sid = 'desktop') {
    const dshMood = getDshMood?.() ?? null;
    let moodState = null;
    let policy = null;
    let unavailable = false;
    if (dshMood) {
      try { moodState = dshMood.getState?.(sid) ?? null; } catch { unavailable = true; }
      try {
        policy = typeof dshMood.getExposurePolicy === 'function'
          ? dshMood.getExposurePolicy(sid, { readOnly: true })
          : null;
      } catch {
        unavailable = true;
      }
    }
    let config;
    try { config = readRecallConfig(); } catch { unavailable = true; }
    const { priv, noTrace, workLocked, bystanderFrozen, modeOff, shielded } = exposureFlags(
      config,
      policy,
      moodState,
      { priv: isPanelPrivateMode(), noTrace: isPanelNoTraceMode(), shielded: unavailable },
    );
    return {
      dshMood,
      unavailable,
      configShielded: exposureFlags(config).shielded,
      hasMood: Boolean(dshMood),
      moodState,
      policy,
      noTrace,
      priv,
      workLocked,
      bystanderFrozen,
      modeOff,
      shielded,
    };
  }

  const NO_TRACE_BLOCKED_WORKER_METHODS = new Set([
    'memory.turn',
    'memory.flush_window',
    'memory.distill_tasks_status',
    'session.rollover_owner_refs',
    'continuity.pre_compact_flush',
    'continuity.sync_snapshot',
    'memory.window_distill',
    'memory.reinforce',
    'recall.confirm',
    'memory.reactivate_cold',
    'prospective.consume',
    'prospective.upsert',
  ]);
  const NO_TRACE_BLOCKED_ENDPOINTS = new Set(
    Object.keys(v2Routes).filter((endpoint) => NO_TRACE_BLOCKED_WORKER_METHODS.has(v2Routes[endpoint])),
  );

  return {
    isPanelPrivateMode,
    isPanelNoTraceMode,
    getPanelExposure,
    NO_TRACE_BLOCKED_WORKER_METHODS,
    NO_TRACE_BLOCKED_ENDPOINTS,
  };
}
