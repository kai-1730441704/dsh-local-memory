// Layer 1. Decide from the supplied turn, policy and candidate only. Host
// lookups, tracing, query construction and candidate ordering stay upstream.
import { containsCredential as hasCredential, matchesPrivateKeyword as isPrivate } from './_shared/credentials.js';
import privacyFields from './_contracts/privacy-fields.json' with { type: 'json' };
import { exposureFlags } from './privacy-fields.js';
import { RECALL_POLICY } from './policy-tuning.js';

const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const nonempty = value => typeof value === 'string' && value.trim().length > 0;
const grants = ['allowPrivateRecall'];
const policyKeys = new Set([
  ...grants,
  ...Object.values(privacyFields).flat(),
  'authVersion', 'binding_epoch', 'session_id', 'profile_id', 'identity_scope', 'forgetEpoch', 'mode', 'w_work',
]);

// Optional fields may be absent. A malformed grant can never stand in for a boolean.
function validFlags(source) {
  return record(source) && !source.unavailable
    && (source.mode === undefined || nonempty(source.mode))
    && grants.every(key => source[key] === undefined || typeof source[key] === 'boolean')
    && [source.w_work, source.wWork, source.tracks?.w_work].every(n => n == null || Number.isFinite(n));
}

export function validExposurePolicy(policy) {
  try {
    return validFlags(policy) && Object.keys(policy).some(key => policyKeys.has(key) && policy[key] != null);
  } catch { return false; }
}

// Called only for a restricted turn. Failed protection lookups and QQ groups
// must stay silent, even when the runtime would normally emit a private gate.
export function protectedTurnPreflight(isQqGroupTurn, ids, runtimeConfig) {
  try {
    if (isQqGroupTurn !== false || (ids !== undefined && !(ids instanceof Set)) || !record(runtimeConfig)) return 'silent';
    if (runtimeConfig.privateMode) return 'private_mode';
    return runtimeConfig.enabled === true && !runtimeConfig.paused && !runtimeConfig.noTraceMode
      ? 'check_keyword' : 'silent';
  } catch { return 'silent'; }
}

// A host without a policy service has no exposure provider. A failed provider cannot
// downgrade to that path. Shielded turns can still use public evidence.
export function preflightGate(exposure, runtimeConfig = {}) {
  try {
    if (!record(runtimeConfig) || !validFlags(exposure)) return 'unavailable';
    const flags = exposureFlags(runtimeConfig, exposure);
    if (flags.priv) return 'private_mode';
    if (flags.noTrace) return 'no_trace_mode';
    if (flags.workLocked || [exposure, exposure.policy].some(workLocked)) return 'work_locked';
    // Older snapshots carry projected state without a policy property.
    if (exposure.hasMoodPlugin !== false && !validExposurePolicy(exposure.policy)
        && ('policy' in exposure || !record(exposure.moodState))) return 'unavailable';
    return null;
  } catch { return 'unavailable'; }
}

// Revalidate the grant snapshot across awaits. An unchanged cache key cannot
// override a new veto or an epoch change.
export function sameExposureGrant(before, after, runtimeConfig) {
  try {
    return !preflightGate(before, runtimeConfig) && !preflightGate(after, runtimeConfig)
      && after.authVersion === before.authVersion
      && after.recallCacheKey === before.recallCacheKey
      && after.policy?.forgetEpoch === before.policy?.forgetEpoch
      && Boolean(after.shielded) === Boolean(before.shielded)
      && grants.every(key => after.policy?.[key] === before.policy?.[key]);
  } catch { return false; }
}

export function containsCredential(...values) {
  try {
    // Metadata fields may be absent, but an entirely missing input is unsafe.
    return !values.some(value => value != null) || hasCredential(...values);
  } catch { return true; }
}

export function matchesPrivateKeyword(value, keywords = []) {
  try {
    return value == null || !Array.isArray(keywords) || isPrivate(value, keywords);
  } catch { return true; }
}

// Retrieved prose can mention a private topic. Credentials and explicit owner
// keywords always veto it, including when they appear only in metadata.
export function blocksRetrievedContent(values, keywords = []) {
  try {
    if (!Array.isArray(values) || !Array.isArray(keywords) || containsCredential(...values)) return true;
    return keywords.length > 0 && values.some(value => {
      const text = String(value ?? '').normalize('NFKC').toLowerCase();
      return keywords.some(term => term && text.includes(term.toLowerCase()));
    });
  } catch { return true; }
}

export function deniesMemoryWrite(text) {
  return !nonempty(text) || containsCredential(text)
    || /(?:别|勿|莫|禁止|拒绝|无需|避免|不(?:要|许|准|用|必|能|想|希望|需要)|用不着)(?:你|再|给我|帮我|把这件事)*(?:记(?!得)|写下|存储|保存|存入|留档)/u.test(text);
}

export function continuationPlan(text) {
  try {
    if (!nonempty(text) || /^嗯+[吧呀嘛啊呢？?！!。 ]*$/u.test(text.trim())) return { gate: 'session_only_skip' };
    if (!/^(?:嗯[，, ]*)?再?继续[吧呀嘛啊呢？?！!。 ]*$/u.test(text.trim())) return null;
    return { gate: 'session_only_skip' };
  } catch { return { gate: 'session_only_skip' }; }
}

export function suppressWorkRecall(state) {
  try {
    if (!record(state)) return true;
    return state.suppressWork === true;
  } catch { return true; }
}

function workLocked(source) {
  return source?.w_work >= RECALL_POLICY.workLockThreshold || source?.wWork >= RECALL_POLICY.workLockThreshold;
}

function blocksPrivate(state) {
  const flags = exposureFlags(state);
  return flags.priv || flags.noTrace || flags.shielded
    || [state, state.policy, state.moodState, state.moodRuntime, state.mood_runtime]
      .some(s => s != null && (!validFlags(s) || s.allowPrivateRecall === false || workLocked(s)));
}

export function policyBlocksZone(item, state) {
  try {
    if (!record(item) || !validFlags(state) || ('policy' in state && !validExposurePolicy(state.policy))) return true;
    if (!Object.keys(item).length || !Object.keys(state).length) return true;
    if ((item.zone != null && !nonempty(item.zone)) || (item.privacy != null && !nonempty(item.privacy))) return true;
    if (item.zone === 'work' && (state.suppressWork || suppressWorkRecall(state))) return true;
    if (item.privacy !== 'private') return false;
    if (blocksPrivate(state)) return true;
    // Flat legacy snapshots carry mode instead of a nested grant.
    return !nonempty(state.mode) && state.allowPrivateRecall !== true && state.policy?.allowPrivateRecall !== true;
  } catch { return true; }
}

// One decision preserves veto priority for both grading paths, even on errors.
export function zoneRejectionReason(item, state) {
  try {
    if (policyBlocksZone(item, state) || (item.evidence_zone_allowed !== undefined && item.evidence_zone_allowed !== true)) {
      return 'zone_blocked';
    }
    return null;
  } catch { return 'zone_blocked'; }
}

export const allowsZoneEvidence = (item, state) => zoneRejectionReason(item, state) === null;
