import fields from '../_contracts/privacy-fields.json' with { type: 'json' };

const WORK_THRESHOLD = 0.70;
const EXTRA_VEIL_KEYS = ['veil'];
const EXTRA_BLOCK_KEYS = [
  'excluded', 'restricted', 'credentialBlocked', 'forgetFrozen', 'unavailable', 'configShielded',
  'privacyBlocked', 'workCommand', 'isolatedProjection',
];
const NESTED_KEYS = ['policy', 'moodState', 'moodRuntime', 'mood_runtime', 'restrictionReasons'];
const DIALOGUE_BASES = new Set(['open', 'work', 'modeOff']);
const VEIL_KEYS = [...fields.shielded.filter(k => k !== 'shielded'), ...EXTRA_VEIL_KEYS];
const STRICT_KEYS = [...fields.priv, ...fields.noTrace, ...fields.bystanderFrozen, ...VEIL_KEYS, ...EXTRA_BLOCK_KEYS];

function expandExposureObjects(sources) {
  const out = [];
  const seen = new Set();
  const queue = [...sources];
  while (queue.length) {
    const item = queue.shift();
    if (!item || typeof item !== 'object' || seen.has(item)) continue;
    seen.add(item);
    out.push(item);
    for (const key of NESTED_KEYS) {
      const sub = item[key];
      if (sub && typeof sub === 'object' && !seen.has(sub)) queue.push(sub);
    }
  }
  return out;
}

function hasAnyKey(obj, keys) {
  return keys.some(k => Boolean(obj[k]));
}

function objectHasWork(obj) {
  return hasAnyKey(obj, fields.workLocked)
    || obj.activeState === 2
    || Number(obj.tracks?.w_work ?? 0) >= WORK_THRESHOLD;
}

function objectHasModeOff(obj) {
  const rawMode = obj.mode;
  return hasAnyKey(obj, fields.modeOff)
    || obj.modeOffOnly === true
    || (typeof rawMode === 'string' && rawMode.toLowerCase() === 'off');
}

function objectHasDialogue(obj) {
  return obj.dialogueOnly === true;
}

export function hasWorkSignal(...sources) {
  return expandExposureObjects(sources).some(objectHasWork);
}

export function hasModeOffSignal(...sources) {
  return expandExposureObjects(sources).some(objectHasModeOff);
}

export function hasDialogueSignal(...sources) {
  return expandExposureObjects(sources).some(objectHasDialogue);
}

export function hasVeilSignal(...sources) {
  return expandExposureObjects(sources).some(obj => hasAnyKey(obj, VEIL_KEYS));
}

export function hasNoTraceSignal(...sources) {
  return expandExposureObjects(sources).some(obj => hasAnyKey(obj, fields.noTrace));
}

export function hasValidAuthVersion(value) {
  return (typeof value === 'string' && value.trim().length > 0)
    || (typeof value === 'number' && Number.isSafeInteger(value));
}

export function hasStrictHardBlock(...sources) {
  return expandExposureObjects(sources).some(obj => hasAnyKey(obj, STRICT_KEYS));
}

export function hasHardBlock(...sources) {
  return hasStrictHardBlock(...sources) || hasModeOffSignal(...sources);
}

export function isModeOffOnly(...sources) {
  const objs = expandExposureObjects(sources);
  if (!objs.length) return false;
  if (objs.some(obj => obj.modeOffOnly === false || objectHasDialogue(obj))) return false;
  if (!objs.some(objectHasModeOff)) return false;
  if (objs.some(obj => hasAnyKey(obj, STRICT_KEYS) || objectHasWork(obj))) return false;
  if (objs.some(obj => Boolean(obj.restrictionReasons?.shielded) || (Boolean(obj.shielded) && !hasModeOffSignal(obj)))) return false;
  return true;
}

export function isWorkOnly(...sources) {
  const objs = expandExposureObjects(sources);
  if (!objs.length) return false;
  if (objs.some(objectHasDialogue)) return false;
  if (!objs.some(objectHasWork)) return false;
  if (objs.some(obj => hasAnyKey(obj, STRICT_KEYS) || objectHasModeOff(obj))) return false;
  if (objs.some(obj => Boolean(obj.restrictionReasons?.shielded) || (Boolean(obj.shielded) && !hasWorkSignal(obj)))) return false;
  return true;
}

export function isDialogueOnly(...sources) {
  const objs = expandExposureObjects(sources);
  if (!objs.length) return false;
  if (objs.some(obj => obj.dialogueOnly === false || obj.workOnly === true || obj.modeOffOnly === true)) return false;
  if (!objs.some(objectHasDialogue)) return false;
  if (objs.some(obj => hasAnyKey(obj, STRICT_KEYS))) return false;
  const hasWork = objs.some(objectHasWork);
  const hasModeOff = objs.some(objectHasModeOff);
  if (hasWork && hasModeOff) return false;
  if (objs.some(obj => obj.modeOffOnly === false && !hasDialogueSignal(obj))) return false;
  const bases = new Set();
  for (const obj of objs) {
    if (obj.dialogueBase === undefined) continue;
    if (!DIALOGUE_BASES.has(obj.dialogueBase)) return false;
    bases.add(obj.dialogueBase);
  }
  if (bases.size !== 1) return false;
  const [base] = bases;
  if (base === 'open' && (hasWork || hasModeOff)) return false;
  if (base === 'work' && (!hasWork || hasModeOff)) return false;
  if (base === 'modeOff' && (!hasModeOff || hasWork)) return false;
  if (objs.some(obj => Boolean(obj.restrictionReasons?.shielded)
      || (Boolean(obj.shielded) && !hasDialogueSignal(obj) && !hasWorkSignal(obj) && !hasModeOffSignal(obj)))) {
    return false;
  }
  return true;
}
