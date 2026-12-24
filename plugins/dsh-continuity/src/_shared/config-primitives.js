import { isAbsolute, resolve } from 'node:path';

export function createStandardConfig(vendor, normalizeFn) {
  return {
    '~standard': {
      version: 1,
      vendor,
      validate(value) {
        try {
          return { value: normalizeFn(value) };
        } catch (err) {
          return { issues: [{ message: err?.message || String(err) }] };
        }
      },
    },
  };
}

export function validateEnum(val, allowed, fallback, label = 'value') {
  if (val === undefined) return fallback;
  if (allowed instanceof Set ? allowed.has(val) : allowed.includes(val)) return val;
  throw new RangeError(`Invalid ${label}: ${String(val)}`);
}

// Accept numeric settings from text fields without coercing blanks or null to zero.
function numeric(val) {
  if (typeof val === 'number') return val;
  return typeof val === 'string' && val.trim() ? Number(val) : NaN;
}

export function clampInt(val, min, max, fallback) {
  const n = numeric(val);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, Math.trunc(n))) : fallback;
}

export function positiveIntMs(val, fallback) {
  const n = numeric(val);
  return Number.isFinite(n) && n >= 1 ? Math.trunc(n) : fallback;
}

export function nonNegativeIntMs(val, fallback) {
  const n = numeric(val);
  return Number.isFinite(n) && n >= 0 ? Math.trunc(n) : fallback;
}

export function normalizeDelayRange(range, fallback, { min = 0 } = {}) {
  if (!Array.isArray(range) || range.length < 2) return [...fallback];
  const a = numeric(range[0]);
  const b = numeric(range[1]);
  if (!Number.isFinite(a) || !Number.isFinite(b) || a < min || b < min) return [...fallback];
  return [Math.trunc(Math.min(a, b)), Math.trunc(Math.max(a, b))];
}

export function normalizePositiveIntSequence(seq, fallback) {
  const cleaned = Array.isArray(seq) ? seq.map(value => positiveIntMs(value)).filter(n => n !== undefined) : [];
  return cleaned.length ? cleaned : [...fallback];
}

export function resolvePathOrMemory(rawPath, fallbackPath, { requireAbsoluteRaw = false, label = 'path' } = {}) {
  if (rawPath != null && typeof rawPath !== 'string') throw new TypeError(`Invalid ${label}`);
  const raw = rawPath?.trim();
  if (raw === ':memory:') return raw;
  if (requireAbsoluteRaw && raw !== undefined && !isAbsolute(raw)) {
    throw new Error(`${label} must be absolute`);
  }
  const path = raw || fallbackPath?.trim();
  if (!path || path.includes('\0')) throw new TypeError(`Invalid ${label}`);
  return path === ':memory:' ? path : resolve(path);
}

export function validateTimeZone(zone, fallback = 'Asia/Shanghai') {
  const timeZone = typeof zone === 'string' ? zone.trim() : '';
  if (!timeZone) return fallback;
  if (/^[+-](?:[01]\d|2[0-3]):[0-5]\d$/u.test(timeZone)) return timeZone;
  try {
    new Intl.DateTimeFormat(undefined, { timeZone });
    return timeZone;
  } catch {
    return fallback;
  }
}

export function rejectUnknownKeys(rawObj, allowedKeysSet, label = 'config') {
  if (!rawObj || typeof rawObj !== 'object' || Array.isArray(rawObj)) throw new TypeError(`Invalid ${label}`);
  for (const key of Object.keys(rawObj)) {
    if (!allowedKeysSet.has(key)) throw new TypeError(`Unknown ${label}.${key}`);
  }
}
