import calendar from '../_contracts/owner-date.json' with { type: 'json' };

const iso = new RegExp(calendar.iso, 'iu');
const dateInText = new RegExp(calendar.calendarDate, 'u');
const numeric = new RegExp(calendar.numeric, 'u');
const offset = new RegExp(calendar.offset, 'iu');
const anchored = new RegExp(calendar.existingAnchor, 'u');
const days = calendar.relativeDays;
const words = Object.keys(days).sort((a, b) => b.length - a.length).join('|');
const relative = new RegExp(words, 'u');
const pad = n => String(n).padStart(2, '0');

export function ownerZone(zone) {
  for (const value of [zone, process.env[calendar.zoneEnv], calendar.ownerTimeZone]) {
    if (typeof value !== 'string' || !value.trim()) continue;
    const name = value.trim();
    const parts = offset.exec(name);
    if (parts) {
      if (+parts[2] < 24 && +(parts[3] ?? 0) < 60) {
        return parts[1] + pad(parts[2]) + ':' + pad(parts[3] ?? 0);
      }
      continue;
    }
    try {
      new Intl.DateTimeFormat('en', { timeZone: name });
      return name;
    } catch { /* Try the configured or default zone. */ }
  }
  return calendar.ownerTimeZone;
}

function validDate(day) {
  const ms = Date.parse(day + 'T00:00:00Z');
  return !day.startsWith('0000') && Number.isFinite(ms)
    && new Date(ms).toISOString().slice(0, 10) === day ? day : null;
}

function localDay(ms, zone) {
  if (!Number.isFinite(ms) || Math.abs(ms) > 8.64e15) return null;
  const resolved = ownerZone(zone);
  try {
    const parts = new Intl.DateTimeFormat('en-GB', {
      timeZone: resolved, year: 'numeric', month: '2-digit', day: '2-digit', era: 'short',
    }).formatToParts(ms);
    const fields = Object.fromEntries(parts.map(p => [p.type, p.value]));
    if (fields.year.length > 4 || fields.era === 'BC') return null;
    return fields.year.padStart(4, '0') + '-' + fields.month + '-' + fields.day;
  } catch {
    const minutes = calendar.fallbackOffsetMinutes[resolved] ?? calendar.fallbackOffsetMinutes[calendar.ownerTimeZone];
    return new Date(ms + minutes * 60_000).toISOString().slice(0, 10);
  }
}

// Naive ISO wall clocks already describe a local calendar day.
export function ownerDate(value, zone) {
  if (value instanceof Date) return localDay(value.getTime(), zone);
  if (typeof value === 'number' || (typeof value === 'string' && numeric.test(value.trim()))) {
    const stamp = Number(value);
    return localDay(stamp > calendar.msThreshold ? stamp : stamp * 1000, zone);
  }
  if (typeof value !== 'string') return null;
  const text = value.trim();
  const parts = iso.exec(text);
  if (!parts) {
    const match = dateInText.exec(text);
    return match && match[0] === text && match[1]
      ? validDate([match[1], pad(match[2]), pad(match[3])].join('-')) : null;
  }
  const [, day, hour, minute, second, suffix] = parts;
  if (!validDate(day) || +hour > 23 || +minute > 59 || +second > 59) return null;
  return suffix ? localDay(Date.parse(text), zone) : day;
}

function shift(day, count) {
  const date = new Date(Date.parse(day) + count * calendar.dayMs);
  return date.getUTCFullYear() > 0 && date.getUTCFullYear() <= 9999 ? date.toISOString().slice(0, 10) : null;
}

export function relativeDayOffset(text) {
  const word = relative.exec(String(text ?? ''))?.[0];
  return days[word] ?? null;
}

export function parseOwnerDate(raw, now = Date.now(), zone) {
  const text = String(raw ?? '').trim();
  if (iso.test(text) || numeric.test(text)) return ownerDate(text, zone);
  const match = dateInText.exec(text);
  const today = ownerDate(now, zone);
  if (match) {
    const year = match[1] ?? today?.slice(0, 4);
    return year ? validDate([year, pad(match[2]), pad(match[3])].join('-')) : null;
  }
  const delta = relativeDayOffset(text);
  return today && delta != null ? shift(today, delta) : null;
}

export function anchorRelativeDays(raw, reference, zone) {
  const day = ownerDate(reference, zone);
  let targetDate = null;
  const text = String(raw ?? '').replace(new RegExp(words, 'gu'), (word, index, original) => {
    const target = day && shift(day, days[word]);
    if (!target) return word;
    targetDate ??= target;
    return anchored.test(original.slice(index + word.length)) ? word : word + '(' + target.slice(5) + ')';
  });
  return { text, targetDate };
}
