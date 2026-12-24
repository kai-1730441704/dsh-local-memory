import rules from '../_contracts/markers.json' with { type: 'json' };
import { bodyOf } from './human-turn.js';

const label = '\\[(?:' + [...rules.lineLabels, rules.lineFamily].join('|') + ')\\]';
const line = '(?:' + label + '|' + rules.proactive + '|<proactive(?=[\\s/>]))[^\\r\\n]*';
const source = [rules.memory, rules.think, line, rules.noOp].join('|');
const marker = new RegExp(source, 'iu');
const remove = new RegExp(source, 'giu');
const noOp = new RegExp('^' + rules.noOp, 'iu');
const qqPlaceholder = new RegExp(rules.qqPlaceholder, 'giu');

export function hasInternalMarker(value) {
  const text = String(value ?? '');
  return marker.test(text) || text.toLowerCase().includes(rules.asset);
}

export function stripInternalMarkers(value) {
  const text = String(value ?? '').trim();
  if (!hasInternalMarker(text)) return text;
  if (noOp.test(text)) return '';
  // A marker owns the rest of its line. Retain unrelated turns on either side.
  return text.replace(remove, ' ').split(/\r\n?|\n/u)
    .filter(row => !row.toLowerCase().includes(rules.asset))
    .map(row => row.trimEnd()).filter(Boolean).join('\n').trim();
}

export function stripQqPlaceholders(value) {
  return stripInternalMarkers(bodyOf(value)).replace(qqPlaceholder, ' ').replace(/\s+/gu, ' ').trim();
}

export const stripContinuityMarkers = stripInternalMarkers;
export const containsInternalMarker = hasInternalMarker;
