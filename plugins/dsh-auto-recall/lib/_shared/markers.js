import rules from '../_contracts/markers.json' with { type: 'json' };
import { bodyOf } from './human-turn.js';

const label = '\\[(?:' + [...rules.lineLabels, rules.lineFamily].join('|') + ')\\]';
const line = '(?:' + label + '|' + rules.proactive + '|<proactive(?=[\\s/>]))[^\\r\\n]*';
const source = [rules.memory, rules.think, line, rules.noOp].join('|');
const marker = new RegExp(source, 'iu');
const remove = new RegExp(source, 'giu');
const noOp = new RegExp('^' + rules.noOp, 'iu');
const qqPlaceholder = new RegExp(rules.qqPlaceholder, 'giu');
const turnSrcTail = new RegExp(rules.turnSrcTail, 'u');
const turnTagLead = new RegExp(`^\\s*${rules.turnTag}\\s*(?:\\([^)]{1,48}\\)\\s*)?`, 'u');
const speakerPrefixLead = /^\s*(?:\[[^\]\r\n]{1,24}\]\s*)?(?:\([^)\r\n]{1,48}\)\s*)?/u;
const speakerPrefixGeneric = new RegExp(rules.speakerPrefixGeneric, 'u');
const photoTagRe = new RegExp(rules.photoTagPrefix, 'giu');
const captionTagRe = new RegExp(rules.captionTag, 'gu');

function escapeRegex(value) {
  return String(value).replace(/[.*+?^$()|[\]\\]/gu, '\\$&');
}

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

export function stripTurnTail(source) {
  if (typeof source !== 'string') return '';
  const trimmed = source.trim();
  return trimmed ? trimmed.replace(turnSrcTail, '') : '';
}

export function photoTagPattern() {
  return rules.photoTagPrefix;
}

export function captionTagPattern() {
  return rules.captionTag;
}

export function extractPhotoTags(text) {
  const raw = String(text ?? '');
  if (!raw) return [];
  const matches = [];
  for (const m of raw.matchAll(photoTagRe)) {
    matches.push({ start: m.index, end: m.index + m[0].length, text: m[0] });
  }
  for (const m of raw.matchAll(captionTagRe)) {
    matches.push({ start: m.index, end: m.index + m[0].length, text: m[0] });
  }
  matches.sort((a, b) => a.start - b.start || b.end - a.end);
  const out = [];
  let cursor = -1;
  for (const m of matches) {
    if (m.start < cursor) continue;
    out.push(m.text);
    cursor = m.end;
  }
  return out;
}

export function stripSpeakerPrefix(text, actor) {
  const raw = String(text ?? '').trim();
  if (!raw) return '';
  const cleanActor = typeof actor === 'string' ? actor.trim() : '';
  if (cleanActor) {
    const re = new RegExp(rules.speakerPrefixTemplate.replace('{ACTOR}', escapeRegex(cleanActor)), 'iu');
    const stripped = raw.replace(re, '').trim();
    if (stripped !== raw) return stripped;
    const withoutTurn = raw.replace(turnTagLead, '').trim();
    return withoutTurn.replace(re, '').trim();
  }
  const tryGeneric = (candidate) => {
    const match = speakerPrefixGeneric.exec(candidate);
    if (!match) return null;
    const label = match[0]
      .replace(speakerPrefixLead, '')
      .replace(/\s*[:：]\s*$/u, '')
      .trim();
    if (label && !/^(?:https?|mailto|ftp|file)$/iu.test(label) && !candidate.slice(match[0].length).startsWith('//')) {
      return candidate.slice(match[0].length).trim();
    }
    return null;
  };
  const direct = tryGeneric(raw);
  if (direct !== null) return direct;
  const withoutTurn = raw.replace(turnTagLead, '').trim();
  if (withoutTurn !== raw) {
    return tryGeneric(withoutTurn) ?? withoutTurn;
  }
  return withoutTurn;
}

export const stripContinuityMarkers = stripInternalMarkers;
export const containsInternalMarker = hasInternalMarker;
