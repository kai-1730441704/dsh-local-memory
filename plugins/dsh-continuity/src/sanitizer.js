import { hasCredential } from './_shared/credentials.js';

export { hasCredential };

const PRIVATE_TEXT = /\b(?:zone|privacy)\s*["']?\s*[:=]\s*["']?(?:private|restricted)\b|\[\s*(?:private|restricted)\s*\]/iu;
const COMPACTION_SOURCES = new Set(['compaction', 'compact-checkpoint']);
const CONTEXT_SOURCES = new Set(['runtime-context', ...COMPACTION_SOURCES, 'auto-recall', 'tool-registry', 'skill-catalog']);
const MEMORY_MARKER = /<!--\s*dsh-memory:/iu;

export const isCompactionSource = (source) => COMPACTION_SOURCES.has(source?.kind);
export const isHumanMessage = (message, data) => [message?.source, data?.source].every((source) =>
  source == null || source.kind === 'user' || source.kind === 'user-question-reply');

export function privateRecord(value) {
  return value?.privacy === 'private' || value?.zone === 'private' || value?.privateMode === true
    || value?.private_mode === true || value?.noTraceMode === true || value?.noTrace === true
    || value?.no_trace_mode === true || value?.no_trace === true;
}

export function publicRecord(value) {
  return !privateRecord(value) && value?.privacy !== 'restricted' && value?.zone !== 'restricted';
}

export function fitBytes(text, limit) {
  if (Buffer.byteLength(text) <= limit) return text;
  let result = '';
  let bytes = 0;
  for (const character of text) {
    bytes += Buffer.byteLength(character);
    if (bytes > limit) break;
    result += character;
  }
  return result.trimEnd();
}

export function safeText(value, limit = 320) {
  const text = credentialFree(value);
  if (MEMORY_MARKER.test(text) || PRIVATE_TEXT.test(text)) return '';
  return fitBytes(text, limit);
}

const normalized = value => value.normalize('NFKC').replace(/[\p{Cf}\u0000-\u0008\u000B\u000C\u000E-\u001F]/gu, '');
function credentialFree(value, limit = 8192) {
  if (typeof value !== 'string' || value.length > limit) return '';
  const text = normalized(value);
  if (hasCredential(text)) return '';
  return text.replace(/\s+/gu, ' ').trim();
}

export function messageText(message) {
  const content = message?.content ?? message?.text;
  if (typeof content === 'string') return content;
  return Array.isArray(content)
    ? content.filter((part) => part?.type === 'text' && typeof part.text === 'string').map((part) => part.text).join('\n')
    : '';
}

export function extractTurnText(message, limit = 320) {
  return safeText(messageText(message), limit);
}

export const ALLOWED_WORKING_ZONES = new Set(['normal', 'work', 'daily', 'global']);

// Check normalized text for secrets and injected markers, while retaining the
// original punctuation, spacing and line breaks in the local dialogue snapshot.
export function dialogueText(value) {
  const checked = credentialFree(value, Infinity);
  return checked && !MEMORY_MARKER.test(checked) && !PRIVATE_TEXT.test(checked) ? value : '';
}

export function dialogue(message, data, event) {
  const metadata = [event, event?.meta, message, message?.meta, message?.source, data, data?.meta, data?.source];
  if (Array.isArray(message?.content)) {
    for (const part of message.content) metadata.push(part, part?.meta, part?.source);
  }
  if (metadata.some((entry) => !publicRecord(entry) || CONTEXT_SOURCES.has(entry?.kind)
    || (entry?.zone != null && !ALLOWED_WORKING_ZONES.has(entry.zone)))) return;
  const text = dialogueText(messageText(message));
  if (!text) return;
  return { text, work: metadata.some((entry) => entry?.zone === 'work') };
}

export function workingText(message, data, privateMode) {
  const source = message?.source;
  const metadata = [message, message?.meta, source, data, data?.meta, data?.source];
  if (privateMode || metadata.some((entry) => !publicRecord(entry))
      || (Array.isArray(message?.content) && message.content.some((part) => !publicRecord(part) || !publicRecord(part?.meta)))
      || CONTEXT_SOURCES.has(source?.kind) || CONTEXT_SOURCES.has(data?.source?.kind)) return '';
  if (metadata.some((entry) => entry?.zone != null && !ALLOWED_WORKING_ZONES.has(entry.zone))) {
    return '';
  }
  return safeText(messageText(message));
}

export function normalItem(item, now) {
  if (!publicRecord(item) || item?.zone !== 'normal') return;
  const at = item.at ?? item.timestamp_ms ?? item.updated_at;
  if (!Number.isFinite(at) || now - at < 0 || now - at >= 48 * 60 * 60 * 1000) return;
  const text = safeText(item.text ?? item.summary ?? item.content);
  if (text) return { text, at, open: item.open !== false && !['done', 'closed', 'fulfilled', 'cancelled'].includes(item.status) };
}

export function language(text) {
  const sample = (typeof text === 'string' ? text.slice(0, 8192) : '')
    .replace(/```[\s\S]*?```|`[^`]*`|<!--[^]*?-->|https?:\/\/\S+/gu, '');
  const han = sample.match(/\p{Script=Han}/gu)?.length ?? 0;
  const latin = sample.match(/\b[a-zA-Z]{2,}\b/gu)?.length ?? 0;
  const other = sample.match(/(?!\p{Script=Han}|\p{Script=Latin})\p{Letter}/gu)?.length ?? 0;
  if (other >= 4 && other >= Math.min(6, han)) return 'non-chinese';
  if (han >= 4 && han >= latin) return 'chinese';
  if (latin >= 4 && latin > 2 * han) return 'english';
  return 'other';
}
