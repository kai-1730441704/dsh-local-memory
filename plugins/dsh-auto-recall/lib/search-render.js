import {
  ACTIVE_MULTI_MAX_TOKENS,
  ACTIVE_MULTI_MAX_UTF8_BYTES,
  ACTIVE_RENDER_MAX_TOKENS,
  ACTIVE_RENDER_MAX_UTF8_BYTES as LIMIT,
  ACTIVE_RESULT_LIMIT,
} from './limits.js';
import { answerWindow, retainedBody } from '../window.js';
import { withProvenance } from './hot-ranking.js';
import { formatAttributionStamp, guardContextText } from './injection-format.js';
import { estimateTokens, hasExactQwenTokenizer } from './qwen-tokens.js';

const STRIPPED_RENDER_FIELDS = new Set(['elapsedMs', 'privacy', 'zone', 'write_actor']);

function serializeForModel(value) {
  return guardContextText(
    JSON.stringify(value, (key, field) => (STRIPPED_RENDER_FIELDS.has(key) ? undefined : field)),
  );
}

const protectedText = /否|不|没|别|除非|只有|如果|但|条件|更正|截止|\d{4}[-年/]|假设|引用/iu;

function safeOmission(_item, compact, fragment, offset) {
  if (offset < 0) return false;
  const before = compact.slice(0, offset);
  const after = compact.slice(offset + fragment.length);
  return !protectedText.test(before + after);
}

function applySearchStamp(meta, text, stamp) {
  const body = String(text ?? '');
  if (!body) return body;
  if (stamp) {
    const prefix = `${stamp} `;
    return body.startsWith(prefix) ? body : prefix + body;
  }
  return withProvenance(meta, body);
}

export function boundedSearch(result, tokens = false, options = {}) {
  const metaByEntry = new WeakMap();
  const clean = entries => (entries || []).filter(x => x?.text?.trim()).flatMap(x => {
    const orig = x?.id != null ? options.originals?.get(x.id) : null;
    const meta = orig
      ? {
        ...orig,
        ...x,
        observed_at: orig.observed_at ?? x.observed_at,
        speaker: orig.speaker ?? x.speaker,
        provenance: orig.provenance ?? x.provenance,
      }
      : x;
    if (!retainedBody(meta, x.text, options)) return [];
    const stamp = formatAttributionStamp(meta, { includeTier: false, zone: options.zone });
    const {
      privacy: _p, zone: _z, write_actor: _w,
      observed_at: _o, speaker: _s, provenance: _pr,
      ...pub
    } = x;
    const rawText = String(x.text);
    const entry = { ...pub, text: applySearchStamp(meta, rawText, stamp), excerpt: Boolean(x.excerpt) };
    metaByEntry.set(entry, { rawText, meta, stamp });
    return [entry];
  });
  const live = clean(result?.evidence).slice(0, ACTIVE_RESULT_LIMIT);
  const cold = clean(result?.coldMatches).slice(0, ACTIVE_RESULT_LIMIT);
  const evidence = [];
  const coldMatches = [];
  const serialize = () => serializeForModel({
    status: evidence.length || coldMatches.length ? 'found' : 'no_match',
    ...(result?.requestId != null && { requestId: result.requestId }),
    ...(Array.isArray(result?.evidence) && { evidence }),
    ...(Array.isArray(result?.coldMatches) && { coldMatches }),
  });
  const fits = () => {
    const multi = evidence.length > 3;
    const maxBytes = multi ? ACTIVE_MULTI_MAX_UTF8_BYTES : LIMIT;
    const maxTokens = multi ? ACTIVE_MULTI_MAX_TOKENS : ACTIVE_RENDER_MAX_TOKENS;
    const json = serialize();
    return Buffer.byteLength(json) <= maxBytes
      && (tokens !== true || !hasExactQwenTokenizer() || estimateTokens(json) <= maxTokens);
  };
  // Try the next ranked body when a protected qualifier prevents safe trimming.
  // The input is bounded to ACTIVE_RESULT_LIMIT graded candidates per source.
  while (live.length || cold.length) {
    evidence.push(...live);
    coldMatches.push(...cold.slice(0, ACTIVE_RESULT_LIMIT - evidence.length));
    while (!fits() && coldMatches.length > (evidence.length ? 0 : 1)) coldMatches.pop();
    while (!fits() && evidence.length > 1) evidence.pop();
    if (!fits() && (evidence.length || coldMatches.length)) {
      const head = evidence[0] || coldMatches[0];
      const info = metaByEntry.get(head);
      const original = info ? info.rawText : head.text;
      const metadata = info ? info.meta : { ...head };
      const stamp = info ? info.stamp : '';
      const originalItem = { ...metadata, text: original };
      const compact = original.replace(/\s+/gu, '');
      const window = answerWindow(
        originalItem,
        original,
        { ...options, maxChars: original.length - 1 },
        part => {
          const fragment = part.text.replace(/\s+/gu, '');
          const offset = compact.indexOf(fragment);
          if (!safeOmission(metadata, compact, fragment, offset)) return false;
          head.text = applySearchStamp(metadata, part.text, stamp);
          head.excerpt = true;
          return fits();
        },
      );
      if (!window?.text) {
        if (evidence.length) live.shift();
        else cold.shift();
        evidence.length = coldMatches.length = 0;
        continue;
      }
    }
    break;
  }
  const rendered = serialize();
  const value = JSON.parse(rendered);
  const survivingIds = (value.evidence || []).map(item => item.id);
  const archiveIds = (value.coldMatches || []).map(item => item.archive_id);
  return { rendered, value, survivingIds, archiveIds };
}

export function renderBoundedSearchResult(result, tokens = false) {
  if (!Array.isArray(result?.evidence) && !Array.isArray(result?.coldMatches)) {
    const raw = serializeForModel(result);
    if (result?.status !== 'found' && Buffer.byteLength(raw) <= LIMIT) return raw;
  }
  return boundedSearch(result, tokens).rendered;
}
