import {
  ACTIVE_MULTI_MAX_TOKENS,
  ACTIVE_MULTI_MAX_UTF8_BYTES,
  ACTIVE_RENDER_MAX_TOKENS,
  ACTIVE_RENDER_MAX_UTF8_BYTES as LIMIT,
  ACTIVE_RESULT_LIMIT,
} from './limits.js';
import { answerWindow, retainedBody } from '../window.js';
import { withProvenance } from './hot-ranking.js';
import { formatAttributionStamp, guardContextText, itemTimestampMs } from './injection-format.js';
import { captionTagPattern, photoTagPattern } from './_shared/markers.js';
import { estimateTokens, hasExactQwenTokenizer } from './qwen-tokens.js';

const STRIPPED_RENDER_FIELDS = new Set(['elapsedMs', 'privacy', 'zone', 'write_actor']);
const SEARCH_NOTE = 'old→new;rel-date=row;h/q/i≠fact;wrong-speaker/omitted→unverified;list all';

function serializeForModel(value) {
  return guardContextText(
    JSON.stringify(value, (key, field) => (STRIPPED_RENDER_FIELDS.has(key) ? undefined : field)),
  );
}

const protectedText = new RegExp(
  `否|不|没|别|除非|只有|如果|但|条件|更正|截止|\\d{4}[-年/]|假设|引用|\\b(?:not|no|never|unless|except|only|if|but|correction|updated|hypothetical|quoted)\\b|n['’]t\\b|${photoTagPattern()}`,
  'iu',
);
const protectedCaptionTag = new RegExp(captionTagPattern(), 'u');

function hasProtectedText(text) {
  return protectedText.test(text) || protectedCaptionTag.test(text);
}

const PROTECTED_TAG_SPANS = [
  new RegExp(photoTagPattern(), 'giu'),
  new RegExp(captionTagPattern(), 'gu'),
];

function clipsProtectedTagSpan(original, rawStart, rawEnd) {
  for (const re of PROTECTED_TAG_SPANS) {
    for (const m of original.matchAll(re)) {
      const start = m.index ?? 0;
      const end = start + m[0].length;
      if (start < rawStart || end > rawEnd) return true;
    }
  }
  return false;
}

function compactWithMap(text) {
  let compact = '';
  const map = [];
  for (let i = 0; i < text.length; i += 1) {
    if (!/\s/u.test(text[i])) {
      compact += text[i];
      map.push(i);
    }
  }
  return { compact, map };
}

function safeOmission(_item, original, map, fragmentLen, offset) {
  if (offset < 0 || fragmentLen <= 0 || offset + fragmentLen > map.length) return false;
  const rawStart = map[offset];
  const rawEnd = map[offset + fragmentLen - 1] + 1;
  if (clipsProtectedTagSpan(original, rawStart, rawEnd)) return false;
  const before = original.slice(0, rawStart);
  const after = original.slice(rawEnd);
  return !hasProtectedText(before) && !hasProtectedText(after);
}

function isPinnedCorrection(meta, entry) {
  return meta?.kind === 'correction'
    || /^(?:\[[^\]\r\n]+\]\s*)?(?:\[纠错\]|【纠错优先)/u.test(String(entry?.text || ''));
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
  const clean = entries => (entries || []).filter(x => x?.text?.trim()).flatMap((x, order) => {
    const orig = x?.id != null ? options.originals?.get(x.id) : null;
    const meta = orig
      ? {
        ...orig,
        ...x,
        observed_at: orig.observed_at ?? x.observed_at,
        said_at: orig.said_at ?? x.said_at,
        speaker: orig.speaker ?? x.speaker,
        provenance: orig.provenance ?? x.provenance,
        superseded_by: orig.superseded_by ?? x.superseded_by,
        kind: orig.kind ?? x.kind,
      }
      : x;
    if (!retainedBody(meta, x.text, options)) return [];
    const stamp = formatAttributionStamp(meta, { includeTier: false, zone: options.zone });
    const {
      privacy: _p, zone: _z, write_actor: _w,
      observed_at: _o, speaker: _s, provenance: _pr,
      superseded_by: _sb,
      ...pub
    } = x;
    const rawText = String(x.text);
    const supVal = meta.superseded_by ?? x.sup;
    const hasSup = supVal != null && supVal !== '' && supVal !== false;
    const entry = {
      ...pub,
      ...(hasSup ? { sup: supVal } : {}),
      text: applySearchStamp(meta, rawText, stamp),
      excerpt: Boolean(x.excerpt),
    };
    metaByEntry.set(entry, { rawText, meta, stamp, ts: itemTimestampMs(meta), order });
    return [entry];
  });
  const live = clean(result?.evidence).slice(0, ACTIVE_RESULT_LIMIT);
  const cold = clean(result?.coldMatches).slice(0, ACTIVE_RESULT_LIMIT);
  const hasMore = result?.hasMore === true;
  const hasNextOffset = hasMore && Number.isInteger(result?.nextOffset) && result.nextOffset >= 0;
  const hasOffset = Number.isInteger(result?.offset) && result.offset > 0;
  const rawHint = result?.hint && typeof result.hint === 'object' && !Array.isArray(result.hint)
    && typeof result.hint.retry === 'string' && result.hint.retry.trim()
    ? { retry: result.hint.retry.trim() }
    : null;
  const evidence = [];
  const coldMatches = [];
  const serialize = (withNote = false, withHint = false) => {
    const found = evidence.length > 0 || coldMatches.length > 0;
    return serializeForModel({
      status: found ? 'found' : 'no_match',
      ...(result?.requestId != null && { requestId: result.requestId }),
      ...(Array.isArray(result?.evidence) && { evidence }),
      ...(Array.isArray(result?.coldMatches) && { coldMatches }),
      ...(found && hasMore ? { hasMore: true } : {}),
      ...(found && hasNextOffset ? { nextOffset: result.nextOffset } : {}),
      ...(hasOffset ? { offset: result.offset } : {}),
      ...(!found && withHint && rawHint ? { hint: rawHint } : {}),
      ...(withNote ? { note: SEARCH_NOTE } : {}),
    });
  };
  const fits = (withNote = false, withHint = false) => {
    const multi = evidence.length > 3;
    const maxBytes = multi ? ACTIVE_MULTI_MAX_UTF8_BYTES : LIMIT;
    const maxTokens = multi ? ACTIVE_MULTI_MAX_TOKENS : ACTIVE_RENDER_MAX_TOKENS;
    const json = serialize(withNote, withHint);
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
      const { compact, map } = compactWithMap(original);
      const window = answerWindow(
        originalItem,
        original,
        { ...options, maxChars: original.length - 1 },
        part => {
          const fragment = part.text.replace(/\s+/gu, '');
          const offset = compact.indexOf(fragment);
          if (!safeOmission(metadata, original, map, fragment.length, offset)) return false;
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
  if (evidence.length > 1) {
    const prevOrder = evidence.slice();
    evidence.sort((a, b) => {
      const ia = metaByEntry.get(a);
      const ib = metaByEntry.get(b);
      const pinA = isPinnedCorrection(ia?.meta, a) ? 0 : 1;
      const pinB = isPinnedCorrection(ib?.meta, b) ? 0 : 1;
      if (pinA !== pinB) return pinA - pinB;
      if (pinA === 1) {
        const ta = ia?.ts ?? Infinity;
        const tb = ib?.ts ?? Infinity;
        if (ta !== tb) return ta - tb;
      }
      return (ia?.order ?? 0) - (ib?.order ?? 0);
    });
    if (!fits()) {
      evidence.splice(0, evidence.length, ...prevOrder);
    }
  }
  const includeNote = (evidence.length > 0 || coldMatches.length > 0) && fits(true, false);
  const includeHint = !evidence.length && !coldMatches.length && Boolean(rawHint) && fits(false, true);
  const rendered = serialize(includeNote, includeHint);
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
