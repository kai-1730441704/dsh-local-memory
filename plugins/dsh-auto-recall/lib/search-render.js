import { ACTIVE_RENDER_MAX_UTF8_BYTES as LIMIT, ACTIVE_RESULT_LIMIT } from './limits.js';
import { answerWindow, retainedBody } from '../window.js';
import { withProvenance } from './hot-ranking.js';
import { guardContextText } from './injection-format.js';
import { estimateTokens, hasExactQwenTokenizer } from './qwen-tokens.js';

function serializeForModel(value) {
  return guardContextText(JSON.stringify(value, (key, field) => key === 'elapsedMs' ? undefined : field));
}

const protectedText = /否|不|没|别|除非|只有|如果|但|条件|更正|截止|\d{4}[-年/]|假设|引用/iu;

function safeOmission(_item, compact, fragment, offset) {
  if (offset < 0) return false;
  const before = compact.slice(0, offset);
  const after = compact.slice(offset + fragment.length);
  return !protectedText.test(before + after);
}

export function boundedSearch(result, tokens = false, options = {}) {
  const clean = entries => (entries || []).filter(x => x?.text?.trim()).flatMap(x => (
    !retainedBody(x, x.text, options) ? [] : [{ ...x, text: withProvenance(x, x.text), excerpt: Boolean(x.excerpt) }]
  ));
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
    const json = serialize();
    return Buffer.byteLength(json) <= LIMIT
      && (tokens !== true || !hasExactQwenTokenizer() || estimateTokens(json) <= 480);
  };
  // Try the next ranked body when a protected qualifier prevents safe trimming.
  // The input is bounded to three graded candidates per source.
  while (live.length || cold.length) {
    evidence.push(...live);
    coldMatches.push(...cold.slice(0, ACTIVE_RESULT_LIMIT - evidence.length));
    while (!fits() && coldMatches.length > (evidence.length ? 0 : 1)) coldMatches.pop();
    while (!fits() && evidence.length > 1) evidence.pop();
    if (!fits() && (evidence.length || coldMatches.length)) {
      const head = evidence[0] || coldMatches[0];
      const original = head.text;
      const originalItem = { ...head };
      const metadata = evidence.length && options.originals?.get(head.id) || originalItem;
      const compact = original.replace(/\s+/gu, '');
      const window = answerWindow(
        originalItem,
        original,
        { ...options, maxChars: original.length - 1 },
        part => {
          const fragment = part.text.replace(/\s+/gu, '');
          const offset = compact.indexOf(fragment);
          if (!safeOmission(metadata, compact, fragment, offset)) return false;
          head.text = withProvenance(originalItem, part.text);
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
