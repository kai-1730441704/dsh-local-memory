// Numeric projections only. Never retain a request, usage object, policy or provider metadata.
export const REFILL_MIN_PROMPT_TOKENS = 8192;
export const REFILL_MAX_HIT_RATIO = 0.5;
const kinds = ['main', 'compaction', 'distill', 'judge', 'aux'];
const verdicts = ['cold-start', 'post-compaction-refill', 'post-prune-refill',
  'post-policy-change', 'unexpected-refill', 'normal', 'unknown-usage'];
const count = n => Number.isSafeInteger(n) && n >= 0;
const optional = n => n === undefined || count(n);

export function normalizeUsage(usage) {
  if (!usage || typeof usage !== 'object') return null;
  const hits = [usage.prompt_cache_hit_tokens, usage.prompt_tokens_details?.cached_tokens,
    usage.cached_tokens].filter(n => n !== undefined);
  const raw = usage.prompt_tokens !== undefined || hits.length || usage.prompt_cache_miss_tokens !== undefined
    || usage.total_tokens !== undefined || usage.completion_tokens !== undefined;
  let prompt, read, write, output, total;
  if (raw) {
    if (usage.inputTokens !== undefined || usage.cacheReadTokens !== undefined || usage.cacheWriteTokens !== undefined
        || usage.outputTokens !== undefined || usage.totalTokens !== undefined)
      return null;
    prompt = usage.prompt_tokens;
    read = hits[0];
    if (!count(prompt) || !count(read) || read > prompt || hits.some(n => n !== read)
        || (usage.prompt_cache_miss_tokens !== undefined && usage.prompt_cache_miss_tokens !== prompt - read)) return null;
    output = usage.completion_tokens;
    total = usage.total_tokens;
  } else {
    // DSH omits the optional write counter on providers without cache writes.
    write = usage.cacheWriteTokens === undefined ? 0 : usage.cacheWriteTokens;
    read = usage.cacheReadTokens;
    if (!count(usage.inputTokens) || !count(read) || !count(write)) return null;
    prompt = usage.inputTokens + read + write;
    output = usage.outputTokens;
    total = usage.totalTokens;
  }
  if (!count(prompt) || !prompt || !optional(output) || !optional(total)
      || (total !== undefined && (total < prompt || output !== undefined && total !== prompt + output))) return null;
  return { promptTokens: prompt, cacheReadTokens: read, cacheWriteTokens: write, outputTokens: output,
    hitRatio: read / prompt };
}

export function samplingBlocked(meta) {
  return Boolean(meta?.privateMode || meta?.private_mode || meta?.noTrace || meta?.noTraceMode
    || meta?.no_trace_mode || meta?.no_trace || meta?.bystanderFrozen);
}

function bucket() {
  return { requests: 0, unknownUsage: 0, promptTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0,
    outputTokens: 0, lastVerdict: null };
}

// Eight doubles per sample (8 KiB at 128 entries). Accounting outlives the rolling window.
const width = 8;
export class CacheAudit {
  #ring;
  #next = 0;
  #size = 0;
  #totals = Object.fromEntries(kinds.map(kind => [kind, bucket()]));
  #previous;
  #pending;
  #minimum;
  #maximum;

  constructor({ capacity = 128, minPromptTokens = REFILL_MIN_PROMPT_TOKENS, maxHitRatio = REFILL_MAX_HIT_RATIO } = {}) {
    if (!count(capacity) || !capacity || capacity > 4096 || !count(minPromptTokens)
        || !Number.isFinite(maxHitRatio) || maxHitRatio < 0 || maxHitRatio > 1) throw new RangeError('Invalid cache audit limits');
    this.#ring = new Float64Array(capacity * width);
    this.#minimum = minPromptTokens;
    this.#maximum = maxHitRatio;
  }

  mark(cause) {
    // One boundary applies to one main request. Auxiliary calls cannot consume it.
    if (cause === 'compaction' || cause === 'prune' || cause === 'policy') this.#pending = cause;
  }

  #classify(sample, content, replace, history) {
    const prior = this.#previous;
    const cause = this.#pending;
    this.#pending = undefined;
    this.#previous = { prompt: sample?.promptTokens, content, replace };
    if (!sample) return 'unknown-usage';
    if (sample.hitRatio >= this.#maximum) return 'normal';
    const replaced = count(replace) && count(prior?.replace) && replace !== prior.replace;
    const changed = count(content) && count(prior?.content) && content !== prior.content;
    if (cause === 'prune') return 'post-prune-refill';
    if (cause === 'compaction' || replaced) return 'post-compaction-refill';
    if (cause === 'policy' || changed) return 'post-policy-change';
    if (!prior) return 'cold-start';
    // A long new turn can dominate the bill even when all reusable history hit.
    const reusable = Math.min(sample.promptTokens, prior.prompt ?? 0, count(history) ? history : Infinity);
    return reusable >= this.#minimum && sample.cacheReadTokens < reusable * this.#maximum
      ? 'unexpected-refill' : 'normal';
  }

  record(kind, usage, meta = {}) {
    if (!kinds.includes(kind) || samplingBlocked(meta) || samplingBlocked(usage)) return false;
    const sample = normalizeUsage(usage);
    const content = count(meta.contentGeneration) ? meta.contentGeneration : NaN;
    const replace = count(meta.replaceGeneration) ? meta.replaceGeneration : NaN;
    const verdict = kind === 'main' ? this.#classify(sample, content, replace, meta.reusableHistoryTokens)
      : sample ? 'normal' : 'unknown-usage';
    const totals = this.#totals[kind];
    totals.requests++;
    totals.lastVerdict = verdict;
    if (!sample) totals.unknownUsage++;
    else {
      totals.promptTokens += sample.promptTokens;
      totals.cacheReadTokens += sample.cacheReadTokens;
      if (sample.cacheWriteTokens !== undefined) totals.cacheWriteTokens += sample.cacheWriteTokens;
      if (sample.outputTokens !== undefined) totals.outputTokens += sample.outputTokens;
    }
    this.#ring.set([kinds.indexOf(kind), verdicts.indexOf(verdict), count(meta.at) ? meta.at : NaN,
      sample?.promptTokens ?? NaN, sample?.cacheReadTokens ?? NaN, sample?.cacheWriteTokens ?? NaN,
      content, replace], this.#next);
    this.#next = (this.#next + width) % this.#ring.length;
    this.#size = Math.min(this.#size + 1, this.#ring.length / width);
    return verdict;
  }

  snapshot() {
    const recent = Object.fromEntries(verdicts.map(key => [key, 0]));
    let prompt = 0, read = 0;
    for (let i = 0; i < this.#size * width; i += width) {
      if (this.#ring[i] !== 0) continue;
      recent[verdicts[this.#ring[i + 1]]]++;
      if (Number.isFinite(this.#ring[i + 3])) {
        prompt += this.#ring[i + 3];
        read += this.#ring[i + 4];
      }
    }
    const byKind = Object.fromEntries(kinds.map(kind => {
      const totals = this.#totals[kind];
      return [kind, Object.freeze({ ...totals,
        hitRatio: totals.promptTokens ? totals.cacheReadTokens / totals.promptTokens : null })];
    }));
    return Object.freeze({ size: this.#size, capacity: this.#ring.length / width,
      lastVerdict: byKind.main.lastVerdict, recentMainHitRatio: prompt ? read / prompt : null,
      recentVerdicts: Object.freeze(recent), byKind: Object.freeze(byKind) });
  }
}
