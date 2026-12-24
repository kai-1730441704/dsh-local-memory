import { randomUUID } from 'node:crypto';

class StreamFailure extends Error {
  constructor(code) {
    super(code);
    this.code = code;
  }
}

function checkTime({ signal, deadlineAtMs }) {
  if (signal?.aborted) throw new StreamFailure('aborted');
  if (deadlineAtMs != null && performance.now() >= deadlineAtMs) throw new StreamFailure('timeout');
}

const usageFields = {
  inputTokens: ['input_tokens', 'prompt_tokens'],
  outputTokens: ['output_tokens', 'completion_tokens'],
  cacheReadTokens: ['cache_read_tokens', 'cache_read_input_tokens'],
  cacheWriteTokens: ['cache_write_tokens', 'cache_creation_input_tokens'],
};

function mergeUsage(usage, sample) {
  for (const [key, [alias, vendor]] of Object.entries(usageFields)) {
    const n = sample[key] ?? sample[alias] ?? sample[vendor];
    if (Number.isSafeInteger(n) && n >= 0) usage[key] = n;
  }
}

function rawLength(chunk) {
  if (typeof chunk === 'string') return chunk.length;
  const length = value => typeof value === 'string' ? value.length : 0;
  let total = length(chunk?.text) + length(chunk?.delta) + length(chunk?.delta?.text)
    + length(chunk?.argumentsDelta) + length(chunk?.block?.arguments) + length(chunk?.block?.text)
    + length(chunk?.choices?.[0]?.delta?.content);
  if (Array.isArray(chunk?.message?.content)) {
    for (const block of chunk.message.content) total += length(block?.text);
  }
  return total;
}

function assemble(entry, index) {
  if (entry.closed) return entry.block;
  switch (entry.type) {
    case 'text':
    case 'reasoning':
      return { type: entry.type, text: entry.text };
    case 'tool-call':
      return { type: 'tool-call', id: entry.id ?? `call-${index}`, name: entry.name ?? '', arguments: entry.args };
    default:
      throw new Error(`cannot assemble incomplete block of type "${entry.type}"`);
  }
}

function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}

/**
 * With no policy this follows DSH BlockAssembler. push() throws on a policy
 * violation. blocks() and text() also check end-of-stream requirements.
 * text() projects only visible text, even when reasoning blocks are allowed.
 */
export class BlockAssembler {
  #entries = new Map();
  #options;
  #allowed;
  #failure;
  #finish;
  #usage;
  #replay;
  #finished = false;
  #logicalChars = 0;
  #rawChars = 0;
  #chunks = 0;

  constructor(options = {}) {
    this.#options = { ...options };
    const types = options.allowBlockTypes ?? (options.strictWhitelist ? ['text'] : null);
    if (types) this.#allowed = new Set(types);
    if (options.trackUsage) this.#usage = {};
    for (const key of ['maxChunks', 'maxRawChars', 'maxChars', 'maxBlockChars']) {
      const limit = options[key];
      if (limit != null && limit !== Infinity && (!Number.isSafeInteger(limit) || limit < 0)) {
        throw new RangeError(`Invalid ${key}`);
      }
    }
  }

  get usage() { return this.#usage; }
  get finished() { return this.#finished; }
  get finish() { return this.#finish ?? { kind: 'stop' }; }
  get logicalChars() { return this.#logicalChars; }
  get rawChars() { return this.#rawChars; }
  get chunkCount() { return this.#chunks; }

  push(chunk) {
    if (this.#failure) throw this.#failure;
    try {
      const opts = this.#options;
      checkTime(opts);
      if (++this.#chunks > opts.maxChunks) throw new StreamFailure('too_many_chunks');
      if (opts.onBeforeChunk?.(chunk) === false) throw new StreamFailure('aborted');
      this.#rawChars += rawLength(chunk);
      if (this.#rawChars > opts.maxRawChars) throw new StreamFailure('too_many_raw_chars');
      if (opts.rejectHiddenOrReasoning && (chunk?.hidden || chunk?.reasoning || chunk?.block?.hidden
        || chunk?.block?.reasoning || chunk?.type === 'reasoning-delta' || chunk?.blockType === 'reasoning'
        || chunk?.block?.type === 'reasoning' || chunk?.type === 'reasoning')) {
        throw new StreamFailure('hidden-or-reasoning');
      }
      if (opts.strictWhitelist && (this.#finished || chunk?.error)) throw new StreamFailure('invalid-event');
      if (this.#finished && opts.ignorePostFinishDeltas && (typeof chunk === 'string'
        || ['text', 'text-delta', 'reasoning-delta', 'tool-call-delta', 'content_block_delta'].includes(chunk?.type))) return;

      if (typeof chunk === 'string' && opts.acceptBareString) {
        return this.#block({ type: 'text-delta', index: 0, text: chunk });
      }
      if (opts.trackUsage && (chunk?.usage || ['usage', 'finish', 'message-end'].includes(chunk?.type))) {
        mergeUsage(this.#usage, chunk.usage ?? chunk.message?.usage ?? chunk);
      }
      if (opts.acceptVendorAliases && this.#vendor(chunk)) return;
      switch (chunk?.type) {
        case 'usage':
          if (!opts.trackUsage) this.#usage = chunk.usage;
          return;
        case 'finish':
          return this.#end(chunk.reason, chunk.replayState);
        case 'text':
        case 'text-delta':
        case 'reasoning-delta':
        case 'tool-call-delta':
        case 'block-start':
        case 'block-end':
          return this.#block(chunk);
        case 'abort': throw new StreamFailure('aborted');
        case 'error': throw new StreamFailure('transport');
        default:
          if (opts.strictWhitelist || !(opts.acceptBareString || opts.acceptVendorAliases)) {
            throw new StreamFailure('unsupported-event');
          }
      }
    } catch (error) {
      this.#failure = error;
      throw error;
    }
  }

  #vendor(chunk) {
    if (chunk?.type === 'content_block_delta' && chunk.delta?.type === 'text_delta') {
      this.#block({ type: 'text-delta', index: chunk.index, text: chunk.delta.text });
      return true;
    }
    if (chunk?.type === 'message-end') {
      const content = chunk.message?.content;
      if (!this.#entries.size && Array.isArray(content)) {
        for (const [index, block] of content.entries()) {
          if (block?.type === 'text') this.#block({ type: 'block-end', index, block });
        }
      }
      this.#end(chunk.reason ?? { kind: chunk.message?.stop_reason ?? 'stop' });
      return true;
    }
    const choice = chunk?.choices?.[0];
    const reason = chunk?.finish_reason ?? choice?.finish_reason;
    if (typeof choice?.delta?.content === 'string' && !(this.#finished && this.#options.ignorePostFinishDeltas)) {
      this.#block({ type: 'text-delta', index: 0, text: choice.delta.content });
    }
    if (reason) this.#end({ kind: reason });
    return Boolean(choice || reason);
  }

  #end(reason, replay) {
    const opts = this.#options;
    const kind = reason?.kind ?? reason;
    if (opts.requireFinishKind && this.#finished) throw new StreamFailure('duplicate-finish');
    if (opts.requireFinishKind && kind !== opts.requireFinishKind) throw new StreamFailure('unsupported-finish');
    if (opts.strictWhitelist && (reason?.failure || reason?.error)) throw new StreamFailure('failed-finish');
    this.#settled();
    this.#finished = true;
    this.#finish = reason;
    this.#replay = replay;
  }

  #settled() {
    if (!this.#options.requireAllBlocksSettled) return;
    // Delta-only protocols have no explicit start to settle.
    for (const entry of this.#entries.values()) {
      if (entry.started && !entry.closed) throw new StreamFailure('unsettled-block');
    }
  }

  #count(entry, nextLen) {
    const total = this.#logicalChars + (nextLen - entry.countedLen);
    if (nextLen > this.#options.maxBlockChars || total > this.#options.maxChars) {
      throw new StreamFailure('too_long');
    }
    this.#logicalChars = total;
    entry.countedLen = nextLen;
  }

  #block(chunk) {
    const opts = this.#options;
    const index = chunk.index ?? 0;
    if (opts.requireSafeIndex && (!Number.isSafeInteger(index) || index < 0 || Object.is(index, -0))) {
      throw new StreamFailure('invalid-index');
    }
    let entry = this.#entries.get(index);
    if (entry?.closed) {
      if (opts.strictWhitelist) throw new StreamFailure('closed-block');
      return;
    }
    const start = chunk.type === 'block-start';
    const end = chunk.type === 'block-end';
    const type = start ? chunk.blockType : end ? chunk.block?.type
      : chunk.type === 'tool-call-delta' ? 'tool-call' : chunk.type === 'reasoning-delta' ? 'reasoning' : 'text';
    if (!type || (this.#allowed && !this.#allowed.has(type))) {
      if (opts.strictWhitelist || opts.requireSafeIndex || !type) throw new StreamFailure('unsupported-block');
      return;
    }
    if (!entry) {
      entry = { type, text: '', args: '', started: false, closed: false, countedLen: 0 };
      this.#entries.set(index, entry);
    }
    if (start) {
      if (opts.strictWhitelist && entry.started) throw new StreamFailure('duplicate-start');
      entry.started = true;
      return;
    }
    if (end) {
      const block = chunk.block;
      if (type === 'text' && typeof block.text !== 'string') throw new StreamFailure('invalid-text');
      const content = type === 'tool-call' ? block.arguments : block.text;
      this.#count(entry, typeof content === 'string' ? content.length : 0);
      entry.closed = true;
      entry.block = block;
      entry.text = entry.args = '';
    } else if (type === 'tool-call') {
      this.#count(entry, entry.args.length + chunk.argumentsDelta.length);
      entry.id = chunk.id;
      if (chunk.name) entry.name = chunk.name;
      entry.args += chunk.argumentsDelta;
    } else {
      const piece = opts.strictWhitelist ? chunk.text : chunk.text ?? chunk.delta;
      if (typeof piece !== 'string') throw new StreamFailure('invalid-text');
      this.#count(entry, entry.text.length + piece.length);
      entry.text += piece;
    }
  }

  #assembled() {
    if (this.#failure) throw this.#failure;
    if (this.#options.requireFinishKind && !this.#finished) throw new StreamFailure('missing-finish');
    this.#settled();
    const all = Array.from(this.#entries, ([index, entry]) => assemble(entry, index));
    const keep = block => block.type !== 'tool-call';
    const blocks = this.finish.kind === 'max-tokens' ? all.filter(keep) : all;
    let replay = this.#replay;
    if (replay?.blocks !== undefined) {
      if (replay.blocks.length !== all.length) replay = undefined;
      else if (blocks.length !== all.length) {
        replay = { response: replay.response, blocks: replay.blocks.filter((_, i) => keep(all[i])) };
      }
    }
    return { blocks, replay };
  }

  blocks() { return this.#assembled().blocks; }
  get replayState() { return this.#assembled().replay; }

  text() {
    return this.blocks().filter(block => block.type === 'text').map(block => block.text).join('');
  }

  interruptedBlocks() {
    if (this.#failure) throw this.#failure;
    const blocks = [];
    for (const [index, entry] of this.#entries) {
      const type = entry.block?.type ?? entry.type;
      if (type !== 'text' && type !== 'reasoning') continue;
      const block = assemble(entry, index);
      if (block.text.trim()) blocks.push(block);
    }
    return blocks;
  }

  message(source) {
    return freeze(structuredClone({
      role: 'assistant', id: randomUUID(), source: { kind: 'model', ...source }, content: this.blocks(),
    }));
  }
}

export function createStreamAssembler(options) {
  return new BlockAssembler(options);
}

function finishFailure(chunk, assembler, options) {
  const reason = assembler.finish;
  const kind = reason?.kind ?? reason;
  const error = chunk?.error ?? reason?.error ?? (kind === 'error' ? reason : undefined);
  if (kind === 'aborted' || error?.name === 'AbortError' || error?.code === 'ABORT_ERR') return 'aborted';
  if (options.acceptVendorAliases) {
    if (['length', 'max_tokens', 'max-tokens'].includes(kind)) return 'truncated';
    if (['refusal', 'refused', 'content_filter', 'content-filter'].includes(kind)) return 'refused';
    if (kind === 'rate_limit' || error?.status === 429 || error?.code === 'rate_limit') return 'rate_limit';
  }
  if (kind === 'error' || error) return 'transport';
}

// Await at most one pending read. A stalled provider cannot keep the caller waiting
// after cancellation, even if its iterator.return() also waits for the provider.
async function nextChunk(iterator, options) {
  checkTime(options);
  const { signal, deadlineAtMs } = options;
  if (!signal && deadlineAtMs == null) return iterator.next();
  const cancelled = Promise.withResolvers();
  const abort = () => cancelled.reject(new StreamFailure('aborted'));
  let timer;
  signal?.addEventListener('abort', abort, { once: true });
  if (Number.isFinite(deadlineAtMs)) {
    timer = setTimeout(() => cancelled.reject(new StreamFailure('timeout')),
      Math.max(0, Math.ceil(deadlineAtMs - performance.now())));
  }
  try {
    return await Promise.race([iterator.next(), cancelled.promise]);
  } finally {
    signal?.removeEventListener('abort', abort);
    clearTimeout(timer);
  }
}

/**
 * Mood-compatible (stream, maxChars, options) or (stream, policy).
 * deadlineAtMs uses the monotonic performance.now() clock.
 */
export async function assembleStreamText(stream, limit = Infinity, options = {}) {
  const policy = typeof limit === 'number'
    ? {
        acceptBareString: true, allowBlockTypes: ['text'], maxChunks: 65_536,
        maxRawChars: Math.max(64 * 1024, 4 * limit), ...options, maxChars: limit,
      }
    : limit;
  const assembler = new BlockAssembler(policy);
  let iterator;
  let done = false;
  try {
    if (typeof stream?.[Symbol.asyncIterator] !== 'function') throw new StreamFailure('invalid_stream');
    iterator = stream[Symbol.asyncIterator]();
    while (true) {
      const next = await nextChunk(iterator, policy);
      checkTime(policy);
      if (next.done) {
        done = true;
        break;
      }
      assembler.push(next.value);
      if (assembler.finished) {
        const failure = finishFailure(next.value, assembler, policy);
        if (failure) throw new StreamFailure(failure);
        if (policy.acceptVendorAliases && !policy.strictWhitelist) break;
      }
    }
    if (policy.acceptVendorAliases && !assembler.finished) throw new StreamFailure('network_error');
    const result = { ok: true, text: assembler.text() };
    if (policy.trackUsage) result.usage = assembler.usage;
    return result;
  } catch (error) {
    if (!(error instanceof StreamFailure)) throw error;
    policy.onFailure?.(error.code);
    return { ok: false, text: '' };
  } finally {
    if (!done) {
      try { Promise.resolve(iterator?.return?.()).catch(() => {}); } catch { /* Already closed. */ }
    }
  }
}
