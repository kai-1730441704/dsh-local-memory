import { readFileSync } from 'node:fs';
import policy from '../_contracts/policy.json' with { type: 'json' };

// Qwen3's Split pre-tokenizer, followed by ByteLevel with no added prefix space.
const pieces = /'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
// The splitter handles LF explicitly. Count multi-block prompts with the same byte-level BPE.
const byteSymbols = Array.from({ length: 256 }, (_, byte) => {
  if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174) {
    return String.fromCharCode(byte);
  }
  const extra = byte < 33 ? byte : byte <= 160 ? byte - 94 : 67;
  return String.fromCharCode(256 + extra);
});

let tokenizer;
let loadedEnvKey;

function loadTokenizer() {
  // An explicit but unreadable override must leave this process in degraded mode.
  const path = String(process.env.DSH_TOKENIZER_PATH || '').trim() || new URL('../assets/tokenizer.json', import.meta.url);
  try {
    const spec = JSON.parse(readFileSync(path, 'utf8'));
    const merges = spec?.model?.merges, tokens = spec?.added_tokens;
    const nonempty = value => typeof value === 'string' && value.length > 0;
    if (!Array.isArray(merges) || !merges.length || !Array.isArray(tokens) || !tokens.length
        || !tokens.every(token => nonempty(token?.content))) return null;
    const ranks = new Map();
    for (const pair of merges) {
      if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(nonempty)) return null;
      ranks.set(pair[0] + '\0' + pair[1], ranks.size);
    }
    if (ranks.size !== merges.length) return null;
    const added = tokens.map(({ content }) => content.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&'));
    return { ranks, addedPattern: new RegExp('(' + added.join('|') + ')', 'u') };
  } catch {
    return null;
  }
}

function countPiece(piece, ranks) {
  const symbols = Array.from(Buffer.from(piece), (byte) => byteSymbols[byte]);
  for (;;) {
    let index = -1;
    let rank = Infinity;
    for (let i = 0; i + 1 < symbols.length; i++) {
      const pairRank = ranks.get(`${symbols[i]}\0${symbols[i + 1]}`);
      if (pairRank < rank) {
        rank = pairRank;
        index = i;
      }
    }
    if (index === -1) return symbols.length;
    symbols.splice(index, 2, symbols[index] + symbols[index + 1]);
  }
}

export const MAX_BPE_INPUT_UNITS = policy.qwen.maxBpeInputUnits;
const singleHan = Buffer.from(readFileSync(new URL('../_contracts/qwen-single-han.b64', import.meta.url), 'ascii'), 'base64');
if (singleHan.length !== (0xa000 - 0x4e00) / 8) throw new Error('Invalid Qwen3 Han bitmap');
const number = /\p{N}/u;
const single = new Set(policy.qwen.singleTokenNumbers + policy.qwen.singleTokenPunctuation);

function countUnits(text, conservative) {
  let total = 0;
  for (const ch of String(text ?? '').normalize('NFC')) {
    const cp = ch.codePointAt(0);
    const i = cp - 0x4e00;
    if (cp < 128 || single.has(ch)) total++;
    else if (i >= 0 && i < 0x5200) total += (singleHan[i >> 3] & (1 << (i & 7))) ? 1 : 3;
    else if (!conservative && number.test(ch)) total++;
    else total += Buffer.byteLength(ch, 'utf8');
  }
  return total;
}

// Split isolates each number, but its byte-level representation can span several tokens.
// Only the budget bound adds byte headroom for unverified numeric characters.
export const qwenUnitCount = text => countUnits(text, false);
export const estimateQwenTokensUpper = text => countUnits(text, true);
export const estimateTokensFallback = estimateQwenTokensUpper;

export function hasExactQwenTokenizer() {
  const envKey = String(process.env.DSH_TOKENIZER_PATH || '').trim();
  if (tokenizer === undefined || loadedEnvKey !== envKey) {
    loadedEnvKey = envKey;
    tokenizer = loadTokenizer();
  }
  return Boolean(tokenizer);
}

export function estimateTokens(text) {
  const raw = String(text ?? '');
  // Never truncate an over-limit prompt or pass a huge piece to the quadratic BPE loop.
  if (raw.length > MAX_BPE_INPUT_UNITS) return estimateQwenTokensUpper(raw);
  const normalized = raw.normalize('NFC');
  if (!normalized) return 0;
  if (normalized.length > MAX_BPE_INPUT_UNITS || !hasExactQwenTokenizer()) return estimateTokensFallback(normalized);

  const { ranks, addedPattern } = tokenizer;
  return normalized.split(addedPattern).reduce((total, part, index) => {
    if (index % 2) return total + 1;
    for (const piece of part.matchAll(pieces)) total += countPiece(piece[0], ranks);
    return total;
  }, 0);
}
