import * as shared from './_shared/qwen-tokens.js';
export const { hasExactQwenTokenizer, estimateQwenTokensUpper, qwenUnitCount, MAX_BPE_INPUT_UNITS } = shared;

export function estimateTokensFallback(text) {
  const raw = String(text ?? '');
  if (raw.length > MAX_BPE_INPUT_UNITS || !raw.startsWith('[mood-state]') && !/^[\p{Script=Han}，。]+$/u.test(raw)) {
    return shared.estimateTokensFallback(raw);
  }
  const compact = raw.replace(/[A-Za-z]+/gu, 'A').replace(/\s/gu, '');
  const prose = compact.replace(/[^\p{Script=Han}]/gu, '');
  const units = estimateQwenTokensUpper(prose);
  const symbols = compact.replace(/[\p{Script=Han}]/gu, '');
  const punctuation = symbols.match(/\p{P}/gu)?.length ?? 0;
  return Math.ceil((units === prose.length ? units * .82 : units) + punctuation * .72
    + estimateQwenTokensUpper(symbols.replace(/\p{P}/gu, '')));
}

export function estimateTokens(text) {
  return hasExactQwenTokenizer() ? shared.estimateTokens(text) : estimateTokensFallback(text);
}
