import { containsCredential, matchesPrivateKeyword } from './auth-gate.js';
export { documentationText } from './_shared/credentials.js';

export const TRACE_RING_LIMIT = 50;
export const HARD_TIMEOUT_MS = 450;
export const ACTIVE_TIMEOUT_MS = 2000;
export const ACTIVE_MAX_QUERIES = 2;
export const ACTIVE_QUERY_CHARS = 240;
export const ACTIVE_FILTER_CHARS = 240;
export const ACTIVE_RESULT_LIMIT = 5;
export const QQ_MAX_TOKENS = 500;
export const FULL_MAX_TOKENS = 1200;
export const NON_COMPACT_ITEM_MAX_CHARS = 480;
export const COMPACT_ITEM_MAX_CHARS = 900;
export const SIBLING_MAX_CHARS = 120;

export const SHORT_CONTINUATION_SET = new Set([
  '继续',
  '好',
  '好的',
  '嗯',
  '嗯嗯',
  '哦',
  '行',
  '收到',
  '可以',
  '没问题',
  'ok',
  'okay',
  'yes',
  'no',
  'sure',
  'thanks',
  'thx',
  '谢谢',
  '1',
]);

// Legacy callers use patterns.some(pattern => pattern.test(text)).
export const CREDENTIAL_PATTERNS = [{ test: containsCredential }];
export const DEFAULT_PRIVATE_PATTERNS = [{ test: matchesPrivateKeyword }];

export const HOT_PRIVATE_TAG_PATTERNS = [
  /\[private\]/i,
  /#private\b/i,
  /privacy\s*[:=]\s*private/i,
  /<!--\s*private\s*-->/i,
];
export const ACTIVE_RENDER_MAX_UTF8_BYTES = 1360;
export const ACTIVE_RENDER_MAX_TOKENS = 480;
export const ACTIVE_MULTI_MAX_UTF8_BYTES = 2048;
export const ACTIVE_MULTI_MAX_TOKENS = 680;
