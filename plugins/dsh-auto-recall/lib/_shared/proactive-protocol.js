// Keep stateful RegExp (/g, /y) module-private.
const FORMAT_CHAR_RE = /\p{Cf}/gu;
const REASONING_BLOCK_RE = /<(think|reasoning)\b[^>]*>[\s\S]*?(?:<\/\1>|$)/giu;
const PROACTIVE_TAG_RE = /^\s*<proactive(?:_[a-z0-9-]+)?(?:\s|\/|>)/iu;
const NO_OP_TAG_RE = /^<no_op(?:\s*\/)?>/iu;

export const DELIVERY_STATUS_EVENT = 'plugin:dsh-wakeup/delivery-status';
export const FAILED_DELIVERY_STATUS_LIST = Object.freeze(['suppressed_noop', 'delivery_failed']);
export const FAILED_DELIVERY_STATUSES = new Set(FAILED_DELIVERY_STATUS_LIST);

export function isFailedDeliveryStatus(status) {
  return typeof status === 'string' && FAILED_DELIVERY_STATUSES.has(status);
}

export function isProactiveSourceKind(kind) {
  return typeof kind === 'string' && kind.startsWith('proactive');
}

export function isProactiveSource(source) {
  return isProactiveSourceKind(source?.kind);
}

export function isAssistantSourceKind(kind) {
  return !kind || kind === 'assistant' || kind === 'model';
}

export function isProactiveText(text) {
  if (typeof text !== 'string' || !text) return false;
  return PROACTIVE_TAG_RE.test(text.replace(FORMAT_CHAR_RE, ''));
}

export function isNoOpText(text) {
  if (typeof text !== 'string' || !text) return false;
  const visible = text.replace(FORMAT_CHAR_RE, '').replace(REASONING_BLOCK_RE, '').trim();
  return NO_OP_TAG_RE.test(visible);
}

export function isDeliveryStatusRecord(item) {
  if (!item || typeof item !== 'object') return false;
  if (item.type === DELIVERY_STATUS_EVENT) return true;
  const kind = item.source?.kind ?? item.meta?.source?.kind ?? item.data?.source?.kind;
  return kind === 'delivery-status';
}

function eventEnvelopes(obj) {
  if (!obj || typeof obj !== 'object') return [];
  const out = [];
  for (const root of [obj, obj.data, obj.message, obj.data?.message]) {
    if (!root || typeof root !== 'object') continue;
    out.push(root);
    if (root.meta && typeof root.meta === 'object') out.push(root.meta);
  }
  return out;
}

export function readEventChainId(obj) {
  for (const env of eventEnvelopes(obj)) {
    if (typeof env.chainId === 'string' && env.chainId) return env.chainId;
    if (typeof env.source?.chainId === 'string' && env.source.chainId) return env.source.chainId;
  }
  return null;
}

export function readProactiveChainId(obj) {
  for (const env of eventEnvelopes(obj)) {
    if (isProactiveSource(env.source)) {
      return typeof env.source.chainId === 'string' && env.source.chainId ? env.source.chainId : null;
    }
  }
  return undefined;
}
