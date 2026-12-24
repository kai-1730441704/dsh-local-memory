import { addAbortListener } from 'node:events';
import { eventMessage } from '../runtime.js';
import { messageText } from '../sanitizer.js';
import { HARD_FLUSH_TIMEOUT_MS } from '../worker_client.js';

export const OVERFLOW = 'CONTEXT_WINDOW_EXCEEDED';
export const GLOBAL = { global: true };
export const PREPEND = { prepend: true, global: true };
export const pending = (trigger) => trigger?.pending_gen > trigger?.acknowledged_gen;

export function isNoOpAssistant(data) {
  const text = messageText(eventMessage(data));
  if (typeof text !== 'string') return false;
  const cleaned = text.replace(/\p{Cf}/gu, '')
    .replace(/<(think|reasoning)\b[^>]*>[\s\S]*?(?:<\/\1>|$)/giu, '')
    .trim();
  return /^<no_op(?:\s*\/)?>/iu.test(cleaned);
}

export const validSessionId = (id) => typeof id === 'string' && id.length > 0 && !id.includes('\0');
export const seqOf = (session) => Number.isSafeInteger(session.seq) ? session.seq - 1 : (session.events?.at(-1)?.seq ?? -1);
export const hardFlushDeadline = (signal) => AbortSignal.any([AbortSignal.timeout(HARD_FLUSH_TIMEOUT_MS), ...(signal ? [signal] : [])]);

export function fallbackIsAgentLoopRequest(options) {
  return Boolean(
    options
    && typeof options === 'object'
    && !options.purpose
    && typeof options.sessionId === 'string'
    && options.sessionId.length > 0
    && Array.isArray(options.messages)
    && options.messages.length > 0,
  );
}

export function fallbackCreateUserMessage(payload) {
  return Object.freeze({ role: 'user', ...payload });
}

export async function untilAborted(promise, signal) {
  let listener;
  const aborted = new Promise((resolve) => { listener = addAbortListener(signal, () => resolve()); });
  try { return await Promise.race([promise, aborted]); } finally { listener[Symbol.dispose](); }
}
