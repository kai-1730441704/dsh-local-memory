import { bodyOf, originalText } from './human-turn.js';
import { stripContinuityMarkers } from './_shared/markers.js';
import { messageIdOf } from './group-turn.js';
import { protectedMessage } from './history.js';
import { createHash } from 'node:crypto';
import os from 'node:os';
import path from 'node:path';
import {
  RECALL_CONTEXT_SOURCES, getMessageSourceKind, recentMessages,
} from '../conversation.js';
import {
  isConversationMessage, isDialogueRoleKind, pairedProactiveIndices,
} from './conversation-rules.js';
import { SHORT_CONTINUATION_SET } from './limits.js';
import { sanitizeQueryText } from './query-plan.js';
export { sanitizeQueryText, hasMeaningfulQuery } from './query-plan.js';

const LOCAL_MODEL_RE =
  /(^|[:/_-])(local|ollama|vllm|llama\.cpp|lmstudio|0\.6b|localhost|127\.0\.0\.1)($|[:/_-])/i;

export function resolveHotDir(config = {}) {
  return path.resolve(
    config?.hotDir ||
      process.env.DSH_MEM_HOT_DIR ||
      path.join(os.homedir(), '.dsh', 'memory', 'runtime')
  );
}

export function qqProjection(ctx, sessionId, message) {
  const rpcId = message?.source?.rpcId ?? message?.meta?.source?.rpcId;
  if (!String(rpcId ?? '').startsWith('qq:')) return null;
  try {
    const bridge = ctx.get?.('dshQqBridge') ?? ctx.dshQqBridge;
    return bridge?.getTurnProjection?.(sessionId, rpcId) ?? null;
  } catch { return null; }
}

export { stripQqPlaceholders } from './_shared/markers.js';

function normalizeContinuation(text) {
  return String(text || '')
    .trim()
    .toLowerCase()
    .replace(/[。！!？?.,，~～]+$/g, '');
}

export function isShortContinuation(text, hasPriorSession) {
  if (!hasPriorSession) return false;
  const normalized = normalizeContinuation(sanitizeQueryText(bodyOf(text)));
  if (!normalized) return true;
  return SHORT_CONTINUATION_SET.has(normalized);
}

export function estimateTokens(text) {
  if (!text) return 0;
  return Math.ceil([...String(text)].length * 0.67);
}

function cleanSessionId(value) {
  return String(value ?? '').normalize('NFKC').replace(/[\p{Cc}\p{Cf}]/gu, '').trim();
}

export function normalizeSessionId(value) {
  return [...cleanSessionId(value)].slice(0, 160).join('') || 'desktop';
}

// Tool execution and stream adoption must never inherit the fallback session.
export function validatedSessionId(value) {
  const id = typeof value === 'string' ? cleanSessionId(value) : '';
  return id && [...id].length <= 160 ? id : null;
}

export function resolveSessionId(payload, decision, turn) {
  return normalizeSessionId([
    decision?.sessionId, payload?.agent?.session?.id, payload?.agent?.sessionId,
    payload?.session?.id, payload?.sessionId, payload?.agent?.id, turn?.sessionId,
  ].find((id) => String(id ?? '').trim()));
}

export function isLifeAutoSession(sid) {
  const s = String(sid || '').trim();
  return s === 'autonomous' || s.startsWith('autonomous:');
}

export function extractTextFromMessage(msg, textOnly = false) {
  if (!msg) return '';
  const sourceKind = getMessageSourceKind(msg);
  if (typeof sourceKind === 'string' && RECALL_CONTEXT_SOURCES.has(sourceKind)) return '';
  if (typeof msg === 'string') return stripContinuityMarkers(msg);
  if (typeof msg.text === 'string') return stripContinuityMarkers(msg.text);
  if (typeof msg.content === 'string') return stripContinuityMarkers(msg.content);
  if (Array.isArray(msg.content)) {
    return stripContinuityMarkers(msg.content
      .map((part) => {
        if (typeof part === 'string') return part;
        if (part && typeof part.text === 'string'
            && (!textOnly || !part.type || part.type === 'text')) return part.text;
        return '';
      })
      .filter(Boolean)
      .join(textOnly ? '\n' : ' '));
  }
  return '';
}

function isUserMessage(msg) {
  if (!msg || typeof msg !== 'object') return false;
  const role = String(msg.role || msg.senderRole || '').toLowerCase();
  if (role) return role === 'user';
  return Boolean(msg.text || msg.content);
}

export function findLatestUserTurn(messages) {
  if (!Array.isArray(messages) || messages.length === 0) {
    return { index: -1, message: null, blockedKind: null };
  }
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (!message || typeof message !== 'object') {
      return { index: -1, message: null, blockedKind: 'system' };
    }
    const kind = getMessageSourceKind(message);
    if (typeof kind === 'string' && RECALL_CONTEXT_SOURCES.has(kind)) {
      continue;
    }
    if (isUserMessage(message)) {
      return { index: i, message, blockedKind: null };
    }
    const role = String(message.role || message.senderRole || '').toLowerCase();
    if (role === 'assistant' && (!kind || kind === 'assistant' || kind === 'model')) {
      continue;
    }
    if (role === 'tool' && (!kind || kind === 'tool')) {
      continue;
    }
    return {
      index: -1,
      message: null,
      blockedKind: (typeof kind === 'string' && kind) ? kind : (role || 'system'),
    };
  }
  return { index: -1, message: null, blockedKind: 'system' };
}

export function visibleMessages(messages, ids) {
  return protectedMessage(ids, findLatestUserTurn(messages).message) ? [] : messages?.filter(m => !protectedMessage(ids, m));
}
export function findLatestRealHumanTurn(messages, beforeIndex) {
  if (!Array.isArray(messages) || beforeIndex <= 0) return null;
  for (let i = beforeIndex - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (!message || typeof message !== 'object') continue;
    const role = String(message.role || message.senderRole || '').toLowerCase();
    if (role && role !== 'user') continue;
    if (getMessageSourceKind(message) === 'user') return message;
  }
  return null;
}

// Only bridge replies to a turn this session actually admitted for persistence.
// Never backfill history from a private interval, a proactive wake, or a tool.
export function previousAssistantReply(messages, before, previous, sessionId, revision, isPrivate, ids) {
  if (previous?.groupRestricted || previous?.generationCurrent?.() === false) return '';
  if (!previous?.recordable || previous.replyDelivered || previous.sessionId !== sessionId || previous.revision !== revision) return '';
  let reply = '';
  for (let i = before - 1; i >= 0; i--) {
    const msg = messages[i];
    if (protectedMessage(ids, msg)) return '';
    const kind = getMessageSourceKind(msg);
    if (RECALL_CONTEXT_SOURCES.has(kind)) continue;
    const role = msg?.role || msg?.senderRole;
    if (role === 'user') return kind === 'user' && (messageIdOf(msg) ?? msg) === previous.turnId ? reply : '';
    if (role === 'tool' && (!kind || kind === 'tool')) continue;
    if (role !== 'assistant' || (kind && kind !== 'assistant' && kind !== 'model')) return '';
    if (!reply) {
      if (Array.isArray(msg.content) && msg.content.some((part) => /^tool/iu.test(part?.type))) return '';
      const text = extractTextFromMessage(msg, true);
      if (isPrivate(text) || originalText(msg).includes('<!-- dsh-memory:')) return '';
      reply = text;
    }
  }
  return '';
}

/**
 * Extract sourceKind, rawText, and hasPriorSession from ONE single message source
 * without mixing decision.messages and session.deriveMessages().
 */
export function extractLatestUserQuestion(event, decision = null, ids) {
  const eventKind = getMessageSourceKind(event);
  if (event?.isSystem || (typeof eventKind === 'string' && eventKind !== '' && eventKind !== 'user')) {
    const blockedEventKind = (typeof eventKind === 'string' && eventKind !== '' && eventKind !== 'user')
      ? eventKind
      : 'system';
    return { sourceKind: blockedEventKind, rawText: '', hasPriorSession: false, platform: null };
  }

  let msgList = null;
  if (Array.isArray(decision?.messages) && decision.messages.length > 0) {
    msgList = decision.messages;
  } else if (Array.isArray(event?.messages) && event.messages.length > 0) {
    msgList = event.messages;
  }

  if (msgList) {
    const { index: latestIdx, message: latestMsg, blockedKind } = findLatestUserTurn(msgList);
    if (latestIdx >= 0 && latestMsg) {
      const msgKind = getMessageSourceKind(latestMsg);
      const sourceKind = (typeof msgKind === 'string' && msgKind) ? msgKind : 'missing';
      let hasPriorSession = false;
      const excludedPrior = pairedProactiveIndices(msgList, latestIdx);
      for (let i = 0; i < latestIdx; i += 1) {
        if (excludedPrior.has(i)) continue;
        const m = msgList[i];
        if (protectedMessage(ids, m) || !isConversationMessage(m)) continue;
        const role = String(m?.role || '').toLowerCase();
        if (isDialogueRoleKind(role, getMessageSourceKind(m))) {
          hasPriorSession = true;
          break;
        }
      }
      return {
        sourceKind: String(sourceKind),
        rawText: extractTextFromMessage(latestMsg,true),
        hasPriorSession,
        priorMessages: recentMessages(msgList, latestIdx, ids),
        platform: latestMsg?.source?.platform ?? latestMsg?.meta?.source?.platform ?? null,
        rpcId: latestMsg?.source?.rpcId ?? latestMsg?.meta?.source?.rpcId,
      };
    }
    // Treat a message list with no eligible user message as a non-user wakeup.
    const firstKind = blockedKind || getMessageSourceKind(msgList[msgList.length - 1]) || 'system';
    return { sourceKind: String(firstKind), rawText: '', hasPriorSession: false, platform: null };
  }

  const singleMsg = event?.message;
  if (singleMsg && !isUserMessage(singleMsg)) {
    const singleKind = getMessageSourceKind(singleMsg);
    const singleRole = String(singleMsg?.role || singleMsg?.senderRole || '').toLowerCase();
    return {
      sourceKind: String((typeof singleKind === 'string' && singleKind) ? singleKind : (singleRole || 'system')),
      rawText: '',
      hasPriorSession: false,
      platform: null,
    };
  }
  const singleKind = getMessageSourceKind(singleMsg);
  const sourceKind = (typeof singleKind === 'string' && singleKind)
    ? singleKind
    : (!singleMsg && typeof eventKind === 'string' && eventKind ? eventKind : 'missing');
  const rawText = RECALL_CONTEXT_SOURCES.has(sourceKind) ? '' :
    extractTextFromMessage(singleMsg,true) || stripContinuityMarkers(String(event?.userText ?? event?.text ?? ''));
  const hasPriorSession = Boolean(
    event?.hasPriorSession ??
      (typeof event?.turnIndex === 'number' && event.turnIndex > 0)
  );
  return {
    sourceKind: String(sourceKind),
    rawText,
    hasPriorSession,
    rpcId: singleMsg?.source?.rpcId ?? singleMsg?.meta?.source?.rpcId,
  };
}

export function detectLocalModel(event, config) {
  if (typeof event?.isLocalModel === 'boolean') return event.isLocalModel;
  if (typeof config?.isLocalModel === 'boolean') return config.isLocalModel;
  const modelName = String(
    event?.model ||
      event?.agent?.model ||
      event?.agent?.provider ||
      event?.agent?.session?.model ||
      event?.decision?.model ||
      event?.provider ||
      ''
  );
  if (!modelName) return false;
  return LOCAL_MODEL_RE.test(modelName);
}

export { originalText };
export { humanTurnId } from './human-turn.js';

export function fingerprint(msg) {
  return createHash('sha256').update(JSON.stringify([messageIdOf(msg), msg?.role, msg?.senderRole,
    msg?.source, msg?.meta?.source, msg?.text, msg?.content])).digest('hex');
}
