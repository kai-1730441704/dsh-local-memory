import { messageIdOf } from './group-turn.js';
import {
  ELLIPSIS, EVIDENCE_PREFACE, LOCAL_QUESTION, MAX_EVIDENCE_CHARS, MAX_HISTORY_CHARS,
  MAX_HISTORY_MESSAGES, MULTIPLE_TOPICS, PAIR_REFERENCE, PAIR_SEPARATOR, SENTENCE_BREAK, SWITCH,
  getMessageSourceKind, isConversationMessage, isDialogueRoleKind, pairedProactiveIndices,
} from './conversation-rules.js';
import { overlap, stripSocial, topicWords } from './topics.js';

export function protectedMessage(ids, message) {
  // Legacy hosts omit the map. A failed lookup on an A2 surface denies all history.
  const id = String(messageIdOf(message) ?? '');
  return ids === null || (ids !== undefined && (!id.trim() || ids.has(id)));
}

export function recentMessages(messages, latestIndex, ids) {
  const excluded = pairedProactiveIndices(messages, latestIndex);
  const prior = [];
  for (let index = latestIndex - 1; index >= 0 && prior.length < MAX_HISTORY_MESSAGES; index -= 1) {
    if (!excluded.has(index) && !protectedMessage(ids, messages[index]) && isConversationMessage(messages[index])) {
      prior.push(messages[index]);
    }
  }
  return prior.reverse();
}

// Restrict only retrieval history. Never use inherited text as the permission input.
export function referenceHistory(history, scope, readers) {
  const accepted = [];
  let turns = 0;
  for (const m of history.toReversed()) {
    const src = m.source ?? m.meta?.source ?? {};
    const raw = readers.readMessage(m);
    if (!raw || readers.isPrivate(raw) || SWITCH.test(raw) || /别记|别提|忘掉|换个话题|<!-- dsh-memory:/u.test(raw)) break;
    if ((m.role ?? m.senderRole) !== 'user' || (src.kind && src.kind!=='user')) continue;
    if (++turns > 2) break;
    const epoch = src.bindingEpoch ?? src.binding_epoch ?? m.binding_epoch;
    if ((scope.qq || epoch != null || Number(scope.epoch)>0) &&
        (epoch == null || scope.epoch == null || String(epoch)!==String(scope.epoch))) break;
    if ((m.sessionId ?? src.sessionId ?? scope.sid) !== scope.sid ||
        (src.identityScope && src.identityScope !== scope.identity)) break;
    const task = src.taskId ?? m.taskId ?? m.task_id;
    if (scope.task && task !== scope.task) continue;
    const t = m.said_at ?? m.timestamp ?? m.createdAt ?? m.created_at ?? m.meta?.timestamp;
    const sec = Number.isFinite(+t) ? +t/(+t>=1e11 ? 1000 : 1) : Date.parse(t)/1000;
    const literal = /\b(?:[a-zA-Z_][\w-]*\.[a-zA-Z][\w]{0,9}|[a-zA-Z]\w*_\w+|[a-z]\w*[A-Z]\w+|[a-zA-Z_]\w*\(\))/u.test(raw);
    const ttl = scope.qq && turns===1 && literal ? 900 : 300;
    if (!Number.isFinite(sec) || scope.now < sec || scope.now-sec>ttl) break;
    accepted.unshift(m);
  }
  return accepted;
}

export function findEvidence(priorMessages, query, queryWords, { readMessage, clean, isPrivate }, requireMatch) {
  const candidates = [];
  const excluded = pairedProactiveIndices(priorMessages);
  for (let i = priorMessages.length - 1; i >= 0; i -= 1) {
    if (excluded.has(i)) continue;
    const message = priorMessages[i];
    if (!isConversationMessage(message)) continue;
    const role = String(message?.role || message?.senderRole || '').toLowerCase();
    const kind = getMessageSourceKind(message);
    if (!isDialogueRoleKind(role, kind)) continue;
    const raw = readMessage(message);
    if (!raw || raw.includes('<!-- dsh-memory:')) continue;
    if (raw.length > MAX_HISTORY_CHARS || isPrivate(raw)) {
      if (role === 'user') break;
      continue;
    }
    const text = stripSocial(clean(raw));
    if (!text) continue;
    if (isPrivate(text)) {
      if (role === 'user') break;
      continue;
    }
    const boundary = role === 'user' && SWITCH.test(text);

    if (!ELLIPSIS.test(text) && !LOCAL_QUESTION.test(text.replace(/[？?]+$/, ''))) {
      for (const sentence of text.replace(SWITCH, '').split(SENTENCE_BREAK)) {
        const snippet = sentence.trim().replace(EVIDENCE_PREFACE, '');
        if (!snippet || snippet.length > MAX_EVIDENCE_CHARS || MULTIPLE_TOPICS.test(snippet)) continue;
        const words = topicWords(snippet);
        if (words.size < 2) continue;
        candidates.push({ snippet, words, role, shared: overlap(queryWords, words) });
      }
    }
    if (boundary) break;
  }

  const matches = candidates.filter(({ shared }) => shared > 0).sort((a, b) => b.shared - a.shared);
  if (requireMatch && !matches.length) return [];
  const userCandidates = candidates.filter(({ role }) => role === 'user');
  const preferred = userCandidates.length ? userCandidates : candidates;
  const pairs = PAIR_REFERENCE.test(query) ? preferred.filter(({ snippet }) => (
    snippet.split(PAIR_SEPARATOR).length === 2
  )) : [];
  const pool = matches.length ? matches : pairs.length === 1 ? pairs : preferred;
  const first = pool[0];
  if (!first) return [];

  const topicalWords = new Set([...first.words].filter((word) => !queryWords.has(word)));
  for (const other of pool.slice(1)) {
    if (other.shared !== first.shared) break;
    const otherTopic = new Set([...other.words].filter((word) => !queryWords.has(word)));
    if (topicalWords.size && otherTopic.size && overlap(topicalWords, otherTopic) === 0
        && (matches.length || other.role === first.role)) return [];
  }
  const supporting = candidates.find(({ snippet, words }) => (
    snippet !== first.snippet && overlap(topicalWords, words) > 0
      && [...words].some((word) => !first.words.has(word) && !queryWords.has(word))
  ));
  return supporting ? [first.snippet, supporting.snippet] : [first.snippet];
}
