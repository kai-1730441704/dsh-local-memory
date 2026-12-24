// Layer 2 owns intent scoring, focused queries, session context and both planners.
import { bodyOf } from './human-turn.js';
export { continuationPlan } from './auth-gate.js';
import { isMemoryCorrection, scoreIntent } from '../intent-lexicon.js';
import { withSpecificTerms } from './context-aliases.js';
import {
  BARE_RECALL, BARE_REFERENCE, DEFERRED_CHOICE, ELLIPSIS, LOCAL_AGREEMENT, LOCAL_QUESTION,
  LOCAL_REFERENCE, LOOKUP_REQUEST, MAX_EVIDENCE_CHARS, MAX_FOCUSED_CHARS, MAX_HISTORY_CHARS,
  MULTIPLE_TOPICS, NON_ENTITY, PAIR_SEPARATOR, PAST, RECALL_QUESTION, RECALL_SIGNALS, RECURRENCE,
  REFERENCE, REFERENCE_FOLLOWUP, SHARED_ATTRIBUTE, STAGE_PREFIX, SWITCH, VAGUE_REFERENCE,
  getMessageSourceKind, isAssistantSourceKind, isConversationMessage, isDialogueRoleKind,
  pairedProactiveIndices, stripContinuityMarkers, SINGLE_STOP,
} from './conversation-rules.js';
import { findEvidence, referenceHistory } from './history.js';
import {
  classifyCasual, focusContext, recallAnchors, stripCasualPrefix, stripSocial, topicWords,
} from './topics.js';

export function sanitizeQueryText(text) {
  const input = stripContinuityMarkers(String(text ?? ''));
  if (!/<\/?compacted-summary\b|\[(?:tool\/|event\/|dsh-)/iu.test(input)) return input;
  // Omit nested or truncated checkpoints without joining the words on their sides.
  let depth = 0, start = 0;
  const kept = [];
  for (const tag of input.matchAll(/<\/?compacted-summary\b[^<>]*>/giu)) {
    if (!depth) kept.push(input.slice(start, tag.index));
    if (tag[0][1] === '/') depth = Math.max(0, depth - 1);
    else if (!tag[0].endsWith('/>')) depth++;
    start = tag.index + tag[0].length;
  }
  if (!depth) kept.push(input.slice(start));
  return kept.join(' ')
    .replace(/\[(?:tool\/|event\/|dsh-)[^[\]\r\n]*\](?:[ \t]*(\{[^\r\n]*\}|ok|done|success|completed|failed|已完成|已收到)(?=[ \t]*(?:\r?\n|$)))?/giu,
      (_, receipt) => {
        if (receipt?.startsWith('{')) {
          try { JSON.parse(receipt); } catch { return ' ' + receipt; }
        }
        return ' ';
      })
    .replace(/\s+/gu, ' ').trim();
}

const TIME_GREETING = /^(?:早安|晚安|午安|早上好|晚上好)[呀啊啦哦哟~!。?…\s]*$/u;

export function nonMeaningfulGate(text) {
  // Bare greetings disappear in stripSocial. A greeting with particles retains its low-intent trace.
  const rest = stripSocial(sanitizeQueryText(text).normalize('NFKC'));
  return TIME_GREETING.test(rest) ? 'low_intent_skip' : 'small_talk_skip';
}

export function hasMeaningfulQuery(text) {
  const query = stripSocial(sanitizeQueryText(text).normalize('NFKC'));
  if (!query || TIME_GREETING.test(query)) return false;
  // Short questions still need the existing context and continuation routes.
  if (/^\p{Script=Han}{1,6}(?:吗|呢|么)[？！?!。…]*$/u.test(query)
      || ELLIPSIS.test(query) || recallAnchors(query).length) return true;
  if (/[a-z]{3}/iu.test(query)) return true;
  let count = 0;
  for (const ch of query) {
    if (/\p{Script=Han}/u.test(ch) && !SINGLE_STOP.has(ch) && !/[我你它是啊吧呢哦嗯哈]/u.test(ch)
        && ++count === 2) return true;
  }
  return false;
}

const FOCUS_BOUNDARY = /(?<quote>“[^“”\r\n]{2,48}”|‘[^‘’\r\n]{2,48}’|「[^「」\r\n]{2,48}」|『[^『』\r\n]{2,48}』|"[^"\r\n]{2,48}")|(?<dialogue>(?:随口|顺口|轻声|低声|笑着|认真)?(?:问道|说道|问|道|说|提|聊)[她他你]?\s*[:：])|(?<ending>[。！？!?；;]+)|[\r\n]+|——/gu;

function legacyPlan(text, priorMessages, messageReaders, options) {
  const cleaned = stripSocial(text);
  const query = options.intentGate ? stripCasualPrefix(cleaned) : cleaned;
  if (!query) return { gate: 'small_talk_skip' };
  const past = PAST.test(query);
  const recurrence = RECURRENCE.test(query);
  if (options.intentGate && !past && !recurrence) {
    const gate = classifyCasual(query, text, priorMessages.length > 0);
    if (gate) return { gate };
  }
  const normalized = query.replace(/[\p{P}\s]+$/u, '');
  if (!past && !recurrence && priorMessages.length
      && (LOCAL_REFERENCE.test(normalized) || LOCAL_QUESTION.test(normalized))) {
    return { gate: 'session_only_skip' };
  }

  const words = (past || recurrence) ? topicWords(query) : null;
  const dependent = past && (REFERENCE.test(query) || BARE_RECALL.test(normalized)
    || (ELLIPSIS.test(query) && words.size < 2));
  if ((!dependent && !recurrence) || SWITCH.test(query)) return { query, mode: 'direct' };
  const snippets = findEvidence(priorMessages, query, words, messageReaders, !dependent && words.size >= 2);
  if (snippets.length) {
    const focused = options.focusedRecall
      ? focusContext(query, snippets)
      : { query: [query, ...snippets].join(' ') };
    return { ...focused, mode: 'contextual', currentQuery: query };
  }
  if (dependent || words.size < 2) return { gate: 'context_unresolved' };
  return { query, mode: 'direct' };
}
function scopedQuery(query) {
  const clauses = query.split(/(?<=[。！？!?；;\n])\s*|(?=[，,]\s*(?:另外|对了|顺便|说回|换个话题))/u);
  const pivot = clauses.findLastIndex((part) => SWITCH.test(part.replace(/^[，,\s]+/u, '')));
  if (pivot < 0) return { query, pivot: false };
  return { query: clauses.slice(pivot).join(' ').replace(/^[，,\s]+/u, '').replace(SWITCH, '').trim(), pivot: true };
}

function entityCount(words) {
  const specific = [...words].filter((word) => !NON_ENTITY.has(word));
  return specific.filter((word) => !specific.some((other) => other !== word && other.includes(word))).length;
}

function extractFocusedRecallQuery(text) {
  if (text.length <= 60) return;
  const spoken = text.replace(STAGE_PREFIX, '').trim() || text;
  const hasRecallSignal = (clause) => PAST.test(clause) || RECURRENCE.test(clause)
    || scoreIntent(clause, false).intentSignals.some((signal) => RECALL_SIGNALS.includes(signal));
  const clauses = [];
  const quotes = new Set();
  let start = 0;
  let hasQuote = false;
  let afterDialogue = false;
  const append = (end) => {
    const clause = spoken.slice(start, end).trim();
    if (!clause) return;
    clauses.push({ text: clause, hasQuote, afterDialogue });
    hasQuote = false;
    afterDialogue = false;
  };
  // Consume quoted phrases before sentence breaks so punctuation inside a quote stays intact.
  for (const match of spoken.matchAll(FOCUS_BOUNDARY)) {
    const { quote, dialogue, ending } = match.groups;
    if (quote) {
      quotes.add(quote);
      hasQuote = true;
      continue;
    }
    append(match.index + (ending?.length || 0));
    start = match.index + match[0].length;
    if (dialogue) afterDialogue = true;
  }
  append(spoken.length);
  if (!quotes.size && !/[？?]/u.test(spoken) && !hasRecallSignal(spoken)) return;

  const recallClauses = clauses.map((clause) => clause.hasQuote || RECALL_QUESTION.test(clause.text)
    || hasRecallSignal(clause.text));
  const firstRecall = recallClauses.indexOf(true);
  if (firstRecall < 0 || (firstRecall === 0 && spoken === text && !clauses[0].afterDialogue)) return;

  const budget = Math.min(MAX_FOCUSED_CHARS, Math.floor(text.length * 0.78));
  const missingQuotes = (parts) => [...quotes].filter((quote) => !parts.some((part) => part.includes(quote)));
  if (missingQuotes([]).join(' ').length > budget) return;
  const selected = new Map();
  const addClause = (index) => {
    const clause = clauses[index].text;
    const parts = [...selected.values()];
    if (parts.includes(clause)) return false;
    parts.push(clause);
    if ([...parts, ...missingQuotes(parts)].join(' ').length > budget) return false;
    selected.set(index, clause);
    return true;
  };

  const subjects = new Set();
  for (let i = firstRecall; i < clauses.length; i += 1) {
    const clause = clauses[i];
    if (!recallClauses[i] && !REFERENCE.test(clause.text)) continue;
    if (!addClause(i)) continue;
    if (i > 0 && !clause.afterDialogue && !clause.hasQuote && clause.text.length < 15
        && !entityCount(topicWords(clause.text.replace(PAST, '').replace(REFERENCE, '').replace(RECALL_QUESTION, '')))) {
      subjects.add(i - 1);
    }
  }
  if (!selected.size) return;
  for (const index of subjects) addClause(index);
  const parts = [...selected.keys()].sort((a, b) => a - b).map((index) => selected.get(index));
  const focused = [...parts, ...missingQuotes(parts)].join(' ');
  if (focused.length >= 12) return focused;
}

function hasUnresolvedReference(query) {
  if (VAGUE_REFERENCE.test(query)) return true;
  const reference = BARE_REFERENCE.exec(query);
  if (!reference || !REFERENCE_FOLLOWUP.test(query.slice(reference.index + reference[0].length))) return false;
  const preceding = query.slice(0, reference.index).split(/[，。！？,!?]/u).at(-1);
  return entityCount(topicWords(preceding)) < 2;
}

function sessionLedger(messages, { readMessage, clean, isPrivate }) {
  const ledger = { options: false, userOptions: false, change: false, answer: false };
  const excluded = pairedProactiveIndices(messages);
  const start = Math.max(0, messages.length - 4);
  for (let i = messages.length - 1; i >= start; i -= 1) {
    if (excluded.has(i)) continue;
    const message = messages[i];
    if (!isConversationMessage(message)) continue;
    const role = message?.role || message?.senderRole;
    const kind = getMessageSourceKind(message);
    if (!isDialogueRoleKind(role, kind)) continue;
    const raw = readMessage(message);
    if (!raw || raw.length > MAX_HISTORY_CHARS || isPrivate(raw) || raw.includes('<!-- dsh-memory:')) break;
    const text = clean(raw);
    if (SWITCH.test(text) || isPrivate(text)) break;
    const options = /(?:两|二|2)[个种套版]|[两二2]版|方案[一二]|\bA\b.*\bB\b/u.test(text)
      || (role === 'assistant' && /还是.{2,18}[?？]$/u.test(text));
    ledger.options ||= options;
    ledger.userOptions ||= options && role === 'user';
    ledger.change ||= /(?:刚|已经|已|把).{0,16}(?:改成|换成|改为|换为)|(?:已改|已换)/u.test(text);
    ledger.answer ||= role === 'assistant' && !/[？?]\s*$/u.test(text)
      && /(?:^|[，。,:：；;\s])(?:先|再|把|请|应该|建议|需要|必须|不要|可以|不能)\S/u.test(text);
  }
  return ledger;
}

const HISTORY_CUE = /上(?:一)?次|上回|上(?:个)?[周月年]|上礼拜|前(?:天|晚|几天|一阵)|昨[天日晚]|以前|之前|先前|早先|当时|当初|那[晚次天年夜场]|记得|记不记|来着|说过|聊过|提过|做过|试过|约定|老规矩|平时|一向|过去|初次|第[一1]次|往事|回忆|早些时候|前阵子|那阵|昔日|\d{4}\s*[-年/.]\s*\d{1,2}|\d{1,2}\s*月\s*\d{1,2}\s*[日号]?/u;

export function hasHistoricalRecallCue(raw, queryPlan) {
  const text = stripContinuityMarkers(bodyOf(raw));
  if (isMemoryCorrection(text) || HISTORY_CUE.test(text) || LOOKUP_REQUEST.test(text)) return true;
  const signals = queryPlan?.intentSignals || [];
  return signals.some(s => RECALL_SIGNALS.includes(s) || s === 'topic_switch');
}

export function careStateTopic(text) {
  if (/同事|朋友|小说|故事|角色|电影|台词|别人|妈妈|爸爸|家人|室友|同学|孩子|他|她|你|如果|假如|没有|没再|不再|据说|[“「"]/u.test(text)) return false;
  return /失眠|睡不着|头疼|偏头痛|胃(?:又)?疼|发烧|感冒|淋雨|淋湿|淋透|噩梦/u.test(text);
}

export function planRecallQuery(text, priorMessages = [], messageReaders = {}, options = { intentGate: true }) {
  text = sanitizeQueryText(bodyOf(text));
  const excludedPrior = pairedProactiveIndices(priorMessages);
  priorMessages = priorMessages.filter((message, index) => !excludedPrior.has(index) && isConversationMessage(message));
  if (!priorMessages.length && !hasMeaningfulQuery(text) && !isMemoryCorrection(text)) {
    return { gate: nonMeaningfulGate(text), intentScore: -4, intentSignals: ['casual'] };
  }
  const readMessage = messageReaders.readMessage;
  const clean = messageReaders.clean ?? (s => s);
  messageReaders = { ...messageReaders, readMessage: (message) => stripContinuityMarkers(readMessage(message) || ''),
    clean: raw => sanitizeQueryText(clean(raw)) };
  const references = options.scope ? referenceHistory(priorMessages,options.scope,messageReaders) : priorMessages;
  if (!options.intentGate) return legacyPlan(text, references, messageReaders, options);
  const care=options.careStateTopic===true && careStateTopic(text);
  const early = classifyCasual(text.trim(), text, priorMessages.length > 0);
  if (early && !care && !isMemoryCorrection(text) && !HISTORY_CUE.test(text)) return { gate: early, intentScore: -4, intentSignals: ['casual'] };
  const scoped = scopedQuery(stripCasualPrefix(stripSocial(text)));
  const focusedQuery = extractFocusedRecallQuery(scoped.query);
  const query = scoped.query || (care ? text : "");
  const current = { currentQuery: query, focusedQuery: focusedQuery || query, ...(focusedQuery ? { focusedCue: focusedQuery } : {}) };
  const words = topicWords(query);
  const intent = scoreIntent(query, words.size > 0);
  const has = (name) => intent.intentSignals.includes(name);
  if (scoped.pivot) intent.intentSignals.push('topic_switch');
  const anchors = options.focusedRecall ? recallAnchors(query) : [];
  const direct = () => ({ ...withSpecificTerms(query, anchors, Boolean(options.focusedRecall), options.aliasesPath),
    mode: 'direct', ...current, ...intent });
  if (care) return {...direct(),care:true};
  if (has('life_continuity') || isMemoryCorrection(text)) return direct();
  const skip = (gate) => ({ gate, ...intent });
  if (!query || (has('reaction') && !has('recurrence') && !has('recall_particle'))
      || (has('personal_state') && !has('past') && !has('recall_particle'))) {
    return skip('small_talk_skip');
  }
  const normalized = query.replace(/[\p{P}\s]+$/u, '');
  const history = scoped.pivot ? [] : priorMessages;
  const historical = RECALL_SIGNALS.some(has);
  const ledger = sessionLedger(history, messageReaders);
  if (history.length && (LOCAL_AGREEMENT.test(normalized) || LOCAL_QUESTION.test(normalized)
      || (LOCAL_REFERENCE.test(normalized) && (!historical || ledger.options))
      || (ledger.change && /改回原来/u.test(query))
      || (ledger.answer && /^(?:还是|依然|仍然)(?:不行|没好|不对)$/u.test(normalized)))) {
    intent.intentSignals.push('session_local');
    return skip('session_only_skip');
  }
  if (!historical) {
    const singleTopic = words.size === 1 && words.has(normalized.toLowerCase());
    const expanded = direct();
    if (!(has('question') || has('problem') || expanded.anchors.length || singleTopic || LOOKUP_REQUEST.test(query))) {
      // Dated follow-ups ending in 呢 can lack both a scored past signal and a question mark.
      return HISTORY_CUE.test(query) && /呢[\p{P}\s]*$/u.test(query) ? expanded : skip('low_intent_skip');
    }
    if (MULTIPLE_TOPICS.test(query)) return skip('context_unresolved');
    return expanded;
  }

  const confirmation = history.length > 0 && anchors.length === 0 && has('past')
    && /(?:不是|没有|有没有).{0,12}(?:吗|么|[？?])$/u.test(query);
  const dependent = REFERENCE.test(query) || VAGUE_REFERENCE.test(query)
    || BARE_RECALL.test(normalized) || ELLIPSIS.test(query)
    || has('recurrence') || has('persistence') || has('continuation') || confirmation;
  const entities = entityCount(words);
  const foreground = !confirmation && !hasUnresolvedReference(query)
    && (entities >= 2 || anchors.length > 0 || (!history.length && entities === 1 && has('problem')));
  const unresolvedDecision = ledger.userOptions && entities < 2 && DEFERRED_CHOICE.test(query);
  if (!unresolvedDecision && (!dependent || foreground)) return direct();
  const snippets = findEvidence(scoped.pivot ? [] : references, query, words, messageReaders, false);
  if (snippets.length) {
    if (intent.intentScore < 3 && has('persistence')) {
      intent.intentScore += 1;
      intent.intentSignals.push('resolved_context');
    }
    // An immediately preceding assistant option can supply a missing attribute for a named user topic.
    if (has('continuation') && !options.scope && ledger.options && snippets.length === 1 && history.at(-1)?.role === 'assistant') {
      const last = messageReaders.readMessage(history.at(-1));
      const kind = getMessageSourceKind(history.at(-1));
      if (last.length <= MAX_EVIDENCE_CHARS && !messageReaders.isPrivate(last)
          && isAssistantSourceKind(kind) && !last.includes('<!-- dsh-memory:')) snippets.push(last);
    }
    const focused = options.focusedRecall ? focusContext(query, snippets) : { query: [query, ...snippets].join(' ') };
    const pair = snippets[0].split(PAIR_SEPARATOR).map((part) => part.trim());
    const sharedAttribute = REFERENCE.test(query) && SHARED_ATTRIBUTE.test(query)
      && pair.length === 2 && pair.every((part) => topicWords(part).size);
    return { ...current, ...withSpecificTerms(focused.query, focused.anchors, Boolean(options.focusedRecall), options.aliasesPath), mode: 'contextual',
      referenceContext: snippets[0],
      ...(sharedAttribute ? { pairedSubjects: pair.map((part) => part.split(/的(?=\p{Script=Han})/u, 1)[0]) } : {}),
      unresolvedDecision, ...intent };
  }
  return skip('context_unresolved');
}
