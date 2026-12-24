import {
  CASUAL_SEPARATOR, CASUAL_STATEMENT, ENGLISH_STOP, FOLLOWUP_WORDS, GENERAL_WORDS,
  GENERIC_IDENTIFIER, LOCAL_AGREEMENT, SINGLE_STOP, SOCIAL, SOCIAL_END, SOCIAL_SEPARATOR,
  SPECIFIC_IDENTIFIER, WORDS,
} from './conversation-rules.js';

const IDENTIFIER = /\b[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)*\b/g;

const PROTECTED_TERMS = /底模|显存|色板|光晕|蓝眼|引用|原图|白底|透明底|投影仪/gu;

export function stripSocial(text) {
  let rest = text.trim();
  while (rest) {
    const match = rest.match(SOCIAL);
    if (!match) return SOCIAL_END.test(rest) ? '' : rest;
    rest = rest.slice(match[0].length).replace(SOCIAL_SEPARATOR, '');
  }
  return rest;
}

export function topicWords(text) {
  const normalized = String(text || '').normalize('NFKC');
  const out = new Set([...normalized.matchAll(PROTECTED_TERMS)].map(([term]) => term));
  for (const [word] of normalized.matchAll(IDENTIFIER)) {
    const term = word.toLowerCase();
    if ((SPECIFIC_IDENTIFIER.test(word) || /^[a-z]{5,}$/.test(term))
        && !GENERIC_IDENTIFIER.has(term) && !ENGLISH_STOP.has(term) && !GENERAL_WORDS.has(term)) out.add(term);
    // Short uppercase product names such as QQ are also useful topic terms.
    if (/^[A-Z]{2,3}$/.test(word)) out.add(term);
  }
  let run = '';
  const flush = () => {
    if (run.length >= 2) out.add(run);
    run = '';
  };
  for (const { segment, isWordLike } of WORDS.segment(normalized.replace(IDENTIFIER, ' '))) {
    if (/^\p{Script=Han}$/u.test(segment) && !SINGLE_STOP.has(segment)) {
      if (run.length >= 3) flush();
      run += segment;
      continue;
    }
    flush();
    if (isWordLike && segment.length >= 2 && !GENERAL_WORDS.has(segment) && !FOLLOWUP_WORDS.has(segment)) out.add(segment);
  }
  flush();
  return out;
}

export function classifyCasual(query, original, hasHistory) {
  if (hasHistory && LOCAL_AGREEMENT.test(query.replace(/[\p{P}\s]+$/u, ''))) {
    return 'session_only_skip';
  }
  const clauses = original.split(CASUAL_SEPARATOR).map((part) => part.trim()).filter(Boolean);
  if (clauses.length && clauses.every((clause) => (
    CASUAL_STATEMENT.test(clause) || !stripSocial(clause) || CASUAL_STATEMENT.test(stripSocial(clause))
  ))) {
    return 'small_talk_skip';
  }
  return null;
}

export function stripCasualPrefix(query) {
  let rest = query;
  for (let match = rest.match(CASUAL_SEPARATOR); match; match = rest.match(CASUAL_SEPARATOR)) {
    if (!CASUAL_STATEMENT.test(rest.slice(0, match.index).trim())) break;
    rest = stripSocial(rest.slice(match.index + match[0].length));
  }
  return rest;
}

export function recallAnchors(text) {
  const anchors = new Map();
  for (const term of text.match(IDENTIFIER) || []) {
    const key = term.toLowerCase();
    if (term.length >= 3 && term.length <= 64 && (/[._\d-]|[a-z][A-Z]/.test(term)
        || /^[A-Z]{5,}$/.test(term)) && !GENERIC_IDENTIFIER.has(key) && !anchors.has(key)) {
      anchors.set(key, term);
    }
  }
  return [...anchors.values()]
    .sort((a, b) => Number(/[._-]/.test(b)) - Number(/[._-]/.test(a))).slice(0, 4);
}

export function focusContext(query, snippets) {
  const identifiers = recallAnchors([query, ...snippets].join(' '));
  if (!identifiers.length) return { query: [query, ...snippets].join(' ') };

  const existing = topicWords([query, ...identifiers].join(' '));
  const extra = [...topicWords(snippets.join(' '))].filter((term) => (
    term.length >= 2 && !existing.has(term)
  )).slice(0, 6);
  return { query: [query, ...identifiers, ...extra].join(' '), anchors: identifiers };
}

export function overlap(left, right) {
  let count = 0;
  for (const word of left) {
    if (right.has(word)) count += 1;
  }
  return count;
}
