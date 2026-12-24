import { readFileSync, statSync } from 'node:fs';

const MAX_CONTEXTUAL_TERMS = 3;
const ENGLISH_CONTEXTUAL_TERM = /^[a-z][a-z0-9]*(?:[ ._/-][a-z0-9]+)*$/iu;
let aliasStamp;
let contextualAliases = [];

function loadContextualAliases(aliasesPath = process.env.DSH_MEM_ALIASES_PATH) {
  const file = typeof aliasesPath === 'string' && aliasesPath.trim()
    ? aliasesPath.trim()
    : (typeof process.env.DSH_MEM_ALIASES_PATH === 'string' && process.env.DSH_MEM_ALIASES_PATH.trim()
      ? process.env.DSH_MEM_ALIASES_PATH.trim()
      : '');
  if (!file) return [];
  try {
    const { mtimeMs, size } = statSync(file);
    const stamp = `${file}:${mtimeMs}:${size}`;
    if (stamp !== aliasStamp) {
      const data = size <= 65536 ? JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/u, '')) : {};
      contextualAliases = Object.entries(data?.$contextual || {})
        .filter(([, values]) => Array.isArray(values))
        .map(([key, values]) => [key.normalize('NFKC').toLowerCase(), values.filter((value) => (
          typeof value === 'string' && value.length >= 2 && value.length <= 64
        ))])
        .filter(([key]) => key.length >= 2 && key.length <= 32)
        .sort(([a], [b]) => b.length - a.length);
      aliasStamp = stamp;
    }
    return contextualAliases;
  } catch {
    return [];
  }
}

export function contextualMatcher(text) {
  const normalized = String(text || '').normalize('NFKC').toLowerCase().replace(/\\/gu, '/');
  return (term) => {
    const value = term.normalize('NFKC').toLowerCase();
    if (!ENGLISH_CONTEXTUAL_TERM.test(value)) return normalized.includes(value);
    const phrase = value.split(/[ _-]+/u).map((part) => part.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&'))
      .join('[ _-]+');
    return new RegExp(`(?<![a-z0-9])${phrase}(?![a-z0-9])`, 'u').test(normalized);
  };
}

export function contextualTermsFor(query, aliasesPath) {
  const normalized = query.normalize('NFKC').toLowerCase();
  const withoutAspect = normalized.replace(/(?:了|过|着)(?=\p{Script=Han})/gu, '');
  const picked = [];
  for (const [key, values] of loadContextualAliases(aliasesPath)) {
    if (picked.some(([longer]) => longer.includes(key))) continue;
    if (normalized.includes(key) || withoutAspect.includes(key)) picked.push([key, values]);
    if (picked.length === MAX_CONTEXTUAL_TERMS) break;
  }
  const terms = new Map();
  const ordered = [...picked.map(([, values]) => values[0]), ...picked.flatMap(([, values]) => values.slice(1))];
  for (const value of ordered) {
    if (!value) continue;
    const key = value.normalize('NFKC').toLowerCase();
    if (!terms.has(key)) terms.set(key, value);
    if (terms.size === MAX_CONTEXTUAL_TERMS) break;
  }
  return [...terms.values()];
}

export function withSpecificTerms(query, anchors = [], focused = true, aliasesPath) {
  const contextualTerms = contextualTermsFor(query, aliasesPath);
  return { query, focusedQuery: query, anchors: anchors.slice(0, 4), contextualTerms };
}
