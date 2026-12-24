import { contextualMatcher } from '../conversation.js';
import { GENERIC_TITLE_TERMS, evidenceTerms, normalizeEvidence } from '../evidence.js';
import { SINGLE_STOP } from './conversation-rules.js';

export const DEFAULT_INJECT_BUDGET_RATIO = 0.45;

export function hasStrongHit(query, item) {
  // Only veto lexical coincidences. Semantic, linked and explicitly selected
  // evidence still has to pass the normal evidence and disclosure gates.
  if ((item.parts?.cos ?? item.cos) > 0 || (item.parts?.rr ?? item.rr) > 0
      || item.parts?.literal || item.context_focused || item.kind === 'correction'
      || item.routes?.some(route => !['fts','title','lexical'].includes(route))) return true;
  const q = normalizeEvidence(query);
  if (!/\p{Script=Han}/u.test(q)) return true;
  const body = normalizeEvidence([item.subject, item.heading_full, item.heading, item.text].join('\n'));
  for (const term of tokenizeForHotScore(q)) if (body.includes(term)) return true;
  const shared = new Set();
  for (const ch of q) {
    if (/\p{Script=Han}/u.test(ch) && !SINGLE_STOP.has(ch) && !/[我你它是啊吧呢哦嗯哈]/u.test(ch)
        && body.includes(ch)) shared.add(ch);
    if (shared.size >= 2) return true;
  }
  return false;
}

// Apply only to the graded, ordered tail. Missing or non-monotone scores
// cannot establish a cliff, and a later strong result must survive.
export function selectInjectionItems(items, ratio = DEFAULT_INJECT_BUDGET_RATIO, recentIds, {
  intentScore = 0, correcting = false,
} = {}) {
  const bypassCooldown = correcting || intentScore >= 3;
  const score = item => item.score ?? item.parts?.rr;
  const top = items.length && score(items[0]);
  const seen = new Set();
  let cliff = false;
  return items.filter((item, i) => {
    const key = item.id ?? item.chunk_id;
    if (key != null && seen.has(key)) return false;
    if (key != null) seen.add(key);
    const cooled = !bypassCooldown && item.kind !== 'correction' && recentIds?.has(item.mem_id);
    if (i < 2 || item.kind === 'correction'
        || item.routes?.includes('linked_section') || item.parts?.literal || item.rrFastPass) return !cooled;
    const value = score(item), previous = score(items[i-1]);
    const weak = ratio > 0 && ratio <= 1 && Number.isFinite(top) && top >= 0.75
      && Number.isFinite(value) && value >= 0 && value < top * ratio;
    cliff = weak && Number.isFinite(previous) && value <= previous && (cliff || value < previous * 0.7);
    return !cliff && !cooled;
  });
}

export function tokenizeForHotScore(query) {
  const tokens = new Set();
  const q = String(query || '').trim().toLowerCase();
  if (!q) return tokens;

  const asciiMatches = q.match(/[a-z0-9][a-z0-9._-]{1,}/g) || [];
  for (const t of asciiMatches) tokens.add(t);

  const cjkRuns = q.match(/[\u4e00-\u9fa5]{2,}/g) || [];
  for (const run of cjkRuns) {
    tokens.add(run);
    for (let i = 0; i < run.length - 1; i += 1) {
      tokens.add(run.slice(i, i + 2));
    }
  }
  return tokens;
}

export function scoreHotSection(sectionText, tokens) {
  if (!sectionText || tokens.size === 0) return 0;
  const lower = sectionText.toLowerCase();
  let score = 0;
  for (const tok of tokens) {
    if (lower.includes(tok)) {
      score += tok.length >= 4 ? 2 : 1;
    }
  }
  return score;
}

export function siblingEntries(value) {
  if (!value) return [];
  if (Array.isArray(value)) return value.map((entry) => (
    typeof entry === 'string' ? { text: entry } : entry
  )).filter(Boolean);
  if (typeof value === 'string') return [{ text: value }];
  return [value.prev, value.next, value.summary].filter(Boolean).map((text) => ({ text }));
}

export function withProvenance(item, text) {
  const body = String(text ?? '');
  if (!body) return body;
  const tag = item?.provenance === 'hypothetical' ? '[假设] '
    : item?.provenance === 'quoted' ? '[引用] ' : '';
  return tag && !body.startsWith(tag) ? tag + body : body;
}

export const RULE_TITLE = /整串照抄|硬规则|勿|禁止|必须|不得|不要|不可|\b(?:must|never|required|forbidden)\b/iu;
export const POLICY_QUESTION = /可以|能否|能.{0,12}[吗么？?]|允许|必须|规[则矩定]|\b(?:may|can|allowed|must|policy)\b/iu;
export const SUPPLEMENT_HINT = '若上述片段未直接给出本轮所需细节，再调用 dsh_memory_search 补查；若已有答案请直接作答。角色扮演或故事中，若用户问起上文未明确交代的过往对白、事件或态度，勿仅凭提示词编造。请先静默补查一次，再以角色身份作答，台词中不要提及检索或记忆工具。';

export function correctionOrdering(items, { anchors, currentTerms }, evidenceGated) {
  const topic = (item) => `${item.subject || ''}\n${item.heading_full || item.heading || ''}`;
  const priority = new Set(items.filter((item) => item.kind === 'correction' && item.tier === 'A'
    && (evidenceGated || ((item.retrieval_rank ?? item.rank) <= 3 && item.parts?.cos >= 0.60))));
  const anchored = anchors.map(normalizeEvidence);
  const coreTopics = [...priority].map((item) => {
    const title = contextualMatcher(topic(item));
    const matches = contextualMatcher(`${topic(item)}\n${item.text}`);
    return [...new Set([...anchored, ...currentTerms, ...evidenceTerms(topic(item))])]
      .filter((term) => !GENERIC_TITLE_TERMS.has(term) && matches(term))
      .map((term) => ({ term, inTitle: title(term), strong: anchored.includes(term)
        || /[._-]|^\p{Script=Han}{3,}$|^[a-z]{6,}$/u.test(term) }));
  });
  const updated = new Set(items.filter((item) => {
    if (!coreTopics.length || item.kind === 'correction' || item.kind === 'hot'
        || /^runtime[/\\]/u.test(item.source || '')) return false;
    const title = contextualMatcher(topic(item));
    const matches = contextualMatcher(`${item.source || ''}\n${topic(item)}\n${item.text}`);
    return coreTopics.some((terms) => {
      const shared = terms.filter(({ term }) => matches(term));
      return shared.some(({ term, inTitle, strong }, i) => strong || (inTitle && title(term) && currentTerms.includes(term))
        || shared.slice(i + 1).some(({ term: other }) => !term.includes(other) && !other.includes(term)));
    });
  }));
  const tier = { A: 0, B: 1, C: 2 };
  const order = (item) => priority.has(item) ? -1 : tier[item.tier] + (updated.has(item) ? 3 : 0);
  return { ordered: items.toSorted((a, b) => order(a) - order(b)), priority, updated };
}
