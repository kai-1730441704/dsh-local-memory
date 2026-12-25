// Layer 2. Score and order candidates only after the Layer 1 vetoes.
import { zoneRejectionReason } from './lib/auth-gate.js';
export { allowsZoneEvidence, policyBlocksZone, suppressWorkRecall } from './lib/auth-gate.js';
import { ENGLISH_STOP } from './lib/conversation-rules.js';
import { topicWords } from './conversation.js';

const HAN = /\p{Script=Han}/u;
const ASCII_TERMS = /[a-z0-9]+(?:[._-][a-z0-9]+)*/g;
const ASCII_ENTITY_STOP = new Set([
  ...ENGLISH_STOP,
  'an', 'am', 'and', 'any', 'are', 'as', 'at', 'be', 'been', 'being', 'both', 'but', 'by',
  'can', 'did', 'do', 'does', 'doing', 'done', 'down', 'during', 'each', 'else', 'for', 'from',
  'had', 'has', 'have', 'having', 'he', 'her', 'here', 'hers', 'him', 'his', 'how', 'if', 'in',
  'into', 'is', 'it', 'its', 'just', 'me', 'might', 'more', 'most', 'must', 'my', 'no', 'nor',
  'not', 'now', 'of', 'off', 'ok', 'okay', 'on', 'once', 'only', 'or', 'our', 'out', 'over',
  'own', 'same', 'shall', 'she', 'so', 'some', 'such', 'than', 'that', 'the', 'their', 'them',
  'then', 'they', 'this', 'through', 'to', 'too', 'up', 'us', 'very', 'was', 'we', 'were',
  'what', 'when', 'where', 'who', 'whom', 'whose', 'why', 'will', 'with', 'without', 'yes',
  'you', 'your', 'hi', 'hey', 'vs',
]);
const EXACT_IDENTIFIER = /[._-]|\d/;
export const GENERIC_TITLE_TERMS = new Set(['消息', '规则', '记录', '要求', '属性', '格式', '问题', '错误', '设置', '配置']);
const LEGACY_SOURCE_QUESTION = /链接|网址|出处|来源|地址|(?:哪儿|哪里|在哪|哪个|哪一).{0,10}(?:找|看|下|站|文件)|(?:where|which)\b.{0,24}\b(?:find|download|site|file)|\b(?:url|link|source)\b/iu;
const SOURCE_QUESTION = new RegExp(
  `${LEGACY_SOURCE_QUESTION.source}|[这那]个?站|[那哪](?:个|里|儿)?.{0,6}(?:站|找|看|下|文件)`, 'iu',
);
const PARAMETER_QUESTION = /参数|尺寸|大小|数值|多少|分辨率|比例|版本|频率|端口|\b(?:parameter|size|ratio|version|port|frequency)\b/iu;
const URL = /https?:\/\/[^\s<>()[\]`"'，。；]+/giu;
const LOCATION = /(?:https?:\/\/[^\s<>()]+|(?<![\w.-])(?:[a-z\d-]+\.)+(?:com|org|net|edu|gov|io|ai|dev|app|co|jp|cn)(?![\w.-])|(?:[\w.-]+\/)+[\w.-]+\.[a-z\d]{1,8})/iu;
const PARAMETER = /(?:[\w.-]+\s*[:=]\s*[+-]?\d|#[a-f\d]{6}\b|\d+(?:\.\d+)?\s*(?:[×x]\s*\d+|%|px\b|ms\b|[kmgt]i?b\b))/iu;
export const NEEDS_LITERAL = /原文|整段|完整|参数|代码|命令|示例|\b(?:verbatim|full|snippet|code|command)\b/iu;
export const LITERAL_LOOKUP = /原话|原句|原词|逐字|一字不差|照抄|字面|姓名|人名|名字|哪(?:个|位)人|谁(?:说|写|提|的|[？?]|$)|(?:是|叫)谁|日期|时间点|具体时间|什么时候|几点|哪年|哪月|星期几|周几|多久|(?:哪|几)(?:一)?[天日月年号]|\d{4}[-/年.]\d{1,2}|\d{1,2}[月/]\d{1,2}|\b(?:exact(?:ly)?|quote|date|who(?:se)?)\b/iu;
const QUOTED_PHRASE = /“[^”\r\n]+”|‘[^’\r\n]+’|「[^」\r\n]+」|『[^』\r\n]+』|"[^"\r\n]+"|'[^'\r\n]+'/u;
const OVERVIEW_HEADING = /^(?:Overview|Introduction|Index|Catalog|TOC)\b|^(?:总纲|目录|简介)/iu;

export function allowsRrFastPass(question) {
  return !NEEDS_LITERAL.test(question) && !LITERAL_LOOKUP.test(question) && !QUOTED_PHRASE.test(question);
}

export function prefersFocusedCue(question) {
  return SOURCE_QUESTION.test(question) || PARAMETER_QUESTION.test(question) || !allowsRrFastPass(question);
}

export function selectAutoFocusedQuery(queryPlan, currentQuery) {
  if (!prefersFocusedCue(currentQuery)) return queryPlan?.focusedQuery || currentQuery;
  if (queryPlan?.focusedCue) return queryPlan.focusedCue;
  if (queryPlan?.mode === 'contextual' && Array.isArray(queryPlan.anchors) && queryPlan.anchors.length) {
    const existing = new Set(evidenceTerms(currentQuery));
    const extra = queryPlan.anchors.filter((anchor) => !existing.has(normalizeEvidence(anchor)));
    if (extra.length) return `${currentQuery} ${extra.join(' ')}`;
  }
  return currentQuery;
}

export function answersRequestedDetail(text, query, sourceFollowups = true) {
  const sourceQuestion = sourceFollowups ? SOURCE_QUESTION : LEGACY_SOURCE_QUESTION;
  return (sourceQuestion.test(query) && LOCATION.test(text))
    || (PARAMETER_QUESTION.test(query) && PARAMETER.test(text));
}

export function requestedLinks(text, query, sourceFollowups = true) {
  const sourceQuestion = sourceFollowups ? SOURCE_QUESTION : LEGACY_SOURCE_QUESTION;
  return sourceQuestion.test(query) ? [...new Set(text.match(URL) || [])] : [];
}

export const normalizeEvidence = (value) => String(value || '').normalize('NFKC').toLowerCase();

const quotes = /[“「『‘"'\x60]([^”」』’"'\x60\r\n]+)[”」』’"'\x60]/gu;
const literalText = text => normalizeEvidence(text.replace(/[①-⑳]/gu,' ')).replaceAll('\\','/');

function bounded(body, raw) {
  const key = normalizeEvidence(raw).trim().replaceAll('\\','/');
  if (!key) return false;
  const term = key.replace(/[.*+?^$()|[\]\\]/gu,'\\$&');
  if (/[^\x00-\x7f]/u.test(key)) {
    const left = /^[a-z0-9_]/u.test(key) ? '(?<![a-z0-9_])' : '';
    const right = /[a-z0-9_]$/u.test(key) ? '(?![a-z0-9_])' : '';
    return new RegExp(left+term+right,'u').test(body);
  }
  return new RegExp('(?<![a-z0-9_.-])'+term+'(?![a-z0-9_-]|[.][a-z0-9])','u').test(body);
}

function literalInBody(query, text) {
  const body = literalText(text);
  const phrases = [...query.matchAll(quotes)];
  if (phrases.length) return phrases.every(([,phrase]) => bounded(body,phrase));
  return (query.match(/[a-z0-9_]+(?:[.:/\\-][a-z0-9_]+)*/giu)||[])
    .some(t=>t.length>=2 && /[\d_./:\\-]|[a-z][A-Z]|[A-Z]{2}/u.test(t) && bounded(body,t));
}

// Legacy callers can grade public rows without an exposure policy.
const publicOnly = Object.freeze({ allowPrivateRecall: false });

export function gradeZoneOnly(items, state) {
  if (state === undefined) state = publicOnly;
  const admitted = [];
  const rejectedReasons = {};
  for (const item of items) {
    const reason = zoneRejectionReason(item, state);
    if (reason) rejectedReasons[reason] = (rejectedReasons[reason] || 0) + 1;
    else admitted.push({ ...item, tier: 'A' });
  }
  return { items: admitted, rejected: items.length - admitted.length, rejectedReasons };
}

export function evidenceTerms(query) {
  return [...topicWords(query)].filter((term) => term.length >= 2 && /\p{L}/u.test(term));
}

export function evidenceMatcher(text) {
  const normalized = normalizeEvidence(text);
  const ascii = new Set();
  for (const token of normalized.match(ASCII_TERMS) || []) {
    ascii.add(token);
    for (const part of token.split(/[._-]+/)) ascii.add(part);
  }
  return raw => {
    const term = normalizeEvidence(raw);
    if (!HAN.test(term)) return ascii.has(term);
    return /^[a-z0-9_]|[a-z0-9_]$/u.test(term) ? bounded(normalized,term) : normalized.includes(term);
  };
}

function independent(hits) {
  return hits.some((term, i) => hits.slice(i + 1).some((other) => (
    !term.includes(other) && !other.includes(term)
  )));
}

export function hasUnmatchedAsciiEntity(query, text, heading = '') {
  const tokens = String(query || '').normalize('NFKC').match(/[a-z0-9][a-z0-9._-]{1,}/giu);
  if (!tokens) return false;
  const haystack = literalText(`${heading || ''} ${text || ''}`);
  for (const raw of tokens) {
    const tok = normalizeEvidence(raw).replace(/[._-]+$/u, '');
    if (tok.length < 2 || ASCII_ENTITY_STOP.has(tok)) continue;
    if (!bounded(haystack, tok)) return true;
  }
  return false;
}

// Cross-language corroboration must occur in the body, independent of rank or source.
export function corroborates(text, query, parts = {}, heading = '') {
  const p = parts || {};
  const matches = evidenceMatcher(text);
  if (evidenceTerms(query).some(t => !GENERIC_TITLE_TERMS.has(t) && matches(t))) return true;
  if (p.rr >= 0.72 && p.cos >= 0.68) return true;
  const crossLang = p.cross_lingual ?? (HAN.test(String(query || '')) && !HAN.test(String(text || '')));
  if (!crossLang) return false;
  const leafHeading = String(heading || '').split(/\s+>\s+/u).at(-1).trim();
  const cos = p.cos ?? 0;
  return !hasUnmatchedAsciiEntity(query, text, heading)
    && !p.digit_conflict
    && !OVERVIEW_HEADING.test(leafHeading)
    && (p.raw_cos == null || (cos - p.raw_cos) <= 0.12 + 1e-9)
    && p.rr >= 0.85
    && cos >= 0.60
    && (p.raw_cos == null || p.raw_cos >= 0.60);
}

// A shared task verb is not evidence about a newly supplied subject. In a
// contextual question seek support for the premise before the request, too.
function taskSubject(query) {
  if (/还记得|上次|之前|当时|原来|以前|回忆|说过|约定/u.test(query)) return '';
  const target = query.match(/^(?:请|帮我|请帮我|能否)?(?:为(?!什么)|给)(.{2,32}?)(?:设计|制作|编写|写|创作|画|编一)/u)
    || query.match(/(?:怎么|如何)(?:画|绘制|制作|编写|创作)(.{2,32})/u);
  if (target) return target[1].replace(/[。？！?!]+$/u,'').split('的').at(-1);
  return query.match(/^(.{4,40}?)[，,。]\s*(?:我|我们)?(?:应?该|要|能)(?:怎么|如何)/u)?.[1] || '';
}

// Short Chinese paraphrases can share content characters without sharing
// entire segmented words. Require an independent answer form in that case.
function structuredSupport(text, title, query, rank, parts, pool) {
  if (!parts?.c1 || rank !== 1 || parts.cos < .45 || parts.rr < .45) return false;
  const content = query.replace(/(?:什么时候|为什么|怎么样|哪一个|之前|以前|当时|这[个套次]|那[个套次]|什么|多少|怎么|哪里|记得|我们)/gu,'')
    .replace(/[我你他她它的了呢吗是有在和就也都过给到把去用说做还要这那会很能不来]/gu,'');
  const common = new Set([...content].filter(ch => HAN.test(ch) && (title+text).includes(ch)));
  if (common.size >= 2 && PARAMETER_QUESTION.test(query)
      && /(?:[<>≥≤=×]\s*\d|\d+(?:\.\d+)?\s*[%％])/u.test(text)) return true;
  const rrEv = pool ?? parts.rr_evidence;
  return common.size > 0 && parts.rr - (rrEv?.best_other_source ?? 0) >= .12
    && /[我你]/u.test(query) && /[说讲叫称]|比喻|形容/u.test(query)
    && /[「“『][^」”』]{4,}[」”』]/u.test(text);
}

function resolveRrEvidence(item) {
  const partsEv = item?.parts?.rr_evidence;
  const topEv = item?.rr_evidence;
  if (partsEv && typeof partsEv === 'object') {
    if (topEv && typeof topEv === 'object' && topEv !== partsEv) {
      return { ...partsEv, ...topEv };
    }
    return partsEv;
  }
  return topEv && typeof topEv === 'object' ? topEv : undefined;
}

const ASCII_ACTOR_NAME = /^[A-Za-z0-9_ -]+$/u;

export function stripActorMentions(text, actors = []) {
  let out = String(text ?? '');
  for (const raw of actors) {
    const actor = String(raw ?? '').trim();
    if (!actor) continue;
    const escaped = actor.replace(/[.*+?^$()|[\]\\]/gu, '\\$&');
    const re = ASCII_ACTOR_NAME.test(actor)
      ? new RegExp(`(?<![A-Za-z0-9_])${escaped}(?:'s|’s)?(?![A-Za-z0-9_])`, 'giu')
      : new RegExp(escaped, 'gu');
    out = out.replace(re, ' ');
  }
  return out;
}

function buildQueriedActorFilter(rrEv) {
  const list = Array.isArray(rrEv?.queried_actors) ? rrEv.queried_actors : [];
  if (!list.length) return null;
  const rawActors = list.map((name) => normalizeEvidence(name).replace(/['’]s$/u, '').trim()).filter(Boolean);
  if (!rawActors.length) return null;
  const actorSet = new Set();
  for (const actor of rawActors) {
    actorSet.add(actor);
    for (const part of actor.split(/[\s._-]+/u)) {
      if (part.length >= 2) actorSet.add(part);
    }
  }
  const isActorTerm = (term) => {
    const norm = normalizeEvidence(term).replace(/['’]s$/u, '').trim();
    if (!norm) return false;
    if (actorSet.has(norm)) return true;
    return HAN.test(norm) && rawActors.some((actor) => HAN.test(actor) && actor.includes(norm));
  };
  return { rawActors, isActorTerm };
}

// Rank only already admitted, comparable answers. Count covered query
// positions once, even if many overlapping bigrams occur in the passage.
function preferAnswerCoverage(items, question) {
  if (items.length < 2 || items.some(x => !x.parts?.c1 || !resolveRrEvidence(x)
      || x.superseded || x.kind === 'correction')) return;
  const query = normalizeEvidence(question);
  const identifiers = (question.match(/[a-z0-9_]+(?:[.:/\\-][a-z0-9_]+)*/giu) || [])
    .filter(t => t.length >= 2 && /[\d_./:\\-]|[a-z][A-Z]|[A-Z]{2}/u.test(t));
  const pairs = [...query.matchAll(/(?=([\p{Script=Han}]{2}))/gu)]
    .filter(([,p]) => !/^(?:怎么|什么|多少|为什|哪个|我们|之前|现在|可以|没有|这个|那个|还是|时候|记得|一下|的是|不是|如何|是否|应该|问题|到底)$/u.test(p));
  const coverage = item => {
    const body = normalizeEvidence(item.text);
    const positions = new Set();
    for (const m of pairs) if (body.includes(m[1])) {
      positions.add(m.index);
      positions.add(m.index+1);
    }
    return positions.size + identifiers.reduce((n,t) => n+(literalInBody(t,item.text) ? t.length : 0),0);
  };
  for (const tier of ['A','B']) {
    const peers = items.filter(x => x.tier === tier);
    if (peers.length < 2 || identifiers.map(normalizeEvidence).some(evidenceMatcher(peers[0].text))) continue;
    const best = Math.max(...peers.map(x=>x.parts.rr));
    const slots = items.flatMap((x,i) => x.tier === tier && best - x.parts.rr <= .12 ? [i] : []);
    const ordered = slots.map(i=>items[i]).toSorted((a,b)=>coverage(b)-coverage(a));
    slots.forEach((slot,i)=>{items[slot]=ordered[i];});
  }
}

export function gradeRecallItems(items, query, currentQuery = query, options = {}) {
  if (items.length === 0) return { items: [], rejected: 0, rejectedReasons: {} };
  const { intent = 0, anchors = [], casual = false, indexOnly = false } = options;
  const quoted = [...currentQuery.matchAll(quotes)].map(m => m[1]);
  // A question can join an identifier to Chinese prose on either side.
  const identifiers = [...normalizeEvidence(currentQuery).matchAll(
    /(?=(\p{Script=Han}[a-z0-9_]+|(?<![a-z0-9_])[a-z0-9_]+\p{Script=Han}))/gu
  )].map(m => m[1]);
  const current = evidenceTerms(currentQuery);
  const terms = evidenceTerms(query);
  const exact = [...new Set([...anchors.map(normalizeEvidence), ...terms.filter(term => EXACT_IDENTIFIER.test(term))])];
  const admitted = [];
  const rejectedReasons = {};
  const subject = taskSubject(currentQuery);
  let bCount = 0;
  for (const item of items) {
    const state = options.exposure === undefined ? publicOnly : options.exposure;
    const reason = zoneRejectionReason(item, state);
    if (reason) {
      rejectedReasons[reason] = (rejectedReasons[reason] || 0) + 1;
      continue;
    }
    const text = String(item.text || '');
    const boundaryText = literalText(text);
    if (quoted.some(term => !bounded(boundaryText,term))
        || identifiers.some(term => boundaryText.includes(term) && !bounded(boundaryText,term))) {
      rejectedReasons.literal_mismatch = (rejectedReasons.literal_mismatch || 0) + 1;
      continue;
    }
    if (!options.activeLookup && item.parts?.actor_mismatch === true) {
      rejectedReasons.actor_mismatch = (rejectedReasons.actor_mismatch || 0) + 1;
      continue;
    }
    const pool = resolveRrEvidence(item);
    if (!options.activeLookup && pool?.veto_dominated === true) {
      rejectedReasons.veto_dominated = (rejectedReasons.veto_dominated || 0) + 1;
      continue;
    }
    const fullHeading = item.heading_full || item.heading || item.subject || '';
    if ((options.selfInitiated || options.autonomous) && !corroborates(text, currentQuery, item.parts, fullHeading)) {
      rejectedReasons.unsupported = (rejectedReasons.unsupported || 0) + 1;
      continue;
    }
    const rank = item.retrieval_rank ?? item.rank ?? Infinity;
    const matches = evidenceMatcher(text);
    const hits = terms.filter(matches);
    const supports = current.some(matches);
    const crossLanguage = current.every((term) => HAN.test(term)) && !HAN.test(text);
    const currentSupport = supports ? 'yes' : !current.length || crossLanguage ? 'unknown' : 'no';
    const strong = exact.some(matches);
    const cos = item.parts?.cos ?? 0;
    const lexical = (item.parts?.fts ?? 0) >= 0.35;
    const focused = item.context_focused || item.routes?.includes('context_focus');
    const grounded = (lexical || focused) && hits.length > 0;
    // A cold result may have just returned to the live index without a vector.
    // Accept an explicit lookup that matches the whole title and the body.
    const exactLookup = options.activeLookup && lexical && supports
      && normalizeEvidence(currentQuery).trim() === normalizeEvidence(item.subject || item.heading || '').trim();
    const multiple = independent(hits);
    const titleMatches = evidenceMatcher(item.subject || item.heading);
    const titled = item.routes?.includes('title') && current.some(titleMatches);
    const supportedTitle = rank <= 3 && lexical && cos >= 0.45 && multiple
      && (supports || (intent >= 3 && currentSupport === 'unknown'))
      && independent(terms.filter(titleMatches))
      && hits.some((term) => (HAN.test(term) || EXACT_IDENTIFIER.test(term))
        && !GENERIC_TITLE_TERMS.has(term) && titleMatches(term));
    const detailAnswer = (supports || strong || terms.some(titleMatches))
      && answersRequestedDetail(text, currentQuery);
    const correction = item.kind === 'correction' && rank <= 3 && ((supports && multiple) || (strong && grounded));
    const hasVector = Number.isFinite(cos) && cos > 0;
    const rr = item.parts?.rr ?? 0;
    const premiseFlags = !options.activeLookup && Array.isArray(pool?.premise_flags) ? pool.premise_flags : [];
    const hardPremiseConflict = premiseFlags.some((flag) => (
      flag === 'temporal_conflict' || flag === 'digit_conflict' || flag === 'unmatched_proper_entity'
    ));
    const polarityConflict = premiseFlags.includes('polarity_conflict');
    const highStakesPremiseExempt = item.kind === 'correction'
      || item.kind === 'boundary'
      || item.parts?.literal === true;
    if (hardPremiseConflict && rr < 0.72 && !highStakesPremiseExempt) {
      rejectedReasons.premise_conflict = (rejectedReasons.premise_conflict || 0) + 1;
      continue;
    }
    const heading = String(fullHeading).split(/\s+>\s+/u).at(-1).trim();
    const vetoedCount = pool?.vetoed_count ?? 0;
    const vetoedBestRr = pool?.vetoed_best_rr ?? 0;
    const lowPredCov = typeof pool?.predicate_cov === 'number'
      && Number.isFinite(pool.predicate_cov)
      && pool.predicate_cov < 0.45;
    const suppressTierC = !options.activeLookup && (
      vetoedBestRr >= 0.50
      || (lowPredCov && !(vetoedCount === 0 && rr >= 0.72 && cos >= 0.68))
      || (polarityConflict && rr < 0.65)
    );
    // NFKC can glue circled list numbers to a numeric identifier.
    if (subject && pool && item.parts?.c1 && !bounded(boundaryText,subject)
        && !evidenceTerms(subject).some(t => !GENERIC_TITLE_TERMS.has(t) && t.length >= 3 && matches(t))) {
      rejectedReasons.subject_mismatch = (rejectedReasons.subject_mismatch || 0) + 1;
      continue;
    }
    const numeric = currentQuery.match(/(?<![\w.-])\d{2,}(?:\.\d+)?(?![\w.-])/gu) || [];
    const useActorFilter = !options.activeLookup
      && (vetoedCount > 0 || vetoedBestRr >= 0.50 || (rr < 0.72 && lowPredCov));
    const actorFilter = useActorFilter ? buildQueriedActorFilter(pool) : null;
    const topicCurrent = actorFilter ? current.filter((t) => !actorFilter.isActorTerm(t)) : current;
    const topicExact = actorFilter ? exact.filter((t) => !actorFilter.isActorTerm(t)) : exact;
    const topicHits = actorFilter ? hits.filter((t) => !actorFilter.isActorTerm(t)) : hits;
    const topicSupports = actorFilter ? topicCurrent.some(matches) : supports;
    const topicStrong = actorFilter ? topicExact.some(matches) : strong;
    const topicMultiple = actorFilter ? independent(topicHits) : multiple;
    const topicTitled = actorFilter ? (item.routes?.includes('title') && topicCurrent.some(titleMatches)) : titled;
    const topicQuoted = actorFilter ? quoted.filter((term) => !actorFilter.isActorTerm(term)) : quoted;
    const numericMatch = numeric.some(s=>new RegExp('(?<![a-z0-9_.-])'+s.replace('.','[.]')+'(?![a-z0-9_-]|[.]\\d)','u').test(boundaryText));
    const explicitTopic = pool && (quoted.some(term=>bounded(boundaryText,term)) || numericMatch);
    const topicExplicit = pool && (topicQuoted.some(term=>bounded(boundaryText,term)) || numericMatch);
    const topicQuery = actorFilter
      ? stripActorMentions(currentQuery, actorFilter.rawActors)
      : currentQuery;
    const pairSupport = pool && [...normalizeEvidence(currentQuery).matchAll(/(?=([\p{Script=Han}]{2}))/gu)]
      .some(([,p])=>!GENERIC_TITLE_TERMS.has(p) && !(actorFilter && actorFilter.isActorTerm(p)) &&
        !/什么|怎么|多少|哪个|那[个天]|这个|之前|我们|的是|记得|现在|时候|可以|没有|不是|为什么|什么|那个|一下|说的|为什|么样|还是|怎么|好的|就是|觉得|这样|那样/u.test(p)
        && matches(p) && (rr >= .55 || lexical || titleMatches(p)));
    const topic = topicExplicit || pairSupport || (pool && structuredSupport(text,item.heading_full || '',topicQuery,rank,item.parts,pool))
      || topicCurrent.some(t => !GENERIC_TITLE_TERMS.has(t) && (matches(t) || titleMatches(t)))
      || topicStrong || (topicMultiple && topicSupports) || (topicTitled && lexical);
    const corroborated = corroborates(text, currentQuery, item.parts, fullHeading)
      || (lexical && cos >= .55 && hits.length > 0);
    const legacyLookup = !pool && options.activeLookup && rank <= 2 && rr >= .65
      && allowsRrFastPass(currentQuery) && corroborated;
    const rrMarginPass = rr - pool?.best_other_source >= .12 - Number.EPSILON
      || (Number.isFinite(pool?.margin_over_other_source)
        && pool.margin_over_other_source >= 1.2
        && !hasUnmatchedAsciiEntity(currentQuery, text, fullHeading)
        && !item.parts?.digit_conflict);
    const premiseBlocksFastPass = (hardPremiseConflict && rr < 0.85) || (polarityConflict && rr < 0.65);
    const rrFastPass = !indexOnly && !item.homonym_only && !premiseBlocksFastPass && (legacyLookup || !!pool && (
      (rr >= .65 && topic) || (rr >= .78 && rrMarginPass
      && !pool.has_pending_correction && corroborated && !OVERVIEW_HEADING.test(heading))));
    const degraded = ['L2','L3'].includes(item.parts?.level);
    const verifiedLiteral = item.parts?.c1 && item.parts.literal === true && rr >= .13
      && (pool?.margin == null || pool.margin >= -2.0)
      && item.fts_rank>=1 && item.fts_rank<=3 && literalInBody(query,text);
    let tier;
    if (pool) {
      const asking = intent >= 3 || /多[少高长大远重宽久]|哪[个里些儿种类组位条项一几]|几[个次条种组项份张天年月点分秒]|怎么|为什么|如何|什么|谁|干嘛|是否|还是|(\p{Script=Han})[不没]\1|能否|确认|[吗呢？?]$|\b(?:what|where|when|why|who|how|which|confirm)\b/iu.test(currentQuery.trim());
      // A volunteered statement can share a verb, pronoun or name fragment
      // with a different memory. Seek a second signal before showing it.
      if (item.parts?.c1 && !asking && !explicitTopic && !verifiedLiteral && !correction
          && !(cos >= .65 && supports) && !(multiple && hits.some(t=>t.length>=3))) {
        rejectedReasons.weak_statement = (rejectedReasons.weak_statement || 0) + 1;
        continue;
      }
      if (!indexOnly && (rrFastPass || verifiedLiteral || (rr >= .45 && (exactLookup || correction)))) {
        tier = 'A';
      } else if (!indexOnly && !casual && bCount < 4 && !item.homonym_only && rr >= .45 && topic && asking) {
        tier = 'B';
        bCount += 1;
      } else if (!casual && !suppressTierC && intent >= 3 && rr >= .45 && rank <= 3 && (item.subject || item.heading || item.source)) {
        tier = 'C';
      }
    } else if (rrFastPass || (!indexOnly && item.parts?.c1 && degraded) || (!indexOnly && (casual
      ? cos >= 0.70 && supports && multiple
      : (cos >= 0.70 && (supports || multiple))
        || (cos >= 0.50 && supports && hits.length > 0)
        || (rank <= 2 && cos >= 0.53 && multiple && crossLanguage)
        || (rank <= 3 && cos >= 0.43 && detailAnswer)
        || (rank <= 3 && cos >= 0.64 && titled && (item.parts?.title ?? 0) >= 2)
        || exactLookup
        || supportedTitle
        || correction
        || (rank <= 3 && item.routes?.includes('linked_section'))
        || (strong && (cos >= 0.45 || (rank <= 2 && grounded)))
        || (!hasVector && multiple && (supports || currentSupport === 'unknown'))))) {
      tier = 'A';
    } else if (!indexOnly && !casual && bCount < 4 && intent >= 3
      && ((rank <= 2 && cos >= 0.50 && (lexical || focused || multiple))
        || (rank <= 4 && cos >= 0.55 && (item.parts?.title ?? 0) >= 2 && item.routes?.includes('title'))
        || (currentSupport === 'unknown' && hits.length > 0 && cos >= 0.54 && rank <= 6)
        || (rank <= 2 && grounded && multiple && !hasVector))) {
      tier = 'B';
      bCount += 1;
    } else if (!casual && !suppressTierC && intent >= 3 && rank <= 3 && cos >= 0.45 && (item.subject || item.heading || item.source)) {
      tier = 'C';
    }
    if (tier) {
      admitted.push({ ...item, tier, currentSupport, ...(rrFastPass ? { rrFastPass: true } : {}) });
    } else {
      const reason = !text ? 'empty_body' : !hasVector ? 'insufficient_lexical_support'
        : currentSupport === 'no' ? 'current_topic_unsupported' : 'insufficient_corroboration';
      rejectedReasons[reason] = (rejectedReasons[reason] || 0) + 1;
    }
  }
  if (!options.activeLookup) preferAnswerCoverage(admitted, currentQuery);
  return { items: admitted, rejected: items.length - admitted.length, rejectedReasons };
}
