import { estimateTokens as qwenTokens } from './qwen-tokens.js';
import { modeHeader } from './experiments.js';
import { recallAnchors } from '../conversation.js';
import {
  NEEDS_LITERAL, allowsRrFastPass, answersRequestedDetail, evidenceMatcher, evidenceTerms,
  normalizeEvidence, requestedLinks,
} from '../evidence.js';
import { EXCERPT, focusWindow, answerWindow } from '../window.js';
import {
  POLICY_QUESTION, RULE_TITLE, SUPPLEMENT_HINT, correctionOrdering, siblingEntries, selectInjectionItems,
  withProvenance,
} from './hot-ranking.js';
import ownerCalendar from './_contracts/owner-date.json' with { type: 'json' };
import { extractPhotoTags, stripSpeakerPrefix } from './_shared/markers.js';
import { ownerDate } from './_shared/owner-date.js';
import { COMPACT_ITEM_MAX_CHARS, NON_COMPACT_ITEM_MAX_CHARS, SIBLING_MAX_CHARS } from './limits.js';
import { TIME_POLICY } from './policy-tuning.js';

// A lookahead also splits overlapping openers in runs of three or more braces.
export function guardContextText(text) {
  return String(text ?? '').replace(/\{(?=\{)/gu, '{ ');
}

const estimateTokens = text => qwenTokens(guardContextText(text));

const SHORT_MONTHS = Object.freeze([
  'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
]);

const PROVENANCE_CODES = Object.freeze({
  d: 'd', direct: 'd',
  q: 'q', quoted: 'q',
  h: 'h', hypothetical: 'h',
  i: 'i', inferred: 'i',
});

export function formatShortDate(ts, zone) {
  if (ts == null || ts === '' || (typeof ts === 'number' && (!Number.isFinite(ts) || ts <= 0))) return '';
  const day = ownerDate(ts, zone);
  const match = day && /^(\d{4})-(\d{2})-(\d{2})$/u.exec(day);
  if (!match) return '';
  const month = SHORT_MONTHS[Number(match[2]) - 1];
  return month ? `${match[1].slice(2)}${month}${Number(match[3])}` : '';
}

export function normalizeProvenanceCode(value) {
  if (typeof value !== 'string') return '';
  return PROVENANCE_CODES[value.trim().toLowerCase()] || '';
}

function sanitizeSpeaker(value) {
  if (typeof value !== 'string') return '';
  return value.replace(/[\r\n|\[\]]+/gu, ' ').replace(/\s+/gu, ' ').trim().slice(0, 24);
}

export function formatAttributionStamp(item, { includeTier = false, zone } = {}) {
  if (!item || typeof item !== 'object') return '';
  const date = formatShortDate(item.observed_at, zone);
  const actor = sanitizeSpeaker(item.speaker);
  const prov = normalizeProvenanceCode(item.provenance);
  if (!date && !actor && !prov) return '';
  const tier = includeTier && typeof item.tier === 'string' && item.tier.trim() ? item.tier.trim() : '';
  return `[${[date, actor, prov, tier].filter(Boolean).join('|')}]`;
}

const numericStamp = new RegExp(ownerCalendar.numeric, 'u');

function toEpochMs(raw) {
  if (raw == null || raw === '') return null;
  if (raw instanceof Date) {
    const t = raw.getTime();
    return Number.isFinite(t) ? t : null;
  }
  if (typeof raw === 'number' || (typeof raw === 'string' && numericStamp.test(raw.trim()))) {
    const n = Number(raw);
    if (!Number.isFinite(n) || n <= 0) return null;
    return n > ownerCalendar.msThreshold ? n : n * 1000;
  }
  if (typeof raw === 'string') {
    const s = raw.trim();
    if (!s) return null;
    const parsed = Date.parse(s);
    if (Number.isFinite(parsed)) return parsed;
    const day = ownerDate(s);
    return day ? Date.parse(`${day}T00:00:00Z`) : null;
  }
  return null;
}

export function itemTimestampMs(item) {
  return toEpochMs(item?.observed_at) ?? toEpochMs(item?.said_at);
}

function formatResolvedShort(value, zone) {
  if (value == null || value === '') return '';
  if (typeof value === 'object') {
    const raw = value.anchor ?? value.date ?? value.iso ?? value.resolved ?? value.value ?? value.min ?? value.start;
    return formatResolvedShort(raw, zone);
  }
  const fromOwner = formatShortDate(value, zone);
  if (fromOwner) return fromOwner;
  if (typeof value === 'string') {
    const s = value.trim();
    const ym = /^(\d{4})-(\d{2})$/u.exec(s);
    if (ym) {
      const month = SHORT_MONTHS[Number(ym[2]) - 1];
      return month ? `${ym[1].slice(2)}${month}` : '';
    }
    if (/^\d{2}(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{1,2}$/u.test(s)) return s;
  }
  return '';
}

function formatResolvedDatesTag(resolvedDates, zone) {
  if (resolvedDates == null) return '';
  const rawList = Array.isArray(resolvedDates) ? resolvedDates : [resolvedDates];
  const unique = [];
  for (const entry of rawList) {
    const short = formatResolvedShort(entry, zone);
    if (short && !unique.includes(short)) unique.push(short);
    if (unique.length >= 2) break;
  }
  return unique.length ? `[≈${unique.join(',')}]` : '';
}

function clippedPhotoTag(origText, renderedLine) {
  const found = extractPhotoTags(origText);
  if (!found.length) return '';
  const tag = found.at(-1).replace(/\s+/gu, ' ').trim();
  if (!tag || renderedLine.toLowerCase().includes(tag.toLowerCase())) return '';
  const chars = [...tag];
  return chars.length > 120 ? `${chars.slice(0, 118).join('').trimEnd()}…]` : tag;
}

function extractPrevTurn(item) {
  if (!item || typeof item !== 'object') return null;
  let raw = null;
  if (item.prev_turn != null) {
    raw = typeof item.prev_turn === 'string' ? { text: item.prev_turn } : item.prev_turn;
  } else if (Array.isArray(item.sibling_context)) {
    raw = item.sibling_context.find((entry) => (
      entry && typeof entry === 'object' && !entry.continuity
      && (entry.role === 'prev' || entry.relation === 'prev' || entry.dir === 'prev')
      && String(entry.text || entry.snippet || '').trim()
    )) || null;
  } else if (item.sibling_context && typeof item.sibling_context === 'object' && item.sibling_context.prev) {
    const prev = item.sibling_context.prev;
    raw = typeof prev === 'string' ? { text: prev } : prev;
  }
  if (!raw || typeof raw !== 'object') return null;
  const full = String(raw.text || raw.snippet || '').replace(/\s+/gu, ' ').trim();
  if (!full) return null;
  let speaker = sanitizeSpeaker(raw.speaker || raw.actor || '');
  let body;
  if (speaker) {
    body = stripSpeakerPrefix(full, speaker) || full;
  } else {
    const stripped = stripSpeakerPrefix(full);
    if (stripped && stripped !== full) {
      const prefix = full.slice(0, full.length - stripped.length);
      const m = /([^()\[\]:：]+?)\s*[:：]\s*$/u.exec(prefix);
      if (m && !/^https?$/iu.test(m[1].trim())) {
        speaker = sanitizeSpeaker(m[1]);
      }
    }
    body = stripped || full;
    if (!speaker) {
      const m = /^(?:\[[^\]\r\n]{1,24}\]\s*)?(?:\([^)\r\n]{1,48}\)\s*)?(\p{Script=Han}[A-Za-z0-9\p{Script=Han} ._-]{0,23})(?:\s*：\s*|:\s+)(.+)$/u.exec(body);
      if (m) {
        speaker = sanitizeSpeaker(m[1]);
        body = m[2].trim();
      }
    }
  }
  const chars = [...body];
  const tail = chars.length > 64 ? `…${chars.slice(-63).join('').trimStart()}` : body;
  return { entry: raw, speaker, tail, text: body };
}

function appendToPrimaryLine(line, addition) {
  const nl = line.indexOf('\n');
  if (nl === -1) return line + addition;
  return line.slice(0, nl) + addition + line.slice(nl);
}

function fuzzyOwnerTime(saidAt, nowMs, zone) {
  const day = ownerDate(saidAt, zone);
  const today = ownerDate(nowMs, zone);
  if (!day || !today) return '';
  const diffDays = Math.round((Date.parse(`${today}T00:00:00Z`) - Date.parse(`${day}T00:00:00Z`)) / ownerCalendar.dayMs);
  if (!Number.isFinite(diffDays) || diffDays <= 0) return '';
  if (diffDays === 1) return '昨天';
  if (diffDays === 2) return '前天';
  if (diffDays <= TIME_POLICY.recentDays) return '前几天';
  if (diffDays <= TIME_POLICY.lastWeekDays) return '上周';
  return day;
}

function needsAgeNote(item, now) {
  if (item.tier === 'C' || ['hot', 'correction'].includes(item.kind)) return false;
  const raw = item.last_confirmed_at ?? item.confirmed_at ?? item.last_reinforced_at ?? item.said_at ?? item.mtime;
  const stamp = toEpochMs(raw);
  return stamp != null && stamp > 0 && now - stamp >= 90 * ownerCalendar.dayMs;
}

function formatBody(text) {
  return text.split(/\r?\n/u).map((row) => row.trim().startsWith('|')
    ? `\n  ${row.trim()}\n  ` : row).join(' ').replace(/[ \t]+/gu, ' ').replace(/\n\s*\n/gu, '\n').trimEnd();
}

export function formatBoundedInjection(items, {
  compact, maxTokens, plan = {}, active, currentQuestion = '', evidenceGated, sourceFollowups, fallback = false,
  compressed = false, correctionCue = '', conversationMode, association = false, injectBudgetRatio, recentIds,
  zone, lang,
}) {
  let cueText = '';
  const cleanedCue = String(correctionCue || '').trim();
  if (cleanedCue) {
    const cueLimit = compressed && items.length ? maxTokens * 0.25 : maxTokens;
    if (estimateTokens(cleanedCue) <= cueLimit) cueText = cleanedCue;
  }
  const itemBudget = maxTokens - (cueText ? estimateTokens(cueText + '\n') : 0);
  const windowOptions = {
    anchors: plan.contextualTerms?.length
      ? recallAnchors([plan.currentQuery || plan.query, plan.referenceContext].filter(Boolean).join(' '))
      : plan.anchors || [],
    currentTerms: evidenceTerms(plan.currentQuery || plan.query),
    queryTerms: evidenceTerms(plan.query),
  };
  const focusedCue = [...(plan.focusedCue || '').trim()].slice(0, 80).join('');
  const help = (state) => {
    if (!active || state === 'S1') return '';
    if (state === 'S2' && focusedCue) return `${SUPPLEMENT_HINT}\n建议补查词：${focusedCue}`;
    return (plan.intentScore ?? 0) >= 3 ? SUPPLEMENT_HINT : '';
  };
  const marker = fallback ? '<!-- dsh-memory:hot-fallback -->' : '<!-- dsh-memory:auto-recall -->';
  const question = (plan.intentScore ?? 0) >= 3
    ? [...String(currentQuestion || '').replace(/\s+/gu, ' ').trim()].slice(0, 125).join('') : '';
  const reference = question && plan.referenceContext ? `\n【指代上下文】${plan.referenceContext}` : '';
  const scope = plan.pairedSubjects?.length
    ? `\n若指代不明确，请分别说明「${plan.pairedSubjects[0]}」与「${plan.pairedSubjects[1]}」的对应细节。` : '';
  const footer = question ? `${reference}\n【本轮问题】${question}${scope}` : '';
  const headers = {
    S1: '【相关记忆 · 已载入完整片段，无需重复调取 dsh_memory_search；若与用户本轮、纠错或热层冲突，以最新为准。】',
    S2: '【相关记忆线索 · 仅部分节选，可能缺少完整原话或当时背景。】',
    S3: '【记忆索引】相关的文档或小节，正文未载入。请勿据此推测。',
    S4: '【记忆检索提示】自动检索未找到可靠片段。无法确认时请如实说明。',
  };
  const resolveHeader = (state, hasStamped) => {
    if (lang === 'en' && !association && conversationMode !== 'casual') {
      if (state === 'S1') return 'Memory: oldest first; dates from row; h/q/i not fact; wrong speaker or omitted unverified; list all.';
      if (state === 'S2') return 'Memory (partial): oldest first; dates from row; h/q/i not fact; wrong speaker or omitted unverified.';
      if (state === 'S3') return 'Memory index: titles only, do not infer missing details.';
      return 'Memory: no reliable match found; state unverified if unsure.';
    }
    if ((state === 'S1' || state === 'S2') && hasStamped) {
      if (association) return modeHeader(conversationMode, state, true);
      if (conversationMode === 'explicit_recall') {
        return state === 'S1'
          ? '按原文回忆，核日|主|源|级，异主勿错归，缺失直说。'
          : '按原文回忆，核日|主|源|级，异主直说，缺失直说。';
      }
      if (conversationMode === 'task') {
        return state === 'S1'
          ? '直接完成任务，核日|主|源|级，异主勿错归。'
          : '直接完成任务，核日|主|源|级，异主直说。';
      }
      if (!conversationMode) {
        return state === 'S1'
          ? '【相关记忆 · 完整片段，勿再调 dsh_memory_search；冲突以最新为准；核日|主|源|级，异主勿错归。】'
          : '【记忆线索 · 节选；核日|主|源|级，异主直说。】';
      }
    }
    return modeHeader(conversationMode, state, association) || headers[state];
  };
  const header = (state, hasStamped = false) => [
    marker,
    fallback ? '【热层降级保底片段】' : '',
    resolveHeader(state, hasStamped),
    help(state),
  ].filter(Boolean).join('\n');
  const isStamped = (item) => item.tier !== 'C' && Boolean(formatAttributionStamp(item, { includeTier: true, zone }));
  const stateFor = (included) => !included.length ? 'S4'
    : included.every((item) => item.tier === 'C') ? 'S3'
      : included.filter((item) => item.tier !== 'C').slice(0, 2)
        .some((item) => item.tier === 'A' && item.answersCurrentTurn) ? 'S1' : 'S2';
  const entries = [];
  const includedItems = [];
  let usedChars = 0;
  const charBudget = Math.floor(itemBudget / 0.67);
  const fitsLine = (line, item) => {
    const next = [...includedItems, item];
    const state = stateFor(next);
    const candidate = [header(state, next.some(isStamped)), ...entries.map((e) => e.line), line].join('\n') + footer;
    return estimateTokens([candidate, cueText].filter(Boolean).join('\n')) <= maxTokens;
  };
  const { ordered, priority, updated } = correctionOrdering(items, {
    anchors: plan.anchors || [], currentTerms: windowOptions.currentTerms,
  }, evidenceGated);
  const anyStamped = ordered.some(isStamped);
  const overhead = Math.max(...Object.keys(headers).map((state) => [...header(state, anyStamped)].length)) + [...footer].length + 1;
  const asksForRule = POLICY_QUESTION.test(currentQuestion)
    || plan.intentSignals?.some((signal) => signal === 'recurrence' || signal === 'persistence');
  const allowFuzzyTime = allowsRrFastPass(currentQuestion);
  const nowMsForTime = Date.now();
  const protectedItems = compressed ? [...new Set([
    ordered.find(it => it.kind === 'correction'),
    ordered.find(it => it.tier === 'A' && it.kind !== 'correction'),
  ].filter(Boolean))] : [];
  const candidates = [...new Set([...protectedItems, ...ordered])];
  for (const item of selectInjectionItems(candidates, injectBudgetRatio, recentIds, plan)) {
    const title = String(item.subject || item.heading || item.source || '记忆').replace(/\s+/gu, ' ').trim();
    const tag = item.kind === 'correction' ? '纠错' : item.kind || '记忆';
    const rule = RULE_TITLE.test(title) ? `【规则标题: ${title}】 ` : '';
    const section = item.routes?.includes('linked_section') && item.source
      ? `【原文章节: ${item.source.split('/').at(-1)} › ${title}】 ` : '';
    const stamp = item.tier === 'C' ? '' : formatAttributionStamp(item, { includeTier: true, zone });
    const speakerNorm = sanitizeSpeaker(item.speaker).toLowerCase();
    const titleNorm = title.toLowerCase();
    const textLead = String(item.text || '').trim().slice(0, title.length + 4).toLowerCase();
    const showTitle = Boolean(item.subject)
      && titleNorm !== speakerNorm
      && !(textLead && textLead.startsWith(titleNorm));
    const corrTag = item.kind === 'correction' && !priority.has(item) ? '[纠错] ' : '';
    const label = item.tier === 'C' ? '- [索引] '
      : stamp ? `- ${stamp} ${corrTag}${rule || section || (showTitle ? `${title}：` : '')}`
        : compact ? rule || `[${title}] `
          : `- [${tag}] ${rule || section || (item.subject ? `${title}：` : '')}`;
    const baseStatus = priority.has(item) ? '【纠错优先 · 冲突时以本条为准】 '
      : updated.has(item) ? '[留意已被纠错更新] ' : '';
    const supersededBy = item.superseded_by != null && item.superseded_by !== false
      ? String(item.superseded_by).replace(/[\r\n\[\]]+/gu, '').trim() : '';
    const supTag = supersededBy ? `[旧→#${supersededBy}] ` : '';
    const status = baseStatus + supTag;
    const canFuzzy = allowFuzzyTime
      && item.tier !== 'C'
      && item.zone !== 'work'
      && item.kind !== 'hot'
      && item.kind !== 'correction'
      && item.source_kind !== 'skill'
      && !(stamp && formatShortDate(item.observed_at, zone));
    const fuzzyTime = canFuzzy ? fuzzyOwnerTime(item.said_at, nowMsForTime, zone) : '';
    const timeTag = fuzzyTime ? `(${fuzzyTime}) ` : '';
    const prefix = status + label + timeTag;
    const qualifier = !stamp && item.tier === 'B' ? '（待确认）' : '';
    const applyProv = (text) => (stamp && normalizeProvenanceCode(item.provenance))
      ? String(text ?? '') : withProvenance(item, text);
    const available = charBudget - overhead - usedChars;
    const reserve = protectedItems.length === 2 && item === protectedItems[0] ? Math.floor(available / 2) : 0;
    const remaining = available - reserve - [...(prefix + qualifier)].length - 1 - (compressed ? 16 : 0);
    if (remaining < 14) continue;
    const bodyText = rule && asksForRule && !NEEDS_LITERAL.test(currentQuestion)
      ? item.text.replace(/(?:^|\n)`{3,}[^\r\n]*\r?\n[\s\S]*?\r?\n[ \t]*`{3,}(?=\r?\n|$)/gu, '\n').trim() || title
      : item.text;
    const window = item.tier === 'C'
      ? { text: [...new Set([item.source, item.heading_full || title].filter(Boolean))].join(' › '), excerpt: false }
      : answerWindow(item, bodyText, {
        ...windowOptions,
        maxChars: Math.min(
          compact ? COMPACT_ITEM_MAX_CHARS : item.parts?.c1 ? 900 : item.tier === 'B' ? 380 : NON_COMPACT_ITEM_MAX_CHARS,
          remaining - (item.window?.excerpt ? EXCERPT.length : 0),
        ),
      }, part => {
        if (association && (part.excerpt || item.window?.excerpt)) return false;
        const candidate = prefix + qualifier + formatBody(applyProv(part.text))
          + (part.excerpt || item.window?.excerpt ? EXCERPT : '');
        return fitsLine(candidate, item) && fitsLine(candidate, { ...item, answersCurrentTurn: true });
      });
    if (!window.text) continue;
    window.text = applyProv(window.text);
    const excerpt = window.excerpt || bodyText !== item.text || item.window?.excerpt === true;
    const body = formatBody(window.text);
    const links = requestedLinks(window.text, plan.currentQuery || plan.query, sourceFollowups);
    const link = links.length === 1 ? `链接 ${links[0]}\n  ` : '';
    let line = `${prefix}${qualifier}${link}${body}${excerpt ? EXCERPT : ''}`;
    if (link && ([...line].length + usedChars + overhead + 1 > charBudget || !fitsLine(line, item))) {
      line = `${prefix}${qualifier}${body}${excerpt ? EXCERPT : ''}`;
    }
    if ([...line].length + usedChars + overhead + 1 > charBudget) continue;
    let renderedSibling;
    if (item.tier !== 'C') {
      const nonPrevSiblings = item.sibling_context && typeof item.sibling_context === 'object' && !Array.isArray(item.sibling_context)
        ? siblingEntries({ next: item.sibling_context.next, summary: item.sibling_context.summary })
        : siblingEntries(item.sibling_context).filter((entry) => (
          entry.role !== 'prev' && entry.relation !== 'prev' && entry.dir !== 'prev'
        ));
      const sibling = nonPrevSiblings.find((entry) => (
        !entry.continuity
        && windowOptions.currentTerms.some(evidenceMatcher(entry.text || entry.snippet))
        && !windowOptions.currentTerms.some(evidenceMatcher(window.text))
      ));
      if (sibling && !compressed) {
        const adjacent = sibling.text || sibling.snippet;
        const neighbor = focusWindow(adjacent, { ...windowOptions, maxChars: SIBLING_MAX_CHARS });
        const extra = '\n  同节续文：'
          + withProvenance(sibling, neighbor.text).replace(/\s+/gu, ' ') + (neighbor.excerpt ? EXCERPT : '');
        if (neighbor.text && fitsLine(line + extra, item) && [...line, ...extra].length + usedChars + overhead + 1 <= charBudget) {
          line += extra;
          renderedSibling = { ...sibling, text: neighbor.text };
        }
      }
    }
    const matches = evidenceMatcher(`${title}\n${window.text}`);
    const full = evidenceMatcher(`${title}\n${item.text}`);
    const anchors = windowOptions.anchors.map(normalizeEvidence);
    const core = [...new Set([...anchors, ...windowOptions.currentTerms])].filter(full);
    const matchedTopic = windowOptions.queryTerms.filter(matches);
    const hasTopic = matchedTopic.some((a, i) => matchedTopic.slice(i + 1).some((b) => !a.includes(b) && !b.includes(a)));
    const answersCurrentTurn = (!excerpt && item.currentSupport !== 'no')
      || (core.length > 0 && core.every(matches))
      || (!excerpt && hasTopic)
      || (excerpt && core.length === 0 && hasTopic && windowOptions.queryTerms.filter(full).every(matches))
      || (anchors.some(matches) && answersRequestedDetail(window.text, plan.currentQuery || plan.query, sourceFollowups))
      || (item.rrFastPass === true && allowsRrFastPass(currentQuestion));
    const retained = { ...item, text: window.text, renderedSibling, excerpt, answersCurrentTurn };
    if (!fitsLine(line, retained)) continue;
    const group = priority.has(item) ? 0
      : item.kind === 'correction' ? 1
        : item.tier === 'C' ? 3 : 2;
    entries.push({ line, item: retained, orig: item, idx: entries.length, group, ts: itemTimestampMs(item) });
    usedChars += [...line].length + 1;
    includedItems.push(retained);
  }
  const needsFacts = /还记得|记不记得|回忆|上次|之前说|帮我查|缺少.{0,5}(?:参数|文件|信息)/u.test(currentQuestion || plan.currentQuery || plan.query)
    || plan.missingRequired === true;
  const hintState = includedItems.length || (active && needsFacts && (plan.intentScore ?? 0) >= 3) ? stateFor(includedItems) : null;
  const hasAnyStamped = includedItems.some(isStamped);
  // Phase 2: render surviving items chronologically (pinned priority / [纠错] first),
  // preserving Phase 1 hintState and falling back to relevance order if BPE edges over budget.
  let renderEntries = entries;
  if (entries.length > 1) {
    const chrono = entries.toSorted((a, b) => {
      if (a.group !== b.group) return a.group - b.group;
      if (a.group === 2) {
        const ta = a.ts ?? Infinity;
        const tb = b.ts ?? Infinity;
        if (ta !== tb) return ta - tb;
      }
      return a.idx - b.idx;
    });
    const chronoBlock = hintState
      ? [header(hintState, hasAnyStamped), ...chrono.map((e) => e.line)].join('\n') + footer : '';
    if (!hintState || estimateTokens([chronoBlock, cueText].filter(Boolean).join('\n')) <= maxTokens) {
      renderEntries = chrono;
    }
  }
  const renderBlock = () => hintState
    ? [header(hintState, hasAnyStamped), ...renderEntries.map((e) => e.line)].join('\n') + footer : '';
  const block = renderBlock();
  const baseText = estimateTokens([block, cueText].filter(Boolean).join('\n')) <= maxTokens ? block : '';
  let text = [baseText, cueText].filter(Boolean).join('\n');
  // Spend only spare tokens after evidence and disclosure labels are packed.
  if (baseText) {
    const suffix = text.slice(baseText.length);
    const tryUpdate = (entry, nextLine) => {
      if (!nextLine || nextLine === entry.line) return false;
      const original = entry.line;
      entry.line = nextLine;
      const candidate = renderBlock() + suffix;
      if (estimateTokens(candidate) <= maxTokens) {
        text = candidate;
        return true;
      }
      entry.line = original;
      return false;
    };
    for (const entry of entries) {
      const { item, orig } = entry;
      if (orig.tier !== 'C' && !association) {
        const resolvedTag = formatResolvedDatesTag(orig.resolved_dates, zone);
        if (resolvedTag && !entry.line.includes(resolvedTag)) {
          tryUpdate(entry, appendToPrimaryLine(entry.line, ` ${resolvedTag}`));
        }
        if (item.excerpt) {
          const photoTag = clippedPhotoTag(orig.text, entry.line);
          if (photoTag) {
            tryUpdate(entry, appendToPrimaryLine(entry.line, ` ${photoTag}`));
          }
        }
        if (!compressed && !item.renderedSibling) {
          const prev = extractPrevTurn(orig);
          if (prev) {
            const extra = prev.speaker ? `\n  ‹${prev.speaker}: ${prev.tail}` : `\n  ‹${prev.tail}`;
            if (tryUpdate(entry, entry.line + extra)) {
              item.renderedSibling = { ...prev.entry, role: 'prev', text: prev.text };
            }
          }
        }
      }
      if (needsAgeNote(item, nowMsForTime)) {
        tryUpdate(entry, entry.line + '（此前记下，若有变动以现在为准）');
      }
    }
  }
  return {
    text: guardContextText(text),
    includedItems: baseText ? renderEntries.map((e) => e.item) : [],
    tokens: estimateTokens(text),
    hintState: baseText && text ? hintState : null,
  };
}
