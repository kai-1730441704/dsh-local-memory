import { evidenceMatcher, normalizeEvidence } from './evidence.js';

export const EXCERPT = '…(节选)';
const UNIT = /[^\r\n]+?(?:[。！？；]+|[.!?;](?=\s|$)|(?=\r?$))/gm;
const SHORT_UNIT = /[^\r\n]+?(?:[，。！？；]+|[,.!?;](?=\s|$)|(?=\r?$))/gm;
const ROW = /^\s*(?:\||[-*]\s|\d+[.)]\s|```)/u;
const TABLE_DIVIDER = /^\|(?:\s*:?-+:?\s*\|)+$/u;

function tableExcerpt(units, matches, weights, best, room) {
  if (!units[best]?.startsWith('|')) return null;
  let lo = best;
  let hi = best;
  while (units[lo - 1]?.startsWith('|')) lo -= 1;
  while (units[hi + 1]?.startsWith('|')) hi += 1;
  const divider = units.findIndex((unit, i) => i > lo && i <= hi && TABLE_DIVIDER.test(unit));
  const selected = new Set(divider >= 0 ? [divider - 1, divider] : []);
  const cost = (i) => units[i].length + 1;
  const headerCost = [...selected].reduce((sum, i) => sum + cost(i), 0);
  if (headerCost + (selected.has(best) ? 0 : cost(best)) > room + 1) {
    const available = room - headerCost;
    if (!selected.size || selected.has(best) || available < 16) return null;
    const terms = (weight) => [...weights.keys()].filter((term) => weights.get(term) === weight);
    const row = focusWindow(units[best], {
      anchors: terms(9), currentTerms: terms(6), queryTerms: terms(2), maxChars: available + EXCERPT.length,
    }).text;
    return row ? [...selected].map((i) => units[i]).concat(row).join('\n') : null;
  }
  let remaining = room + 1 - headerCost;
  const covered = new Set([...selected].flatMap((i) => matches[i]));
  const rows = Array.from({ length: hi - lo + 1 }, (_, i) => i + lo);
  for (;;) {
    const choice = rows.filter((i) => !selected.has(i) && cost(i) <= remaining)
      .map((i) => {
        const fresh = matches[i].filter((term) => !covered.has(term));
        return { i, fresh, weight: fresh.reduce((sum, term) => sum + weights.get(term), 0) };
      }).filter(({ i, weight }) => weight > 0 || i === best)
      .sort((a, b) => b.weight - a.weight || b.fresh.length - a.fresh.length
        || Math.abs(a.i - best) - Math.abs(b.i - best))[0];
    if (!choice) break;
    selected.add(choice.i);
    for (const term of choice.fresh) covered.add(term);
    remaining -= cost(choice.i);
  }
  const anchoredRow = matches[best].some((term) => weights.get(term) === 9 && /\.\w{1,8}$/u.test(term));
  if (!anchoredRow && covered.size < 2) {
    for (const i of rows.toSorted((a, b) => Math.abs(a - best) - Math.abs(b - best))) {
      if (!selected.has(i) && cost(i) <= remaining) {
        selected.add(i);
        remaining -= cost(i);
      }
    }
  }
  return rows.filter((i) => selected.has(i)).map((i) => units[i]).join('\n');
}

export function focusWindow(text, { anchors = [], currentTerms = [], queryTerms = [], maxChars }) {
  const source = String(text || '').trim();
  if (source.length <= maxChars) return { text: source, excerpt: false };
  const room = maxChars - EXCERPT.length;
  if (room < 16) return { text: '', excerpt: true };
  const units = [];
  for (const line of source.split(/\r?\n/u)) {
    if (!line.trim()) {
      if (units.at(-1)?.startsWith('|')) units.push('');
      continue;
    }
    const prose = maxChars <= 125 ? SHORT_UNIT : UNIT;
    const parts = line.trimStart().startsWith('|') ? line.split(/(?<=\|)[ \t]+(?=\|)/u)
      : ROW.test(line) ? [line] : line.match(prose) || [line];
    units.push(...parts.map((part) => part.trim()).filter(Boolean));
  }
  const groups = [[currentTerms, 6], [anchors.map(normalizeEvidence), 9], [queryTerms, 2]];
  const weights = new Map(groups.toReversed().flatMap(([terms, weight]) => terms.map((term) => [term, weight])));
  const unitMatches = units.map((unit) => [...weights.keys()].filter(evidenceMatcher(unit)));
  const scores = unitMatches.map((terms) => terms.reduce((sum, term) => sum + weights.get(term), 0));
  const best = scores.indexOf(Math.max(...scores));
  const table = tableExcerpt(units, unitMatches, weights, best, room);
  if (table) return { text: table, excerpt: true };
  let textWindow = units[best] || '';
  if (textWindow.length > room) {
    const tokens = [...textWindow.matchAll(/[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)*|[^\uD800-\uDBFF]|[\uD800-\uDBFF][\uDC00-\uDFFF]/gu)];
    const matches = evidenceMatcher(textWindow);
    const focus = groups.flatMap(([terms]) => terms).find(matches);
    const lower = normalizeEvidence(textWindow);
    const offset = focus && lower.length === textWindow.length ? lower.indexOf(focus) : 0;
    const start = Math.max(0, Math.min(offset - Math.floor(room / 3), textWindow.length - room));
    const first = tokens.find((token) => token.index >= start);
    const end = tokens.findLast((token) => token.index + token[0].length <= (first?.index ?? start) + room);
    textWindow = first && end ? textWindow.slice(first.index, end.index + end[0].length).trim() : '';
  } else {
    let lo = 0;
    let size = 0;
    let strength = 0;
    let bestRange = { lo: best, hi: best, strength: scores[best] };
    const present = new Map();
    for (let hi = 0; hi < units.length; hi += 1) {
      size += units[hi].length + 1;
      for (const term of unitMatches[hi]) {
        if (!present.get(term)) strength += weights.get(term);
        present.set(term, (present.get(term) || 0) + 1);
      }
      while (lo <= hi && size > room + 1) {
        size -= units[lo].length + 1;
        for (const term of unitMatches[lo]) {
          present.set(term, present.get(term) - 1);
          if (!present.get(term)) strength -= weights.get(term);
        }
        lo += 1;
      }
      if (lo <= hi && strength > bestRange.strength) bestRange = { lo, hi, strength };
    }
    textWindow = units.slice(bestRange.lo, bestRange.hi + 1).join('\n');
    if (maxChars <= 125 && bestRange.strength >= 6) return { text: textWindow, excerpt: true };
    let left = bestRange.lo - 1;
    let right = bestRange.hi + 1;
    while (left >= 0 || right < units.length) {
      const previous = left >= 0 && (right >= units.length || scores[left] > scores[right]
        || (scores[left] === scores[right] && best - left <= right - best));
      const next = previous ? units[left--] : units[right++];
      if (textWindow.length + next.length + 1 > room) {
        if (previous) left = -1;
        else right = units.length;
        continue;
      }
      textWindow = previous ? `${next}\n${textWindow}` : `${textWindow}\n${next}`;
    }
  }
  return { text: textWindow, excerpt: true };
}

const LEAD_IN = /[：:]$|(?:如下|见下文|介绍如下|as follows)[。.…]*$/iu;

// A title alone is not evidence, but an atomic rule can double as its title.
export function retainedBody(item, text, options={}) {
  const clean = value => normalizeEvidence(value || '').replace(/^[#*\s]+|[\s*：:。.!…]+$/gu,'');
  const titles = [item.subject,item.heading,item.heading_full,item.source].map(clean).filter(Boolean);
  const rows = String(text || '').replace(/^\s*(?:\[(?:假设|引用)\]\s*)+/iu,'').split(/\r?\n/u);
  const kept = [];
  let fence = '';
  function scanFence(line) {
    if (fence) {
      if (!line.startsWith(fence) || !/^(`{3,}|~{3,})$/u.test(line)) return line;
      fence = '';
      return '';
    }
    const open = line.match(/(?:^|\s)(`{3,}|~{3,})/u);
    if (!open) return line;
    const tail = line.slice(open.index + open[0].length);
    if (open.index && /[\s`~]/u.test(tail)) return line;
    if (!tail.endsWith(open[1])) fence = open[1];
    return line.slice(0, open.index).trim();
  }
  const idx = typeof item?.text === 'string' ? item.text.indexOf(text) : -1;
  if (idx > 0) for (const line of item.text.slice(0,idx).split(/\r?\n/u)) scanFence(line.trim());
  for (let row of rows) {
    const inside = !!fence;
    const trimmed = scanFence(row.trim());
    if (!inside && fence && trimmed) {
      // The worker can prepend the section leaf to the opening fence.
      row = trimmed;
      const leaf = String(item.heading_full || '').split(/\s+>\s+/u).at(-1);
      if (clean(row) === clean(leaf)) continue;
    }
    if (!trimmed || (!inside && /^#{1,6}\s/u.test(trimmed)) || /^【[^】]+】$|^[-|:\s]+$/u.test(trimmed)) continue;
    const atomic = rows.length === 1 && /[：:]\s*\S{2,}/u.test(trimmed)
      && !LEAD_IN.test(trimmed) && clean(row) === clean(item.text);
    if (atomic || !titles.includes(clean(row))) kept.push(row);
  }
  while (kept.length && LEAD_IN.test(kept.at(-1).trim())) kept.pop();
  const body = kept.join('\n').trim();
  if (!body || !/[\p{L}\p{N}]/u.test(body)) return false;
  const matches = evidenceMatcher(body);
  const original = evidenceMatcher(item.text || '');
  const anchors = (options.anchors || []).map(normalizeEvidence).filter(original);
  if (anchors.some(t=>!matches(t)) || anchors.includes(clean(body))) return false;
  const terms = (options.currentTerms || []).map(normalizeEvidence).filter(original);
  if (terms.includes(clean(body))) return false;
  return anchors.length>0 || !terms.length || terms.some(matches);
}

export function answerWindow(item, text, options, fits=()=>true) {
  if (!retainedBody(item,text,options)) return {text:'',excerpt:true};
  // Re-focus from the original at every budget. Repeated prefix slicing loses late answers.
  const anchors = (options.anchors || []).map(normalizeEvidence);
  const prioritized = {...options,currentTerms:[...anchors,...(options.currentTerms || [])]};
  let size = Math.min(text.length, options.maxChars);
  while (size>0) {
    const part = focusWindow(text,{...prioritized,maxChars:size});
    if (!part.text) break;
    if (retainedBody(item,part.text,options) && fits(part)) return part;
    size = Math.min(Math.floor(size*.8),part.text.length-1);
  }
  return {text:'',excerpt:true};
}
