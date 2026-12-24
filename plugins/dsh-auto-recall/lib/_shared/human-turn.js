import { createHash } from 'node:crypto';

// Both plugins must inspect the same unstripped fields before query cleanup.
export function originalText(msg) {
  if (typeof msg === 'string') return msg.trim();
  const parts = Array.isArray(msg?.content) ? msg.content : [msg?.content];
  const body = parts.map(p => typeof p === 'string' ? p : p?.text)
    .filter(v => typeof v === 'string' && v).join('\n');
  const top = typeof msg?.text === 'string' ? msg.text.trim() : '';
  return (top && top !== body.trim() ? [top, body].filter(Boolean).join('\n') : body).trim();
}

export function humanTurnId(msg) {
  const id = msg?.id ?? msg?.messageId ?? msg?.turnId ?? msg?.turn_id ?? msg?.meta?.turnId;
  return id != null && id !== '' ? String(id) : createHash('sha256')
    .update(JSON.stringify([msg?.timestamp, msg?.time, msg?.seq, originalText(msg)])).digest('hex');
}

export function unquoted(raw) {
  return humanViews(raw).unquotedText;
}

// Offsets are half-open UTF-16 indices in the original text. Keep this fallback
// identical across channel and auto-recall readers.
export function projectQqText(value, quoteRanges = []) {
  const text = String(value ?? '');
  const ranges = [...quoteRanges];
  const quotes = /\[引用(?:校准失败)?[:：] ?/gu;
  // Find matching brackets once, including nested labels in long quotes.
  // The legacy 500-unit cap applies only to malformed manual quotes.
  const ends = new Map(), stack = [];
  if (text.includes('[引用')) {
    for (let i = 0; i < text.length; i++) {
      if (text[i] === '[') stack.push(i);
      else if (text[i] === ']' && stack.length) ends.set(stack.pop(), i + 1);
    }
  }
  let hit;
  while ((hit = quotes.exec(text))) {
    let end = ends.get(hit.index);
    if (end == null) {
      const start = quotes.lastIndex;
      end = Math.min(text.length, start + 500);
      const newline = text.slice(start, end).search(/[\r\n]/u);
      if (newline >= 0) end = start + newline;
      else if (text[end] === ']') end++;
    }
    ranges.push([hit.index, end]);
    quotes.lastIndex = end;
  }
  let forwardStart, depth = 0;
  for (const tag of text.matchAll(/<\/?forward_content\s*>/giu)) {
    if (tag[0][1] !== '/') {
      if (!depth++) forwardStart = tag.index;
    } else if (depth && !--depth) ranges.push([forwardStart, tag.index + tag[0].length]);
  }
  if (depth) ranges.push([forwardStart, text.length]);
  const labels = /\[(?:(?:QQ\s*)?语音转写|QQ\s*(?:图片|文件|合并转发|image|file|record|forward|消息|GAP_UNVERIFIED)|对方撤回了|对方拍了拍你)[^\]\r\n]*\]/giu;
  for (const label of text.matchAll(labels)) {
    const start = label.index, end = start + label[0].length;
    const voice = label[0].match(/^\[(?:QQ\s*)?语音转写\s*[:：]\s*/iu);
    if (voice) ranges.push([start, start + voice[0].length], [end - 1, end]);
    else ranges.push([start, end]);
  }
  const excludedRanges = [];
  for (const [a, b] of ranges.sort((x, y) => x[0] - y[0])) {
    const last = excludedRanges.at(-1);
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else excludedRanges.push([a, b]);
  }
  let cursor = 0;
  const chunks = [];
  for (const [a, b] of excludedRanges) {
    chunks.push(text.slice(cursor, a));
    cursor = b;
  }
  chunks.push(text.slice(cursor));
  const directHumanText = cursor ? chunks.filter(Boolean).join(' ').replace(/[ \t]+(?=\r?\n)|(?<=\n)[ \t]+/gu, '').trim() : text;
  return { directHumanText, excludedRanges };
}

// A gap prevents words on opposite sides of a citation from forming a new action.
const closeQuote = new Map([['“', '”'], ['‘', '’'], ['「', '」'], ['『', '』']]);
function stripQuotes(body) {
  const plain = body.replace(/^[ \t]*>[^\r\n]*|\x60{3}[\s\S]*?\x60{3}|\x60[^\x60]*\x60|"(?:\\.|[^"\\])*"|(?<![a-zA-Z])'[^'\r\n]*'(?![a-zA-Z])/gmu, ' ');
  if (!/[“‘「『]/u.test(plain)) return plain;
  // Keep all matched ranges, including same-style nesting. An unpaired opener
  // alone should not hide the rest of a direct message.
  const stack = [], spans = [];
  for (let i = 0; i < plain.length; i++) {
    const close = closeQuote.get(plain[i]);
    if (close) stack.push({ end: close, start: i, mark: spans.length });
    else if (stack.length && stack.at(-1).end === plain[i]) {
      const { start, mark } = stack.pop();
      spans.length = mark;
      spans.push([start, i + 1]);
    }
  }
  let cursor = 0;
  const chunks = [];
  for (const [start, end] of spans) {
    chunks.push(plain.slice(cursor, start));
    cursor = end;
  }
  chunks.push(plain.slice(cursor));
  return chunks.join(' ');
}

const attributionOnly = /^(?:(?:我|你|他|她|对方|用户)(?:刚才|刚刚|之前|曾经|当时|又)?(?:说过?|写道|问道?|提到|回复|发来)|(?:原话|引用|转述)(?:是)?)$/u;

export function humanViews(value, projection) {
  const rawText = String(value ?? '');
  const bodyText = String(projection?.directHumanText ?? bodyOf(rawText));
  const stripped = stripQuotes(bodyText);
  const hasQuoted = stripped !== bodyText || /\[引用(?:校准失败)?[:：]|<forward_content\s*>/iu.test(rawText)
    || Boolean(projection?.quoteRanges?.length || projection?.hasQuoted
      || !bodyText.trim() && projection?.excludedRanges?.length);
  const quotedOnly = hasQuoted && (!/[^\s\p{P}]/u.test(stripped) || attributionOnly.test(stripped.replace(/[\s\p{P}]/gu, '')));
  const unquotedText = quotedOnly ? '' : stripped.trim();
  return { rawText, bodyText, unquotedText, quotedOnly, hasQuoted };
}

export function bodyOf(value) {
  return projectQqText(value).directHumanText;
}
