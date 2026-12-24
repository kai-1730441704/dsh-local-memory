import * as React from 'react';
import type { RecordData } from '../core/api';

const h = React.createElement;

function renderWithSpans(text: string, spans: RecordData[]) {
  const str = String(text || '');
  const valid = spans
    .filter((s) => s && typeof s.start === 'number' && typeof s.end === 'number' && s.end > s.start)
    .map((s) => ({
      start: Math.max(0, Math.min(str.length, s.start)),
      end: Math.max(0, Math.min(str.length, s.end)),
      kind: s.kind || 'query',
    }))
    .sort((a, b) => a.start - b.start || (a.kind === 'query' ? -1 : 1));

  const nodes = [];
  let cursor = 0;
  let idx = 0;
  for (const s of valid) {
    if (s.start < cursor) continue;
    if (s.start > cursor) {
      nodes.push(str.slice(cursor, s.start));
    }
    nodes.push(
      h(
        'span',
        { key: `sp_${idx++}`, className: s.kind === 'identifier' ? 'mem-ident' : 'mem-mark' },
        str.slice(s.start, s.end)
      )
    );
    cursor = s.end;
  }
  if (cursor < str.length) {
    nodes.push(str.slice(cursor));
  }
  return nodes;
}

export function renderHighlightedText(text: string, query: string, spans?: RecordData[] | null) {
  const str = String(text || '');
  if (!str) return null;
  if (Array.isArray(spans) && spans.length > 0) {
    return renderWithSpans(str, spans);
  }

  const terms = (query || '')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const identPart = '\\b[a-zA-Z][a-zA-Z0-9]*(?:[._-][a-zA-Z0-9]+)+\\b';
  const pattern = terms.length ? `(${terms.join('|')}|${identPart})` : `(${identPart})`;
  const regex = new RegExp(pattern, 'gi');

  const nodes = [];
  let last = 0;
  let m;
  let idx = 0;
  while ((m = regex.exec(str)) !== null) {
    if (m.index > last) {
      nodes.push(str.slice(last, m.index));
    }
    const token = m[0];
    const isIdent = /^[a-zA-Z][a-zA-Z0-9]*(?:[._-][a-zA-Z0-9]+)+$/.test(token);
    nodes.push(
      h(
        'span',
        { key: `hl_${idx++}`, className: isIdent ? 'mem-ident' : 'mem-mark' },
        token
      )
    );
    last = m.index + token.length;
    if (m.index === regex.lastIndex) regex.lastIndex += 1;
  }
  if (last < str.length) {
    nodes.push(str.slice(last));
  }
  return nodes;
}

export function SiblingContextBlock({ siblingContext, query }: { siblingContext: RecordData; query: string }) {
  const [open, setOpen] = React.useState(false);
  if (!siblingContext) return null;

  let entries = [];
  if (typeof siblingContext === 'string') {
    entries = [{ label: '邻片', text: siblingContext }];
  } else if (Array.isArray(siblingContext)) {
    entries = siblingContext
      .map((s, i) => ({
        label: s?.label || `邻片 ${i + 1}`,
        text: typeof s === 'string' ? s : s?.text || s?.snippet || '',
      }))
      .filter((e) => e.text);
  } else if (typeof siblingContext === 'object') {
    if (siblingContext.prev) entries.push({ label: '上邻片', text: String(siblingContext.prev) });
    if (siblingContext.next) entries.push({ label: '下邻片', text: String(siblingContext.next) });
    if (!entries.length && siblingContext.summary) {
      entries.push({ label: '同节上下文', text: String(siblingContext.summary) });
    }
  }
  if (!entries.length) return null;

  return h(
    'div',
    { onClick: (e) => e.stopPropagation() },
    h(
      'button',
      {
        type: 'button',
        className: 'mem-btn',
        style: { fontSize: '10.5px', padding: '1px 6px' },
        onClick: () => setOpen((v) => !v),
      },
      open ? '收起同节邻片' : `展开同节邻片 (${entries.length})`
    ),
    open &&
      h(
        'div',
        { className: 'mem-sibling-box', style: { marginTop: '6px' } },
        entries.map((entry, idx) =>
          h(
            'div',
            { key: `sib_${idx}` },
            h('strong', null, `${entry.label}: `),
            renderHighlightedText(entry.text, query)
          )
        )
      )
  );
}
