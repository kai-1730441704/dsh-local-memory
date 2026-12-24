import * as React from 'react';
import type { RecordData, PanelApi } from '../core/api';

const h = React.createElement;

const RELATION_LABELS: Record<string, string> = {
  temporal: '同一天',
  entity: '同一话题',
  semantic: '同一话题',
  section: '同一章节',
  memory: '同一条记忆',
  source: '同一来源',
};

const dayKey = (ts: string | number) => {
  if (ts == null || ts === '') return '';
  const num = Number(ts);
  const d = Number.isFinite(num) ? new Date(num > 1e12 ? num : num * 1000) : new Date(ts);
  return Number.isNaN(d.getTime()) ? '' : `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`;
};

function pickRelatedMemories(data: RecordData, item: RecordData, max = 6) {
  const nodes: RecordData[] = Array.isArray(data?.nodes) ? data.nodes : [];
  const edges = Array.isArray(data?.edges) ? data.edges : [];
  const center = data?.center_id || null;
  const relation = new Map();
  for (const edge of edges) {
    if (!edge) continue;
    if (edge.source === center) relation.set(edge.target, edge.kind);
    else if (edge.target === center) relation.set(edge.source, edge.kind);
  }
  const subject = String(item?.subject || '').trim();
  const itemDay = dayKey(item?.updated_at);
  return nodes
    .filter((node) => node && node.id !== center)
    .filter((node) => {
      const title = String(node.title || node.label || '');
      return Boolean(title) && title !== subject;
    })
    .map((node) => {
      const kind = relation.get(node.id);
      let tag = RELATION_LABELS[kind] || '';
      if (!tag && itemDay && dayKey(node.updated_at) === itemDay) tag = '同一天';
      return { node, tag: tag || '相关', linked: relation.has(node.id) };
    })
    .sort((a, b) => Number(b.linked) - Number(a.linked) || Number(b.node.importance || 0) - Number(a.node.importance || 0))
    .slice(0, max);
}

export function RelatedMemories({ item, callApi, onJump }: { item: RecordData; callApi: PanelApi; onJump: (query: string) => void }) {
  const query = String(item?.subject || item?.heading || item?.text || '').replace(/\s+/gu, ' ').trim().slice(0, 32);
  const [state, setState] = React.useState<{ loading: boolean; items: ReturnType<typeof pickRelatedMemories> }>({
    loading: Boolean(query),
    items: [],
  });
  React.useEffect(() => {
    let alive = true;
    if (!query || typeof callApi !== 'function') {
      setState({ loading: false, items: [] });
      return undefined;
    }
    setState((prev) => ({ ...prev, loading: true }));
    Promise.resolve()
      .then(() => callApi('graph_preview', { q: query, limit: 12 }))
      .then((data) => { if (alive) setState({ loading: false, items: pickRelatedMemories(data, item) }); })
      .catch(() => { if (alive) setState({ loading: false, items: [] }); });
    return () => { alive = false; };
  }, [query, callApi]);
  if (!query) return null;
  return h('div', { className: 'mem-related', 'data-related-memories': '1' },
    h('div', { className: 'mem-related-title' }, '相关记忆'),
    state.loading
      ? h('div', { className: 'mem-muted' }, '正在查找相关记忆…')
      : state.items.length === 0
        ? h('div', { className: 'mem-muted' }, '暂无关联记忆')
        : state.items.map(({ node, tag }) => h('button', {
            key: node.id,
            type: 'button',
            className: 'mem-related-item',
            'data-related-id': node.id,
            title: node.title || node.label,
            onClick: () => onJump?.(String(node.query || node.title || node.label || '')),
          },
          h('span', { className: 'mem-related-tag' }, tag),
          h('span', { className: 'mem-related-label' }, node.label || node.title))));
}
