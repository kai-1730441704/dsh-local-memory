import * as React from 'react';
import { formatKb } from '../core/format';

const h = React.createElement;

export function MicroBar({ label, bytes, limit }: { label: string; bytes: number; limit: number }) {
  const pct = limit > 0 ? Math.min(100, (bytes / limit) * 100) : 0;
  const color =
    pct >= 98 ? 'var(--mem-danger)' : pct >= 85 ? 'var(--mem-warn)' : 'var(--mem-accent)';
  return h(
    'div',
    { className: 'mem-bar-item' },
    h(
      'div',
      { className: 'mem-bar-label' },
      h('span', null, label),
      h(
        'span',
        { style: { color: pct >= 85 ? color : undefined } },
        `${formatKb(bytes)}/${formatKb(limit)} KB`
      )
    ),
    h(
      'div',
      { className: 'mem-bar-track' },
      h('div', {
        className: 'mem-bar-fill',
        style: { transform: `scaleX(${(pct / 100).toFixed(4)})`, background: color },
      })
    )
  );
}

export function LockCard({ title, hint, label }: { title: string; hint?: string; label?: string }) {
  return h('div', { className: 'mem-lock-card', role: 'status', 'data-lock-card': label || '1' },
    h('strong', null, title),
    hint ? h('span', null, hint) : null);
}

export function SkeletonBlock({ lines = 3, label = '正在确认隐私状态…' }: { lines?: number; label?: string }) {
  const widths = ['86%', '62%', '74%', '48%', '68%'];
  return h('div', { className: 'mem-skeleton', 'data-mem-skeleton': '1', role: 'status', 'aria-label': label },
    h('span', { className: 'mem-muted' }, label),
    ...Array.from({ length: lines }, (_, i) => h('div', { key: `sk_${i}`, className: 'mem-skeleton-line', style: { width: widths[i % widths.length] } })));
}
