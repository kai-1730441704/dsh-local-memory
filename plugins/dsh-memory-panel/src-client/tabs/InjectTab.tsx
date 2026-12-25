import * as React from 'react';
import type { RecordData } from '../core/api';
import type { Features } from '../store/useFeatures';
import { formatTime, canItemRetire, memoryKindLabel } from '../core/format';
import { renderHighlightedText } from '../components/HighlightedText';
import { LockCard } from '../components/PanelCards';

const h = React.createElement;

function traceDetails(tr: RecordData) {
  const details = [
    tr.requestId && `req:${String(tr.requestId).slice(0, 8)}`,
    tr.embedFallback && `embed:${tr.embedFallback}`,
    tr.rerankFallback && `rerank:${tr.rerankFallback}`,
    ...Object.entries(tr.rejectedReasons || {}).map(([key, count]) => `${key}:${count}`),
  ].filter(Boolean);
  return details.length > 0 && h('div', { className: 'mem-muted', style: { overflowWrap: 'anywhere' } }, details.join(' · '));
}

export function InjectTab({ features }: { features: Features }) {
  const { protectedView, debug, overview } = features.session;
  const { query, setShowCreate, setCreateForm, executeRetire } = features.memories;
  const {
    confirmCorrectionKey, setConfirmCorrectionKey, confirmRejectId, setConfirmRejectId, tracesData,
    proposals, loadTraces, loadProposals, pendingCount, handleProposalAction,
  } = features.injection;

  const tracesSection = h(
    'div',
    { style: { display: 'flex', flexDirection: 'column', gap: '8px' }, 'data-inject-traces': '1' },
    h(
      'div',
      { className: 'mem-card-head' },
      h('strong', null, '近期注入'),
      h('div', { className: 'mem-actions' },
        h('span', { className: 'mem-muted' }, `最近 ${tracesData.traces?.length || 0} 次回合注入轨迹`),
        h('button', { type: 'button', className: 'mem-btn', onClick: loadTraces }, '刷新')),
    ),
    (tracesData.traces || []).length === 0
      ? h('div', { className: 'mem-muted' }, '尚无注入记录')
      : tracesData.traces.map((tr: RecordData) =>
          h(
            'div',
            { key: tr.id, className: 'mem-card' },
            h(
              'div',
              { className: 'mem-card-head' },
              h(
                'div',
                { style: { display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap' } },
                h('span', { className: 'mem-badge' }, debug ? tr.channel || 'web' : '对话'),
                tr.level && h('span', {
                  className: 'mem-badge',
                  style: tr.fallback || tr.embedFallback || tr.rerankFallback || ['L2', 'L3'].includes(tr.level)
                    ? { color: 'var(--mem-warn)' } : undefined,
                }, tr.level),
                debug && tr.gate && h('span', { className: 'mem-badge' }, tr.gate),
                tr.fallback && tr.gate !== 'active_search' &&
                  h(
                    'span',
                    { className: 'mem-badge', style: { color: 'var(--mem-warn)' } },
                    '热层降级',
                  ),
              ),
              h(
                'span',
                { className: 'mem-muted' },
                debug ? `${formatTime(tr.ts)} · ${tr.elapsedMs}ms · 注入 ${tr.injected}${
                  tr.tokens ? ` · ${tr.tokens} tok` : ''
                }` : `${formatTime(tr.ts)} · 注入了 ${Number(tr.injected || 0)} 条记忆`,
              ),
            ),
            debug && traceDetails(tr),
            h(
              'div',
              { style: { overflowWrap: 'anywhere' } },
              h('strong', null, '查询：'),
              renderHighlightedText(tr.query || '(空)', query),
            ),
            (tr.items || []).map((it: RecordData, idx: number) => {
              const targetKey = String(it.target_key || it.id || '');
              const traceConfirmKey = `trace:${tr.id}:${targetKey}:${idx}`;
              const retirable = canItemRetire(it);
              const retirePayload = {
                id: it.id,
                target_type: it.target_type || it.kind || 'memory',
                target_key: targetKey,
                target_revision: it.target_revision || null,
                index_generation: it.index_generation || overview?.index_generation || null,
                requires_correction_confirmation: Boolean(it.requires_correction_confirmation),
                kind: it.kind || 'memory',
                subject: it.subject,
                can_retire: it.can_retire,
              };
              return h(
                'div',
                {
                  key: `${tr.id}_${idx}`,
                  style: {
                    borderTop: '1px dashed var(--mem-border)',
                    paddingTop: '6px',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '6px',
                  },
                },
                h(
                  'div',
                  {
                    style: {
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: '8px',
                      alignItems: 'flex-start',
                    },
                  },
                  h(
                    'div',
                    { style: { flex: 1, minWidth: 0, wordBreak: 'break-word' } },
                    h(
                      'span',
                      { className: 'mem-badge', style: { marginRight: '6px' } },
                      (it.requires_correction_confirmation || it.kind === 'correction') ? '纠错🔒' : memoryKindLabel(it.kind || 'mem', debug),
                    ),
                    h('strong', null, it.subject || targetKey),
                    debug && it.score != null &&
                      h('span', { className: 'mem-muted', style: { marginLeft: '6px' } }, `score ${it.score}`),
                    it.text && h('div', { className: 'mem-muted', style: { marginTop: '2px' } }, renderHighlightedText(it.text, query)),
                  ),
                  h(
                    'div',
                    { className: 'mem-actions' },
                    h(
                      'button',
                      {
                        type: 'button',
                        className: 'mem-btn',
                        onClick: () => {
                          setShowCreate(true);
                          setCreateForm({
                            target_type: 'memory',
                            kind: 'correction',
                            subject: it.subject || 'correction',
                            text: `纠正 [${it.subject || targetKey}]: `,
                            importance: 5,
                          });
                        },
                      },
                      '+纠错',
                    ),
                    retirable &&
                      h(
                        'button',
                        {
                          type: 'button',
                          className: 'mem-btn',
                          onClick: () => executeRetire(retirePayload, false, traceConfirmKey),
                        },
                        '退役',
                      ),
                  ),
                ),
                confirmCorrectionKey === traceConfirmKey &&
                  h(
                    'div',
                    { className: 'mem-confirm-bar' },
                    h('span', null, '纠错🔒条目退役需二次确认：确认退役？'),
                    h(
                      'div',
                      { className: 'mem-actions' },
                      h(
                        'button',
                        {
                          type: 'button',
                          className: 'mem-btn mem-btn-danger',
                          onClick: () => executeRetire(retirePayload, true, traceConfirmKey),
                        },
                        '确认退役',
                      ),
                      h(
                        'button',
                        {
                          type: 'button',
                          className: 'mem-btn',
                          onClick: () => setConfirmCorrectionKey(null),
                        },
                        '取消',
                      ),
                    ),
                  ),
              );
            }),
          ),
        ),
  );

  const hotSection = h(
    'div',
    { style: { display: 'flex', flexDirection: 'column', gap: '10px' }, 'data-inject-hot': '1' },
    h('div', { className: 'mem-card-head' },
      h('strong', null, `热层审批${pendingCount ? `（待审 ${pendingCount}）` : ''}`),
      h('button', { type: 'button', className: 'mem-btn', onClick: loadProposals }, '刷新提案')),
    proposals.length === 0
      ? h('div', { className: 'mem-muted' }, '暂无热层补丁提案')
      : proposals.map((p) => {
          const rationale = p.rationale || p.reason || '';
          return h(
            'div',
            { key: p.id, className: 'mem-card' },
            h(
              'div',
              { className: 'mem-card-head' },
              h(
                'div',
                { style: { display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap' } },
                h('strong', null, p.target_file),
                h('span', { className: 'mem-badge' }, p.status || 'pending'),
                h(
                  'span',
                  {
                    className: 'mem-badge',
                    style: { color: p.overflow ? 'var(--mem-danger)' : 'var(--mem-text-muted)' },
                  },
                  `${p.byte_delta >= 0 ? '+' : ''}${p.byte_delta} B (${p.projected_bytes}/${p.limit_bytes} B)`,
                ),
              ),
              p.status === 'pending' &&
                h(
                  'div',
                  { className: 'mem-actions' },
                  h(
                    'button',
                    {
                      type: 'button',
                      className: 'mem-btn mem-btn-primary',
                      disabled: Boolean(p.overflow),
                      title: p.overflow ? '超出热层字节上限，禁止应用' : '应用此补丁',
                      onClick: () => handleProposalAction('apply', p),
                    },
                    confirmCorrectionKey === `apply:${p.id}` ? '确认应用并修改纠错内容' : '应用',
                  ),
                  confirmRejectId === p.id
                    ? h(
                        'button',
                        {
                          type: 'button',
                          className: 'mem-btn mem-btn-danger',
                          onClick: () => {
                            setConfirmRejectId(null);
                            void handleProposalAction('reject', p);
                          },
                        },
                        '确认拒绝',
                      )
                    : h(
                        'button',
                        {
                          type: 'button',
                          className: 'mem-btn',
                          onClick: () => setConfirmRejectId(p.id),
                        },
                        '拒绝',
                      ),
                ),
            ),
            rationale && h('div', { className: 'mem-muted' }, `原因: ${rationale}`),
            p.overflow &&
              h(
                'div',
                { className: 'mem-confirm-bar' },
                `超出 ${p.target_file} 上限 (${p.limit_bytes} B)，已禁用应用`,
              ),
            h(
              'div',
              { className: 'mem-diff' },
              String(p.diff || '(无差异)')
                .split('\n')
                .map((line, i) => {
                  let cls = 'mem-diff-line';
                  if (line.startsWith('+') && !line.startsWith('+++')) cls += ' mem-diff-add';
                  else if (line.startsWith('-') && !line.startsWith('---')) cls += ' mem-diff-del';
                  return h('div', { key: i, className: cls }, line);
                }),
            ),
          );
        }),
  );

  return h(
    'div',
    { style: { display: 'flex', flexDirection: 'column', gap: '14px' } },
    protectedView ? h(LockCard, { title: '注入与热层已收起' }) : tracesSection,
    !protectedView && hotSection,
  );
}
