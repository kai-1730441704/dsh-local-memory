import * as React from 'react';
import type { RecordData } from '../core/api';
import type { Features } from '../store/useFeatures';
import { formatTime, prefersReducedMotion } from '../core/format';
import { LockCard } from '../components/PanelCards';
import { Switch } from '../ui/controls/Switch';

const h = React.createElement;

function GovSection({ id, title, hint, open, onToggle, items }: {
  id: string;
  title: string;
  hint: string;
  open?: boolean;
  onToggle(id: string, open: boolean): void;
  items: React.ReactNode[];
}) {
  return h('details', {
    className: 'mem-gov-section',
    id: `mem-gov-${id}`,
    'data-gov-section': id,
    open: Boolean(open),
    onToggle: (e) => {
      const next = (e.currentTarget as HTMLDetailsElement).open;
      if (next !== Boolean(open)) onToggle?.(id, next);
    },
  },
  h('summary', null, h('span', null, title), hint ? h('span', { className: 'mem-gov-hint' }, hint) : null),
  h('div', { className: 'mem-gov-body' }, ...(Array.isArray(items) ? items : [])));
}

export function GovernanceTab({ features }: { features: Features }) {
  const { protectedView, overview, updateAutoRecallPatch } = features.session;
  const { confirmCorrectionKey } = features.injection;
  const {
    govOpen, setGovOpen, oplog, contestedItems, contestedBusy, contestedNotice,
    handleResolveContested, handleRollback, loadGovernance,
  } = features.governance;

  const autoCfg = overview?.autoRecall?.config || {};
  const openGov = (id: string, next = true) => setGovOpen((prev) => ({ ...prev, [id]: next }));
  const jumpGov = (id: string) => {
    openGov(id, true);
    if (typeof setTimeout === 'function') {
      setTimeout(() => {
        try {
          const el = typeof document !== 'undefined' ? document.getElementById?.(`mem-gov-${id}`) : null;
          el?.scrollIntoView?.({ block: 'start', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
        } catch {}
      }, 0);
    }
  };

  const gatingCard = h(
    'div',
    { key: 'gate-card', className: 'mem-card' },
    h('strong', null, '自动回忆与隐私开关 (Auto-Recall)'),
    h(
      'div',
      { className: 'mem-actions' },
      h(
        Switch,
        {
          className: `mem-btn ${autoCfg.enabled ? 'mem-btn-primary' : ''}`,
          checked: Boolean(autoCfg.enabled),
          onCheckedChange: (enabled: boolean) => updateAutoRecallPatch({ enabled }),
        },
        `总开关: ${autoCfg.enabled ? '开' : '关'}`,
      ),
      h(
        Switch,
        {
          className: `mem-btn ${autoCfg.paused ? 'mem-btn-active' : ''}`,
          checked: Boolean(autoCfg.paused),
          onCheckedChange: (paused: boolean) => updateAutoRecallPatch({ paused }),
        },
        autoCfg.paused ? '恢复注入' : '暂停注入',
      ),
      h(
        Switch,
        {
          className: `mem-btn ${autoCfg.shadow ? 'mem-btn-active' : ''}`,
          checked: Boolean(autoCfg.shadow),
          onCheckedChange: (shadow: boolean) => updateAutoRecallPatch({ shadow }),
        },
        `影子模式: ${autoCfg.shadow ? '开' : '关'}`,
      ),
      h(
        Switch,
        {
          className: `mem-btn ${autoCfg.privateMode ? 'mem-btn-active' : ''}`,
          checked: Boolean(autoCfg.privateMode),
          onCheckedChange: (privateMode: boolean) => updateAutoRecallPatch({ privateMode }),
          title: '完全静默隐私模式：屏蔽记忆检索、注入与面板展示',
        },
        autoCfg.privateMode ? '私密回合（完全静默）: 开' : '私密回合（完全静默）',
      ),
      h(
        Switch,
        {
          className: `mem-btn ${autoCfg.noTraceMode ? 'mem-btn-active' : ''}`,
          checked: Boolean(autoCfg.noTraceMode),
          onCheckedChange: (noTraceMode: boolean) => updateAutoRecallPatch({ noTraceMode }),
          title: '开启后本回合对话不落盘、不写入长期记忆',
        },
        autoCfg.noTraceMode ? '无痕回合: 开' : '无痕回合',
      ),
    ),
  );

  const contestedCard = h(
    'div',
    { key: 'contested-card', className: 'mem-card', 'data-contested-card': '1' },
    h(
      'div',
      { className: 'mem-card-head' },
      h('strong', null, `24h 争议隔离区${contestedItems.length ? `（${contestedItems.length}）` : ''}`),
      h('button', { type: 'button', className: 'mem-btn', disabled: contestedBusy, onClick: () => loadGovernance() }, '刷新'),
    ),
    contestedNotice && h('div', { className: 'mem-muted', role: 'status' }, contestedNotice),
    contestedItems.length === 0
      ? h('div', { className: 'mem-muted' }, '当前无待复核的 24h 争议隔离记忆')
      : contestedItems.map((item: RecordData) => {
          const itemId = item.id ?? item.mem_id ?? item.target_key;
          const title = item.subject || item.target_key || String(itemId);
          const snippet = item.text || item.content || item.summary || '';
          const reason = item.reason || item.conflict_reason || item.status || '';
          return h(
            'div',
            { key: String(itemId), className: 'mem-card' },
            h(
              'div',
              { className: 'mem-card-head' },
              h(
                'div',
                { style: { display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap', minWidth: 0 } },
                h('span', { className: 'mem-badge' }, '争议隔离'),
                h('strong', { style: { overflowWrap: 'anywhere' } }, title),
              ),
              h(
                'div',
                { className: 'mem-actions' },
                h(
                  'button',
                  {
                    type: 'button',
                    className: 'mem-btn mem-btn-primary',
                    disabled: contestedBusy,
                    onClick: () => handleResolveContested(item, 'restore'),
                  },
                  '恢复生效',
                ),
                h(
                  'button',
                  {
                    type: 'button',
                    className: 'mem-btn mem-btn-danger',
                    disabled: contestedBusy,
                    onClick: () => handleResolveContested(item, 'retire'),
                  },
                  '确认退役',
                ),
              ),
            ),
            snippet && h('div', { style: { whiteSpace: 'pre-wrap', wordBreak: 'break-word' } }, snippet),
            h(
              'div',
              { className: 'mem-muted' },
              `${reason ? `原因: ${reason} · ` : ''}${item.expires_at ? `过期时间: ${formatTime(item.expires_at)}` : `记录时间: ${formatTime(item.updated_at || item.created_at)}`}`,
            ),
          );
        }),
  );

  const auditCards = [
    h(
      'div',
      { key: 'audit', className: 'mem-card' },
      h('strong', null, '健康审计 (Governance Audit)'),
      h(
        'pre',
        { className: 'mem-pre' },
        JSON.stringify(overview?.audit || { ok: true }, null, 2),
      ),
    ),
    h(
      'div',
      { key: 'oplog', className: 'mem-card' },
      h(
        'div',
        { className: 'mem-card-head' },
        h('strong', null, '操作日志 (Oplog)'),
        h('button', { type: 'button', className: 'mem-btn', onClick: () => loadGovernance() }, '刷新日志'),
      ),
      oplog.length === 0
        ? h('div', { className: 'mem-muted' }, '暂无操作日志')
        : oplog.map((op) => {
            const opName = op.op || op.action || 'op';
            const opTarget = op.target || op.target_key || op.id;
            const opReason = op.rationale || op.reason || '';
            return h(
              'div',
              {
                key: op.id,
                style: {
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  borderTop: '1px dashed var(--mem-border)',
                  paddingTop: '6px',
                  gap: '8px',
                },
              },
              h(
                'div',
                { style: { minWidth: 0, wordBreak: 'break-word' } },
                h('span', { className: 'mem-badge', style: { marginRight: '6px' } }, opName),
                h('span', null, opTarget),
                h(
                  'div',
                  { className: 'mem-muted' },
                  `${formatTime(op.created_at || op.ts)}${opReason ? ` · ${opReason}` : ''}`,
                ),
              ),
              op.can_rollback &&
                h(
                  'button',
                  {
                    type: 'button',
                    className: 'mem-btn',
                    onClick: () => handleRollback(op, confirmCorrectionKey === `rollback:${op.id}`),
                  },
                  confirmCorrectionKey === `rollback:${op.id}` ? '确认回滚并修改纠错内容' : '回滚',
                ),
            );
          }),
    ),
  ];

  const govSections = [
    ['gate', '门控', '注入与隐私开关'],
    ['contested', '争议隔离', contestedItems.length ? `${contestedItems.length} 条待复核` : '24h 冲突复核'],
    ['audit', '审计', '健康与操作日志'],
  ];

  const govItems: Record<string, React.ReactNode[]> = {
    gate: [gatingCard],
    contested: protectedView ? [h(LockCard, { key: 'contested-lock', title: '争议隔离区已收起' })] : [contestedCard],
    audit: protectedView ? [h(LockCard, { key: 'audit-lock', title: '操作记录已收起' })] : auditCards,
  };

  return h(
    'div',
    { className: 'mem-gov', 'data-gov-layout': 'sections' },
    h(
      'div',
      { className: 'mem-segnav', role: 'navigation', 'aria-label': '治理分段' },
      govSections.map(([id, label]) => h(
        'button',
        {
          key: `seg_${id}`,
          type: 'button',
          className: `mem-chip ${govOpen[id] ? 'mem-chip-active' : ''}`,
          'aria-pressed': Boolean(govOpen[id]),
          'data-seg': id,
          onClick: () => jumpGov(id),
        },
        label,
      )),
    ),
    ...govSections.map(([id, label, hint]) => h(GovSection, {
      key: `gov_${id}`,
      id,
      title: label,
      hint,
      open: Boolean(govOpen[id]),
      onToggle: openGov,
      items: govItems[id],
    })),
  );
}
