import * as React from 'react';
import { Tab, TabList } from '../ui/controls/Tabs';
import { formatTime } from '../core/format';
import { messageOf } from '../core/api';
import type { Features } from '../store/useFeatures';
import { MicroBar } from './PanelCards';

const h = React.createElement;

const retrievalReasons: Record<string, string> = {
  l3_lockout: '已锁定为全文检索',
  gpu_disabled: 'GPU 已禁用',
  embed_timeout: '向量检索超时',
  embed_unavailable: '向量模型不可用',
  rerank_timeout: '重排超时',
  rerank_unavailable: '重排模型不可用',
  hot_path_l1: '重排耗时较长，已缩小候选范围',
  hot_path_l2: '暂时跳过重排',
  hot_path_l3: '向量模型尚未就绪，暂用全文检索',
  index_missing_tables: '检索索引表缺失',
  model_sig_mismatch: '嵌入模型版本变更（需重建向量）',
  dirty_fts: '词法索引待同步',
  index_not_ready: '词法索引未就绪',
  vectors_not_ready: '向量索引未就绪',
};

export const sections = [
  ['memories', '记忆库'],
  ['inject', '注入与热层'],
  ['governance', '治理与日志'],
];

export function Toolbar({ features, setDebug }: { features: Features; setDebug(value: boolean): void }) {
  const { protectedView, privateMode, privacyKnown, debug, overview, updateAutoRecallPatch, callApi,
    setErrorMsg, tab, setTab, errorMsg, loadOverview, mountedRef } = features.session;
  const { query, setQuery, showCreate, setShowCreate, createForm, setCreateForm, submitSearch,
    handleCreateSubmit } = features.memories;
  const { pendingCount } = features.injection;

  async function handleRetryWorker() {
    try {
      await callApi('worker_retry', {});
      if (mountedRef.current) void loadOverview();
      setTimeout(() => {
        if (mountedRef.current) void loadOverview();
      }, 1200);
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }

  const workerState = overview?.state || 'WARMING';
  const retrievalHealth = overview?.retrievalHealth || overview?.retrieval_health || null;
  const retrievalDegraded = workerState === 'READY' && retrievalHealth?.degraded;
  const reason = retrievalHealth?.reason || retrievalHealth?.last_fallback || '检索能力受限';
  const reasonText = Object.hasOwn(retrievalReasons, reason) ? retrievalReasons[reason] : String(reason);
  const degradedReason = overview?.degradedReason || null;
  const autoState = overview?.autoRecall?.state || {};
  const autoCfg = overview?.autoRecall?.config || {};
  const latency = autoState.lastLatencyMs ? `${Math.round(autoState.lastLatencyMs)}ms` : '0ms';

  const l0IndexIssue = Boolean(retrievalDegraded && retrievalHealth?.level === 'L0');
  let statusLabel = `● 就绪 ${latency}`;
  let statusColor = 'var(--mem-ok)';
  if (workerState === 'WARMING') {
    statusLabel = '● 预热中';
    statusColor = 'var(--mem-warn)';
  } else if (workerState === 'DEGRADED') {
    statusLabel = '● 热层降级';
    statusColor = 'var(--mem-danger)';
  } else if (retrievalDegraded) {
    statusLabel = l0IndexIssue ? `● 索引异常 (L0) ${latency}` : `● 降级 ${retrievalHealth.level} ${latency}`;
    statusColor = 'var(--mem-warn)';
  } else if (workerState === 'READY' && retrievalHealth?.level === 'L3') {
    statusLabel = `● 就绪 (L3) ${latency}`;
  } else if (autoCfg.enabled === false) {
    statusLabel = '● 注入关闭';
    statusColor = 'var(--mem-text-muted)';
  } else if (autoCfg.paused) {
    statusLabel = '● 已暂停';
    statusColor = 'var(--mem-text-muted)';
  }

  const hotUsage = overview?.hot_usage || {
    user_bytes: 0,
    user_limit: 8192,
    memory_bytes: 0,
    memory_limit: 17408,
  };

  return h(React.Fragment, null,
    h(
      'div',
      { className: 'mem-l0' },
      h(
        'div',
        { className: 'mem-l0-top' },
        h(
          'span',
          { className: 'mem-status-pill', role: 'status', style: retrievalDegraded ? { color: statusColor } : undefined },
          h('span', { className: 'mem-dot', style: { background: statusColor } }),
          h('span', null, statusLabel),
        ),
        h(
          'div',
          { className: 'mem-actions' },
          h('div', { className: 'mem-view-switch', role: 'group', 'aria-label': '显示方式' },
            ...['简洁视图', '调试数值'].map((label, index) => h('button', {
              type: 'button',
              key: label,
              className: `mem-btn${debug === Boolean(index) ? ' mem-btn-active' : ''}`,
              'aria-pressed': debug === Boolean(index),
              onClick: () => setDebug(Boolean(index)),
            }, label))),
          h(
            'button',
            {
              type: 'button',
              className: `mem-btn mem-lock-toggle${privateMode ? ' mem-btn-active' : ''}`,
              'aria-pressed': privateMode,
              'data-top-private-lock': '1',
              disabled: !privacyKnown,
              title: privateMode ? '私密锁已开：点击恢复记忆展示与注入' : '一键私密：屏蔽记忆检索、注入与面板内容',
              onClick: () => updateAutoRecallPatch({ privateMode: !privateMode }),
            },
            privateMode ? '🔒 私密中' : '私密锁',
          ),
          h(
            'button',
            {
              type: 'button',
              className: `mem-btn ${autoCfg.noTraceMode ? 'mem-btn-active' : ''}`,
              disabled: !privacyKnown,
              onClick: () => updateAutoRecallPatch({ noTraceMode: !autoCfg.noTraceMode }),
              title: '开启后本回合对话正常进行，但本回合内容不落盘、不写入长期记忆',
            },
            autoCfg.noTraceMode ? '无痕回合: 开' : '无痕回合',
          ),
          h(
            'button',
            {
              type: 'button',
              className: 'mem-btn mem-btn-primary',
              disabled: protectedView,
              onClick: () => setShowCreate((v) => !v),
            },
            showCreate ? '收起' : '+ 新建',
          ),
        ),
      ),
      h(
        'div',
        { className: 'mem-bars' },
        h(MicroBar, { label: '用户档案 USER', bytes: hotUsage.user_bytes, limit: hotUsage.user_limit }),
        h(MicroBar, {
          label: '长期记忆 MEMORY',
          bytes: hotUsage.memory_bytes,
          limit: hotUsage.memory_limit,
        }),
      ),
    ),

    retrievalDegraded &&
      h('div', { className: 'mem-degraded-bar', role: 'status' },
        h('span', { style: { overflowWrap: 'anywhere' } },
          l0IndexIssue ? `检索索引异常（L0）：${reasonText}` : `检索已降级至 ${retrievalHealth.level}：${reasonText}`)),

    (workerState === 'DEGRADED' || Boolean(degradedReason)) &&
      h(
        'div',
        { className: 'mem-degraded-bar', role: 'status' },
        h(
          'span',
          null,
          `热层只读降级：${degradedReason || 'Worker 未就绪'}${
            overview?.nextRetryAt ? `（下次重试 ${formatTime(overview.nextRetryAt)}）` : ''
          }`,
        ),
        h('button', { type: 'button', className: 'mem-btn', onClick: handleRetryWorker }, '重试'),
      ),

    !protectedView && showCreate &&
      h(
        'form',
        {
          onSubmit: handleCreateSubmit,
          style: {
            padding: '10px 12px',
            borderBottom: '1px solid var(--mem-border)',
            background: 'var(--mem-bg-elev)',
            color: 'var(--mem-text)',
            display: 'flex',
            flexDirection: 'column',
            gap: '6px',
            maxHeight: '45%',
            overflowY: 'auto',
            flexShrink: 0,
          },
        },
        h(
          'div',
          { className: 'mem-create-grid' },
          h(
            'select',
            {
              className: 'mem-select',
              value: createForm.target_type,
              'aria-label': '写入目标',
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) => setCreateForm({ ...createForm, target_type: e.target.value }),
            },
            h('option', { value: 'memory' }, debug ? '记忆库 (mem_v2.sqlite)' : '记忆库'),
            h('option', { value: 'USER.md' }, '热层提案: USER.md'),
            h('option', { value: 'MEMORY.md' }, '热层提案: MEMORY.md'),
          ),
          h(
            'select',
            {
              className: 'mem-select',
              value: createForm.kind,
              'aria-label': '记忆类型',
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) => {
                const nextKind = e.target.value;
                setCreateForm({
                  ...createForm,
                  kind: nextKind,
                  importance: nextKind === 'correction' ? 5 : 3,
                });
              },
            },
            h('option', { value: 'fact' }, debug ? '事实 fact' : '事实'),
            h('option', { value: 'correction' }, debug ? '纠错🔒 correction' : '纠错🔒'),
            h('option', { value: 'preference' }, debug ? '偏好 preference' : '偏好'),
          ),
          h(
            'select',
            {
              className: 'mem-select',
              value: String(createForm.importance),
              'aria-label': '重要度',
              onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                setCreateForm({
                  ...createForm,
                  importance: parseInt(e.target.value, 10) || 3,
                }),
            },
            [1, 2, 3, 4, 5].map((lv) =>
              h('option', { key: lv, value: String(lv) }, `重要度 ${lv}`),
            ),
          ),
        ),
        h('input', {
          className: 'mem-input',
          placeholder: debug ? '主题 / 标识符 (例如 project_stack、auto-recall)' : '输入记忆主题或关键词',
          'aria-label': '记忆主题',
          value: createForm.subject,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setCreateForm({ ...createForm, subject: e.target.value }),
        }),
        h('textarea', {
          className: 'mem-textarea',
          placeholder: '输入记忆内容（热层目标将自动生成审批提案，不会直接覆写）',
          'aria-label': '记忆内容',
          value: createForm.text,
          required: true,
          onChange: (e: React.ChangeEvent<HTMLTextAreaElement>) => setCreateForm({ ...createForm, text: e.target.value }),
        }),
        h(
          'div',
          { className: 'mem-actions' },
          h('button', { type: 'submit', className: 'mem-btn mem-btn-primary' }, '保存 / 提交提案'),
          h(
            'button',
            { type: 'button', className: 'mem-btn', onClick: () => setShowCreate(false) },
            '取消',
          ),
        ),
      ),

    h(
      'div',
      { className: 'mem-l1' },
      h(
        'div',
        { className: 'mem-search-wrap', role: 'search' },
        h('input', {
          className: 'mem-input',
          type: 'search',
          placeholder: '检索记忆、文档切片或标识符...',
          'aria-label': '检索记忆',
          disabled: protectedView,
          value: protectedView ? '' : query,
          onChange: (e: React.ChangeEvent<HTMLInputElement>) => setQuery(e.target.value),
          onKeyDown: (e) => {
            if (e.key === 'Enter') {
              if (tab !== 'memories') setTab('memories');
              submitSearch();
            }
          },
        }),
        tab === 'memories' && h('button', { type: 'button', className: 'mem-btn', onClick: submitSearch }, '搜索'),
      ),
      <TabList className="mem-tabs" aria-label="记忆面板分区">
        {sections.map(([key, label]) => (
          <Tab key={key} value={key} className={tab === key ? 'mem-tab mem-tab-active' : 'mem-tab'}>
            {label}{key === 'inject' && pendingCount > 0 ? <span className="mem-tab-badge">{pendingCount}</span> : null}
          </Tab>
        ))}
      </TabList>,
    ),
    errorMsg &&
      h(
        'div',
        { className: 'mem-confirm-bar', role: 'alert', style: { margin: '8px 12px 0' } },
        h('span', { style: { overflowWrap: 'anywhere' } }, `操作异常：${errorMsg}`),
        h('button', { type: 'button', className: 'mem-btn', onClick: () => setErrorMsg('') }, '关闭'),
      ),
  );
}
