import * as React from 'react';
import type { RecordData } from '../core/api';
import type { Features } from '../store/useFeatures';
import { formatTime, canItemRetire, isColdItem, memoryKindLabel } from '../core/format';
import { renderHighlightedText, SiblingContextBlock } from '../components/HighlightedText';
import { LockCard } from '../components/PanelCards';
import { RelatedMemories } from '../components/RelatedMemories';
import { Dialog } from '../ui/controls/Dialog';

const h = React.createElement;

export function MemoriesTab({ features, wideLayout }: { features: Features; wideLayout: boolean }) {
  const { protectedView, privateMode, debug, overview, callApi, resolvedScheme } = features.session;
  const {
    query, searchQuery, filterType, setFilterType, items, selectedItem, selectedId, setSelectedId,
    editingId, setEditingId, editForm, setEditForm, undoBanner, statusNotice, forgetTarget, setForgetTarget,
    forgetBusy, jumpToMemory, handleSaveEdit, handleUndoRetire, handleUnretire, executeRetire, executeForget,
    reactivateCold,
  } = features.memories;
  const { confirmCorrectionKey, setConfirmCorrectionKey } = features.injection;

  const renderDetailPane = (item: RecordData | null) => {
    if (!item) {
      return h('div', { className: 'mem-detail-pane mem-muted' }, '选择一条记忆查看详情或编辑');
    }
    const itemText = String(item.text ?? '');
    const spans = item.spans ?? null;
    if (isColdItem(item)) {
      return h('div', { className: 'mem-detail-pane' },
        h(
          'div',
          { className: 'mem-card-head', style: { marginBottom: '8px' } },
          h('span', { className: 'mem-badge' }, '冷存档'),
          h('button', {
            type: 'button',
            className: 'mem-btn',
            disabled: item.can_reactivate === false || privateMode,
            onClick: () => reactivateCold(item),
          }, '唤醒回热库'),
        ),
        h('h4', null, item.subject || item.id),
        h('div', { className: 'mem-detail-text' }, renderHighlightedText(itemText, query, spans)));
    }
    const targetKey = String(item.target_key || item.id || '');
    const retirable = canItemRetire(item);
    const isEditing = editingId === item.id;
    return h(
      'div',
      { className: 'mem-detail-pane', 'data-detail-id': String(item.id) },
      h(
        'div',
        { className: 'mem-card-head', style: { marginBottom: '8px' } },
        h('strong', null, item.subject || item.id),
        h(
          'div',
          { className: 'mem-actions' },
          h('span', { className: 'mem-badge' }, (item.requires_correction_confirmation || item.kind === 'correction') ? '纠错🔒' : memoryKindLabel(item.kind, debug)),
          debug && item.importance != null &&
            h('span', { className: 'mem-badge' }, `权重 ${item.importance}/5`),
          !isEditing && retirable &&
            h('button', {
              type: 'button',
              className: 'mem-btn mem-btn-danger',
              onClick: () => setForgetTarget(item),
            }, '永久遗忘'),
        ),
      ),
      isEditing
        ? h(
            'div',
            { style: { display: 'flex', flexDirection: 'column', gap: '8px' } },
            h('input', {
              className: 'mem-input',
              value: editForm.subject,
              placeholder: '主题 / Subject',
              'aria-label': '记忆主题',
              onChange: (e: React.ChangeEvent<HTMLInputElement>) => setEditForm({ ...editForm, subject: e.target.value }),
            }),
            h(
              'select',
              {
                className: 'mem-select',
                value: String(editForm.importance),
                'aria-label': '重要度',
                onChange: (e: React.ChangeEvent<HTMLSelectElement>) =>
                  setEditForm({ ...editForm, importance: parseInt(e.target.value, 10) || 3 }),
              },
              [1, 2, 3, 4, 5].map((lv) =>
                h('option', { key: lv, value: String(lv) }, `重要度 ${lv} / 5`),
              ),
            ),
            h('textarea', {
              className: 'mem-textarea',
              value: editForm.text,
              'aria-label': '记忆内容',
              onChange: (e: React.ChangeEvent<HTMLTextAreaElement>) => setEditForm({ ...editForm, text: e.target.value }),
            }),
            h(
              'div',
              { className: 'mem-actions' },
              h(
                'button',
                { type: 'button', className: 'mem-btn mem-btn-primary', onClick: handleSaveEdit },
                item.kind === 'hot' ? '提交热层提案 (带 SHA 校验)' : '保存',
              ),
              h('button', { type: 'button', className: 'mem-btn', onClick: () => setEditingId(null) }, '取消'),
            ),
          )
        : h(
            'div',
            { style: { display: 'flex', flexDirection: 'column', gap: '8px' } },
            h('div', { className: 'mem-detail-text' }, renderHighlightedText(itemText, query, spans)),
            h(SiblingContextBlock, { siblingContext: item.sibling_context, query }),
            debug && h(
              'div',
              { className: 'mem-muted' },
              `ID: ${item.id} · 目标: ${item.target_type || '-'} · 更新: ${formatTime(item.updated_at)}`,
            ),
            !protectedView && h(RelatedMemories, {
              key: `related_${item.id}`,
              item,
              callApi,
              onJump: jumpToMemory,
            }),
            !item.retired && retirable && h(
              'div',
              { className: 'mem-actions' },
              h('button', {
                type: 'button',
                className: 'mem-btn',
                onClick: () => executeRetire(item, false, `mem:${targetKey}`),
              }, '退役'),
            ),
          ),
    );
  };

  const renderMemoryCard = (item: RecordData) => {
    const targetKey = String(item.target_key || item.id || '');
    const cold = isColdItem(item);
    const retirable = !cold && canItemRetire(item);
    const itemText = String(item.text ?? '');
    const selected = selectedId === item.id;
    const toggleSelect = () => setSelectedId((cur) => (cur === item.id && !wideLayout ? null : item.id));
    return h(
      'div',
      {
        key: item.id,
        className: `mem-card ${selected ? 'mem-card-selected' : ''}`,
        role: 'button',
        tabIndex: 0,
        'aria-expanded': wideLayout ? undefined : selected,
        'aria-pressed': wideLayout ? selected : undefined,
        onClick: toggleSelect,
        onKeyDown: (e) => {
          if (e?.target !== e?.currentTarget) return;
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            toggleSelect();
          }
        },
      },
      h(
        'div',
        { className: 'mem-card-head' },
        h(
          'div',
          { style: { display: 'flex', gap: '6px', alignItems: 'center', flexWrap: 'wrap', minWidth: 0 } },
          h(
            'span',
            { className: 'mem-badge' },
            cold ? '冷存档' : (item.requires_correction_confirmation || item.kind === 'correction') ? '纠错🔒' : memoryKindLabel(item.kind, debug),
          ),
          h('strong', { style: { overflowWrap: 'anywhere' } }, renderHighlightedText(item.subject || targetKey, query)),
        ),
        h(
          'div',
          { className: 'mem-actions', onClick: (e) => e.stopPropagation() },
          cold && h('button', {
            type: 'button',
            className: 'mem-btn',
            disabled: item.can_reactivate === false || privateMode,
            onClick: () => reactivateCold(item),
          }, '唤醒回热库'),
          !cold && !item.retired &&
            item.target_type !== 'chunk' &&
            h(
              'button',
              {
                type: 'button',
                className: 'mem-btn',
                onClick: () => {
                  setSelectedId(item.id);
                  setEditingId(item.id);
                  setEditForm({
                    original: { ...item, index_generation: item.index_generation || overview?.index_generation || null },
                    text: itemText,
                    subject: item.subject || '',
                    kind: item.kind,
                    target_type: item.target_type,
                    importance:
                      Number.isInteger(item.importance) &&
                      item.importance >= 1 &&
                      item.importance <= 5
                        ? item.importance
                        : item.kind === 'correction'
                          ? 5
                          : 3,
                  });
                },
              },
              '编辑',
            ),
          item.retired
            ? item.can_restore !== false && h(
                'button',
                { type: 'button', className: 'mem-btn', onClick: () => handleUnretire(item) },
                '恢复',
              )
            : retirable &&
                h(
                  'button',
                  {
                    type: 'button',
                    className: 'mem-btn',
                    onClick: () => executeRetire(item, false, `mem:${targetKey}`),
                  },
                  '退役',
                ),
          retirable &&
            h(
              'button',
              {
                type: 'button',
                className: 'mem-btn mem-btn-danger',
                onClick: () => setForgetTarget(item),
              },
              '遗忘',
            ),
        ),
      ),
      h(
        'div',
        { style: { whiteSpace: 'pre-wrap', wordBreak: 'break-word' } },
        renderHighlightedText(
          itemText.length > 220 ? `${itemText.slice(0, 220)}…` : itemText,
          query,
          itemText.length <= 220 ? item.spans : null,
        ),
      ),
      h(SiblingContextBlock, { siblingContext: item.sibling_context, query }),
      confirmCorrectionKey === `mem:${targetKey}` &&
        h(
          'div',
          { className: 'mem-confirm-bar', onClick: (e) => e.stopPropagation() },
          h('span', null, '纠错🔒条目退役需二次确认：确认退役？'),
          h(
            'div',
            { className: 'mem-actions' },
            h(
              'button',
              {
                type: 'button',
                className: 'mem-btn mem-btn-danger',
                onClick: () => executeRetire(item, true, `mem:${targetKey}`),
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
  };

  const memoriesList = protectedView
    ? h(LockCard, { title: '私密回合中：记忆已暂时收起', hint: '检索、注入和展示都处于静默，关闭私密锁即可恢复。', label: 'memories' })
    : h(
        'div',
        { className: 'mem-master-detail', 'data-layout': wideLayout ? 'wide' : 'inline' },
        h(
          'div',
          { style: { display: 'flex', flexDirection: 'column', gap: '8px', minWidth: 0 } },
          items.length === 0
            ? h('div', { className: 'mem-muted' }, searchQuery ? '没有找到匹配的记忆，换个关键词试试' : '暂无匹配条目')
            : items.map((item) => (
                !wideLayout && selectedId === item.id
                  ? h(React.Fragment, { key: `${item.id}__wrap` },
                      renderMemoryCard(item),
                      h('div', { className: 'mem-inline-detail', 'data-inline-detail': String(item.id) }, renderDetailPane(item)))
                  : renderMemoryCard(item)
              )),
        ),
        wideLayout && renderDetailPane(selectedItem),
      );

  return h(
    React.Fragment,
    null,
    h(
      'div',
      { className: 'mem-card-head' },
      h(
        'div',
        { className: 'mem-chips', role: 'group', 'aria-label': '记忆筛选' },
        [
          ['all', '全部'],
          ['correction', '纠错🔒'],
          ['chunk', '文档切片'],
          ['hot', '热层'],
          ['retired', '已退役'],
        ].map(([ft, label]) =>
          h(
            'button',
            {
              key: ft,
              type: 'button',
              className: `mem-chip ${filterType === ft ? 'mem-chip-active' : ''}`,
              'aria-pressed': filterType === ft,
              onClick: () => setFilterType(ft),
            },
            label,
          ),
        ),
      ),
    ),
    !protectedView && statusNotice && h('div', { className: 'mem-muted', role: 'status' }, statusNotice),
    !protectedView && undoBanner &&
      h(
        'div',
        { className: 'mem-undo-bar', role: 'status' },
        h('span', null, `已退役「${undoBanner.item.subject || undoBanner.item.target_key}」`),
        h(
          'button',
          { type: 'button', className: 'mem-btn mem-btn-primary', onClick: handleUndoRetire },
          '撤销 (6s)',
        ),
      ),
    memoriesList,
    <Dialog
      open={Boolean(forgetTarget)}
      onClose={() => { if (!forgetBusy) setForgetTarget(null); }}
      scheme={resolvedScheme}
      aria-label="确认永久遗忘"
    >
      <div className="mem-dialog-body">
        <strong>确认永久遗忘此记忆？</strong>
        <p>
          目标：{String(forgetTarget?.subject || forgetTarget?.target_key || forgetTarget?.id || '')}
        </p>
        <p className="mem-muted">
          永久遗忘会彻底清除该条目及其关联索引，此操作不可撤销，且无法通过操作日志回滚。
        </p>
        <div className="mem-dialog-actions">
          <button type="button" className="mem-btn" disabled={forgetBusy} onClick={() => setForgetTarget(null)}>
            取消
          </button>
          <button
            type="button"
            className="mem-btn mem-btn-danger"
            disabled={forgetBusy || !forgetTarget}
            onClick={() => { if (forgetTarget) void executeForget(forgetTarget); }}
          >
            {forgetBusy ? '处理中…' : '确认永久遗忘'}
          </button>
        </div>
      </div>
    </Dialog>,
  );
}
