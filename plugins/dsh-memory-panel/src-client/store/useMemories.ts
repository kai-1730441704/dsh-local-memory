import * as React from 'react';
import { messageOf, type RecordData } from '../core/api';
import { forgetNotice, type Session } from './usePanelSession';
import type { Injection } from './useInjection';
import { canItemRetire } from '../core/format';

export function useMemories(session: Session, injection: Injection) {
  const { loadProposals, setConfirmCorrectionKey } = injection;
  const { callApi, tab, setTab, privateMode, overview, loadOverview, sessionId, setErrorMsg,
    requestGenRef, protectedView, mountedRef } = session;
  const searchSeqRef = React.useRef(0);
  const undoTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null);
  const [query, setQuery] = React.useState('');
  const [filterType, setFilterType] = React.useState('all');
  const [items, setItems] = React.useState<RecordData[]>([]);
  const [selectedId, setSelectedId] = React.useState<string | number | null>(null);
  const [statusNotice, setStatusNotice] = React.useState('');
  const [forgetTarget, setForgetTarget] = React.useState<RecordData | null>(null);
  const [forgetBusy, setForgetBusy] = React.useState(false);

  const selectedItem = React.useMemo(
    () => items.find((x) => x.id === selectedId) || null,
    [items, selectedId],
  );

  const [editingId, setEditingId] = React.useState<string | number | null>(null);
  const [editForm, setEditForm] = React.useState<RecordData>({
    text: '',
    subject: '',
    kind: 'fact',
    target_type: 'memory',
    importance: 3,
  });

  const [showCreate, setShowCreate] = React.useState(false);
  const [createForm, setCreateForm] = React.useState({
    target_type: 'memory',
    kind: 'fact',
    subject: '',
    text: '',
    importance: 3,
  });

  const [undoBanner, setUndoBanner] = React.useState<RecordData | null>(null);

  const [searchQuery, setSearchQuery] = React.useState('');
  const pendingJumpRef = React.useRef(false);
  React.useEffect(() => () => { if (undoTimerRef.current) clearTimeout(undoTimerRef.current); }, []);
  const searchRef = React.useRef({ q: searchQuery, filterType, sessionId, protectedView });
  searchRef.current = React.useMemo(
    () => ({ q: searchQuery, filterType, sessionId, protectedView }),
    [searchQuery, filterType, sessionId, protectedView],
  );

  const loadSearch = React.useCallback(
    async () => {
      const scope = searchRef.current;
      if (scope.protectedView) return;
      const seq = ++searchSeqRef.current;
      try {
        const data = await callApi('search', {
          q: scope.q,
          filter_type: scope.filterType,
          limit: 80,
          session_id: scope.sessionId,
        });
        if (!mountedRef.current || seq !== searchSeqRef.current || scope !== searchRef.current) return;
        const list = Array.isArray(data?.items) ? data.items : [];
        setItems(list);
        if (pendingJumpRef.current) {
          pendingJumpRef.current = false;
          if (list[0]) setSelectedId(list[0].id);
        }
      } catch (err) {
        if (!mountedRef.current || seq !== searchSeqRef.current || scope !== searchRef.current) return;
        setErrorMsg(messageOf(err));
      }
    },
    [callApi],
  );

  async function reactivateCold(item: RecordData) {
    if (protectedView || item.can_reactivate === false) return;
    const epoch = requestGenRef.current;
    try {
      const result = await callApi('memory_reactivate_cold', {
        archive_id: Number(item.archive_id ?? String(item.id).slice(5)),
        session_id: sessionId,
        privateMode,
      });
      if (!mountedRef.current || epoch !== requestGenRef.current || protectedView) return;
      setStatusNotice(result?.queued ? '已加入唤醒队列，稍后刷新即可在热库查看。' : '该条目暂时无法唤醒。');
      await loadSearch();
    } catch (err) {
      if (mountedRef.current && epoch === requestGenRef.current) setErrorMsg(messageOf(err));
    }
  }

  React.useEffect(() => {
    const timer = setTimeout(() => setSearchQuery(query), 300);
    return () => clearTimeout(timer);
  }, [query]);

  React.useEffect(() => {
    if (tab === 'memories') void loadSearch();
  }, [tab, loadSearch, searchQuery, filterType, sessionId, protectedView]);

  async function handleCreateSubmit(e: React.FormEvent) {
    e.preventDefault();
    try {
      await callApi('edit', {
        ...createForm,
        importance: Math.max(1, Math.min(5, Number(createForm.importance) || 3)),
      });
      if (!mountedRef.current) return;
      setShowCreate(false);
      setCreateForm({
        target_type: 'memory',
        kind: 'fact',
        subject: '',
        text: '',
        importance: 3,
      });
      await Promise.all([loadSearch(), loadProposals(), loadOverview()]);
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }

  async function handleSaveEdit() {
    const item = editForm.original;
    if (!item || protectedView) return;
    const isHot =
      item.kind === 'hot' ||
      item.target_type === 'USER.md' ||
      item.target_type === 'MEMORY.md';
    const payload: RecordData = {
      id: item.id,
      target_type: editForm.target_type || item.target_type,
      kind: editForm.kind || item.kind,
      subject: editForm.subject,
      text: editForm.text,
      importance: Math.max(1, Math.min(5, parseInt(editForm.importance, 10) || 3)),
    };
    if (isHot) {
      payload.file_sha256 = item.file_sha256 ?? null;
      payload.section_sha256 = item.section_sha256 ?? null;
      if (item.byte_start != null) payload.byte_start = item.byte_start;
      if (item.byte_end != null) payload.byte_end = item.byte_end;
    } else {
      if (item.edit_revision) payload.edit_revision = item.edit_revision;
      payload.index_generation = item.index_generation;
      if (item.requires_correction_confirmation || item.kind === 'correction') {
        payload.confirm_correction = true;
      }
    }
    try {
      await callApi('edit', payload);
      if (!mountedRef.current) return;
      setEditingId(null);
      await Promise.all([loadSearch(), loadProposals(), loadOverview()]);
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }

  async function executeRetire(item: RecordData, confirmCorrection = false, confirmContextKey: string | null = null) {
    const epoch = requestGenRef.current;
    if (protectedView || !canItemRetire(item)) return;
    const targetKey = String(item.target_key || item.id || '');
    const keyForConfirm = confirmContextKey || targetKey;

    const needsConfirm = Boolean(item.requires_correction_confirmation || item.kind === 'correction');
    if (needsConfirm && !confirmCorrection) {
      setConfirmCorrectionKey(keyForConfirm);
      return;
    }

    setConfirmCorrectionKey(null);
    setItems((prev) => prev.filter((x) => x.id !== item.id));
    if (selectedId === item.id) setSelectedId(null);

    try {
      await callApi('retire', {
        target_type: item.target_type || item.kind || 'memory',
        target_key: targetKey,
        target_revision: item.target_revision || null,
        index_generation: item.index_generation || overview?.index_generation || null,
        reason: 'Retired via sidebar',
        confirm_correction: Boolean(confirmCorrection),
      });
      if (!mountedRef.current || epoch !== requestGenRef.current || protectedView) return;
      if (undoTimerRef.current) clearTimeout(undoTimerRef.current);
      setUndoBanner({ item });
      undoTimerRef.current = setTimeout(() => {
        if (mountedRef.current) setUndoBanner(null);
      }, 6000);
      void loadOverview();
    } catch (err) {
      if (mountedRef.current) {
        setErrorMsg(messageOf(err));
        void loadSearch();
      }
    }
  }

  async function executeForget(item: RecordData) {
    const epoch = requestGenRef.current;
    if (protectedView || !canItemRetire(item) || forgetBusy) return;
    const targetKey = String(item.target_key || item.id || '');
    setForgetBusy(true);
    try {
      const receipt = await callApi('forget', {
        target_type: item.target_type || item.kind || 'memory',
        target_key: targetKey,
        target_revision: item.target_revision || null,
        index_generation: item.index_generation || overview?.index_generation || null,
        reason: 'Permanently forgotten via sidebar',
        confirm_permanent: true,
        confirm_correction: Boolean(item.requires_correction_confirmation || item.kind === 'correction'),
      });
      if (!mountedRef.current || epoch !== requestGenRef.current) return;
      setForgetTarget(null);
      setItems((prev) => prev.filter((x) => x.id !== item.id));
      if (selectedId === item.id) setSelectedId(null);
      if (editingId === item.id) setEditingId(null);
      setStatusNotice(forgetNotice(receipt) || '已永久遗忘');
      await loadOverview();
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    } finally {
      if (mountedRef.current) setForgetBusy(false);
    }
  }

  const jumpToMemory = (kw: string) => {
    const next = String(kw || '').trim();
    if (!next) return;
    pendingJumpRef.current = true;
    setTab('memories');
    setSelectedId(null);
    setEditingId(null);
    setQuery(next);
    setSearchQuery(next);
  };

  const submitSearch = () => {
    if (query === searchQuery) void loadSearch();
    else setSearchQuery(query);
  };

  async function handleUnretire(item: RecordData, undo = false) {
    try {
      await callApi('unretire', {
        target_type: item.target_type || item.kind || 'memory',
        target_key: String(item.target_key || item.id || ''),
        index_generation: item.index_generation || overview?.index_generation || null,
        reason: undo ? 'Undo retire within 6s window' : 'Restored from retired filter',
      });
      await Promise.all([loadSearch(), loadOverview()]);
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }

  async function handleUndoRetire() {
    if (!undoBanner) return;
    const { item } = undoBanner;
    if (undoTimerRef.current) {
      clearTimeout(undoTimerRef.current);
      undoTimerRef.current = null;
    }
    setUndoBanner(null);
    await handleUnretire(item, true);
  }

  return {
    query,
    setQuery,
    searchQuery,
    filterType,
    setFilterType,
    items,
    selectedItem,
    selectedId,
    setSelectedId,
    editingId,
    setEditingId,
    editForm,
    setEditForm,
    showCreate,
    setShowCreate,
    createForm,
    setCreateForm,
    undoBanner,
    statusNotice: statusNotice || session.forgetStatus,
    setStatusNotice,
    forgetTarget,
    setForgetTarget,
    forgetBusy,
    jumpToMemory,
    submitSearch,
    handleCreateSubmit,
    handleSaveEdit,
    handleUndoRetire,
    handleUnretire,
    executeRetire,
    executeForget,
    reactivateCold,
  };
}
