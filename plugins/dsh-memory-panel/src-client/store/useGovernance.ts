import * as React from 'react';
import { messageOf, type RecordData } from '../core/api';
import type { Session } from './usePanelSession';
import type { Injection } from './useInjection';

export function useGovernance(session: Session, { setConfirmCorrectionKey }: Injection) {
  const { callApi, tab, setErrorMsg, overview, loadOverview, protectedView, sessionId, requestGenRef, mountedRef } = session;
  const [govOpen, setGovOpen] = React.useState<Record<string, boolean>>({
    gate: true,
    contested: true,
    audit: true,
  });
  const [oplog, setOplog] = React.useState<RecordData[]>([]);
  const [contestedItems, setContestedItems] = React.useState<RecordData[]>([]);
  const [contestedBusy, setContestedBusy] = React.useState(false);
  const [contestedNotice, setContestedNotice] = React.useState('');

  const loadGovernance = React.useCallback(
    async () => {
      if (protectedView) return;
      const epoch = requestGenRef.current;
      try {
        const [op, contestedRes] = await Promise.all([
          callApi('oplog', { limit: 50 }),
          callApi('contested_list', { limit: 50 }).catch(() => ({ supported: false, items: [] })),
        ]);
        if (!mountedRef.current || epoch !== requestGenRef.current || protectedView) return;
        setOplog(Array.isArray(op?.entries) ? op.entries : []);
        setContestedItems(Array.isArray(contestedRes?.items) ? contestedRes.items : []);
      } catch (err) {
        if (mountedRef.current) setErrorMsg(messageOf(err));
      }
    },
    [callApi, protectedView, requestGenRef, mountedRef, setErrorMsg],
  );

  async function handleResolveContested(item: RecordData, decision: 'restore' | 'retire') {
    if (protectedView || contestedBusy) return;
    const epoch = requestGenRef.current;
    setContestedBusy(true);
    setContestedNotice('');
    try {
      const targetId = item.id ?? item.mem_id ?? item.target_key;
      await callApi('contested_resolve', {
        id: targetId,
        mem_id: item.mem_id ?? targetId,
        action: decision,
        resolution: decision,
        session_id: sessionId,
      });
      if (!mountedRef.current || epoch !== requestGenRef.current) return;
      setContestedNotice(decision === 'restore' ? '已恢复该条记忆生效' : '已确认退役该条争议记忆');
      await Promise.all([loadGovernance(), loadOverview()]);
    } catch (err) {
      if (mountedRef.current && epoch === requestGenRef.current) setErrorMsg(messageOf(err));
    } finally {
      if (mountedRef.current) setContestedBusy(false);
    }
  }

  async function handleRollback(op: RecordData, confirmCorrection = false) {
    const oplogId = typeof op === 'object' ? op.id : op;
    const generation = (typeof op === 'object' && op.index_generation) || overview?.index_generation || null;
    try {
      await callApi('rollback', {
        oplog_id: oplogId,
        index_generation: generation,
        confirm_correction: Boolean(confirmCorrection),
      });
      setConfirmCorrectionKey(null);
      await Promise.all([loadGovernance(), loadOverview()]);
    } catch (err) {
      if (String((err as Error)?.message).includes('correction_requires_confirm')) {
        setConfirmCorrectionKey(`rollback:${oplogId}`);
      } else if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }

  React.useEffect(() => {
    if (tab === 'governance') void loadGovernance();
  }, [tab, loadGovernance]);

  return {
    govOpen,
    setGovOpen,
    oplog,
    contestedItems,
    contestedBusy,
    contestedNotice,
    handleResolveContested,
    handleRollback,
    loadGovernance,
  };
}
