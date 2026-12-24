import * as React from 'react';
import { messageOf, type RecordData } from '../core/api';
import type { Session } from './usePanelSession';

export function useInjection(session: Session) {
  const { callApi, tab, overview, setErrorMsg, requestGenRef, protectedView, mountedRef, loadOverview } = session;
  const [confirmCorrectionKey, setConfirmCorrectionKey] = React.useState<string | null>(null);
  const [confirmRejectId, setConfirmRejectId] = React.useState<string | null>(null);
  const [tracesData, setTracesData] = React.useState<RecordData>({ traces: [], config: {}, state: {} });
  const [proposals, setProposals] = React.useState<RecordData[]>([]);
  const loadTraces = React.useCallback(async () => {
    const epoch = requestGenRef.current;
    try {
      const data = await callApi('recall_traces', {});
      if (mountedRef.current && epoch === requestGenRef.current && !protectedView) {
        setTracesData(data || { traces: [], config: {}, state: {} });
      }
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }, [callApi]);

  const loadProposals = React.useCallback(async () => {
    if (protectedView) return;
    const epoch = requestGenRef.current;
    try {
      const data = await callApi('hot_proposals', {});
      if (mountedRef.current && epoch === requestGenRef.current) setProposals(data?.proposals || []);
    } catch (err) {
      if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }, [callApi]);
  async function handleProposalAction(action: string, proposal: RecordData) {
    const proposalId = proposal.id;
    const generation =
      (typeof proposal === 'object' && proposal.index_generation) || overview?.index_generation || null;
    const key = `apply:${proposalId}`;
    const confirmCorrection = confirmCorrectionKey === key;
    if (action === 'apply' && proposal?.requires_correction_confirmation && !confirmCorrection) {
      setConfirmCorrectionKey(key);
      return;
    }
    try {
      await callApi(action === 'apply' ? 'hot_apply' : 'hot_reject', {
        proposal_id: proposalId,
        index_generation: generation,
        ...(action === 'apply' ? { confirm_correction: confirmCorrection } : {}),
      });
      setConfirmCorrectionKey(null);
      await Promise.all([loadProposals(), loadOverview()]);
    } catch (err) {
      if (action === 'apply' && String((err as Error)?.message).includes('correction_requires_confirm')) {
        setConfirmCorrectionKey(key);
      } else if (mountedRef.current) setErrorMsg(messageOf(err));
    }
  }
  const pendingCount = proposals.filter((p) => p.status === 'pending').length;
  React.useEffect(() => {
    if (protectedView) return;
    if (tab === 'inject' || tab === 'governance') void loadTraces();
    if (tab === 'inject') void loadProposals();
  }, [tab, protectedView, loadTraces, loadProposals]);
  return { confirmCorrectionKey, setConfirmCorrectionKey, confirmRejectId, setConfirmRejectId,
    tracesData, proposals, loadTraces, loadProposals, pendingCount, handleProposalAction };
}
export type Injection = ReturnType<typeof useInjection>;
