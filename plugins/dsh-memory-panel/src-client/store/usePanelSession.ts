import { useCallback, useEffect, useLayoutEffect, useReducer, useRef, useState } from 'react';
import { createSseHub, useSseSubscription } from '../ui/subscriptions';
import { createThemeBridge, useResolvedTheme, type ThemeBridge } from '../ui/theme';
import { callMemoryPanelApi, readOverview, shieldedReply, messageOf, type Connection, type RecordData, type PanelApi } from '../core/api';

export { createThemeBridge };

export interface PanelProps {
  connection: Connection;
  themeSource?: ThemeBridge;
  sessionId?: string;
  activeSessionId?: string;
  focusedSession?: { getId(): string | undefined; subscribe(listener: (id: string) => void): () => void };
}

export function useSelection(props: PanelProps) {
  const [focusedSessionId, setFocusedSessionId] = useState(() => props.focusedSession?.getId());
  useEffect(() => {
    const source = props.focusedSession;
    if (!source) return;
    setFocusedSessionId(source.getId());
    return source.subscribe(setFocusedSessionId);
  }, [props.focusedSession]);
  const sessionId = props.sessionId || props.activeSessionId || focusedSessionId || 'desktop';
  return {
    sessionId,
    resolvedScheme: useResolvedTheme(props.themeSource),
  };
}

interface Privacy {
  phase: 'unknown' | 'public' | 'private';
  generation: number;
  overview: RecordData | null;
  error: string;
}

const initial: Privacy = { phase: 'unknown', generation: 0, overview: null, error: '' };
type PrivacyAction = { generation: number; overview: RecordData | null; error: string } | { generation: number; message: string };

function privacyPhase(overview: RecordData | null) {
  return !overview ? 'unknown' : overview.privateMode || overview.shielded ? 'private' : 'public';
}

function reducePrivacy(state: Privacy, action: PrivacyAction): Privacy {
  if (action.generation < state.generation) return state;
  if ('message' in action) return { ...state, error: action.message };
  const { overview, generation, error } = action;
  const phase = privacyPhase(overview);
  return { generation, phase, overview, error: error || (generation === state.generation ? state.error : '') };
}

const stream = (event: string) => createSseHub<RecordData>('/dsh-mem/events', { event });
const privacyEvents = stream('mood');
const memoryEvents = stream('memory');

interface Refresh {
  governance?(): Promise<void>;
}

export function usePanelSession(connection: Connection, sessionId: string) {
  const [privacy, dispatch] = useReducer(reducePrivacy, initial);
  const requestGenRef = useRef(0);
  const overviewSeq = useRef(0);
  const phaseRef = useRef(initial.phase);
  const refresh = useRef<Refresh>({});
  const alive = useRef(false);
  const changingPrivacy = useRef(false);
  const refreshTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const transition = useCallback((overview: RecordData | null, error = '') => {
    const phase = privacyPhase(overview);
    if (phase !== phaseRef.current || phase === 'unknown') {
      requestGenRef.current++;
      phaseRef.current = phase;
      refresh.current = {};
    }
    dispatch({ generation: requestGenRef.current, overview, error });
  }, []);

  const loadOverview = useCallback(async () => {
    if (!alive.current || changingPrivacy.current) return;
    const seq = ++overviewSeq.current;
    const generation = requestGenRef.current;
    const current = () => alive.current && seq === overviewSeq.current && generation === requestGenRef.current;
    try {
      const result = await callMemoryPanelApi(connection, 'overview', { session_id: sessionId });
      if (current()) transition(readOverview(result, sessionId));
    } catch (error) {
      if (current()) transition(null, messageOf(error));
    }
  }, [connection, sessionId, transition]);

  useLayoutEffect(() => {
    alive.current = true;
    void loadOverview();
    return () => {
      alive.current = false;
      overviewSeq.current++;
      requestGenRef.current++;
    };
  }, [loadOverview]);

  const { generation, overview, phase } = privacy;
  const setErrorMsg = useCallback((message: string) => {
    if (alive.current && requestGenRef.current === generation) dispatch({ generation, message });
  }, [generation]);

  const protectedView = phase !== 'public';
  const callApi = useCallback<PanelApi>(async (endpoint, payload = {}) => {
    const current = () => alive.current && requestGenRef.current === generation;
    if (!current()) throw new Error('会话已切换');
    const result = await callMemoryPanelApi(connection, endpoint, {
      session_id: sessionId,
      ...payload,
      privateMode: protectedView || payload.privateMode === true,
    });
    if (!current()) throw new Error('会话已切换');
    if (!protectedView && (result?.shielded || result?.workLocked ||
        (result?.redacted && result.supported !== false))) {
      transition({ session_id: sessionId, shielded: true });
      throw new Error('隐私保护中');
    }
    return result;
  }, [connection, sessionId, generation, protectedView, transition]);

  const updateAutoRecallPatch = async (patch: RecordData) => {
    if (changingPrivacy.current || generation !== requestGenRef.current) return;
    changingPrivacy.current = true;
    overviewSeq.current++;
    if (patch.privateMode || patch.noTraceMode) transition(null);
    let failure = '';
    try {
      await callMemoryPanelApi(connection, 'auto_recall_config', patch);
    } catch (error) {
      failure = messageOf(error);
    } finally {
      changingPrivacy.current = false;
    }
    await loadOverview();
    if (alive.current && failure) dispatch({ generation: requestGenRef.current, message: failure });
  };

  const onMessage = (event: string, data: RecordData) => {
    if (data?.sessionId && !['*', sessionId].includes(data.sessionId)) return;
    const locked = data?.privateMode || shieldedReply(data) || data?.mode === 'off';
    if (event === 'mood' || data?.reason === 'private_mode' || locked) {
      if (locked) transition(null);
      void loadOverview();
    }
    clearTimeout(refreshTimer.current);
    refreshTimer.current = setTimeout(() => { void refresh.current.governance?.(); }, 10);
  };
  useSseSubscription(privacyEvents, data => onMessage('mood', data));
  useSseSubscription(memoryEvents, data => onMessage('memory', data));

  useEffect(() => {
    let inflight = false;
    const poll = async () => {
      if (document.hidden || inflight) return;
      inflight = true;
      try { await Promise.all([loadOverview(), refresh.current.governance?.()]); }
      finally { inflight = false; }
    };
    const interval = setInterval(poll, 8000);
    document.addEventListener('visibilitychange', poll);
    return () => {
      clearInterval(interval);
      clearTimeout(refreshTimer.current);
      document.removeEventListener('visibilitychange', poll);
    };
  }, [loadOverview]);

  return {
    overview,
    generation,
    callApi,
    protectedView,
    privacyKnown: phase !== 'unknown',
    privateMode: Boolean(overview?.privateMode),
    shielded: Boolean(overview?.shielded),
    sessionId,
    refresh,
    errorMsg: privacy.error,
    setErrorMsg,
    loadOverview,
    updateAutoRecallPatch,
    requestGenRef,
  };
}

export type Session = ReturnType<typeof usePanelSession> & ReturnType<typeof useSelection> & {
  tab: string;
  setTab(tab: string): void;
  debug: boolean;
  mountedRef: { current: boolean };
};
