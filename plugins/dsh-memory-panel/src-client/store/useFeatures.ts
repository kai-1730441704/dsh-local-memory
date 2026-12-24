import * as React from 'react';
import type { Session } from './usePanelSession';
import { useInjection } from './useInjection';
import { useMemories } from './useMemories';
import { useGovernance } from './useGovernance';

export function useFeatures(session: Session) {
  const injection = useInjection(session);
  const memories = useMemories(session, injection);
  const governance = useGovernance(session, injection);
  const { refresh, tab } = session;
  React.useLayoutEffect(() => {
    refresh.current.governance = tab === 'governance' ? governance.loadGovernance : undefined;
  }, [refresh, tab, governance.loadGovernance]);
  return { session, memories, injection, governance };
}

export type Features = ReturnType<typeof useFeatures>;
