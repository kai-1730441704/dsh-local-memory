import * as React from 'react';
import { TabsRoot, TabPanel } from './ui/controls/Tabs';
import { SkeletonBlock } from './components/PanelCards';
import { Toolbar, sections } from './components/Toolbar';
import { useFeatures } from './store/useFeatures';
import { usePanelSession, useSelection, type PanelProps } from './store/usePanelSession';
import { MemoriesTab } from './tabs/MemoriesTab';
import { InjectTab } from './tabs/InjectTab';
import { GovernanceTab } from './tabs/GovernanceTab';

declare const CSS_VERSION: string;

function useNavigation() {
  const [tab, setTab] = React.useState('memories');
  const [debug, setDebug] = React.useState(false);
  return { tab, setTab, debug, setDebug };
}

type Navigation = ReturnType<typeof useNavigation> & ReturnType<typeof useSelection>;

export function MemoryPanel(props: PanelProps) {
  const selection = useSelection(props);
  const navigation = useNavigation();
  return <SessionRoot key={selection.sessionId} connection={props.connection} {...selection} {...navigation} />;
}

function SessionRoot({ connection, ...navigation }: Navigation & Pick<PanelProps, 'connection'>) {
  const session = usePanelSession(connection, navigation.sessionId);
  return <PanelContent key={session.generation} {...navigation} {...session} />;
}

function PanelContent(props: Navigation & ReturnType<typeof usePanelSession>) {
  const { resolvedScheme, debug, privateMode, privacyKnown, tab, setTab, setDebug } = props;
  const mountedRef = React.useRef(true);
  React.useLayoutEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  const features = useFeatures({ ...props, mountedRef });
  const rootRef = React.useRef<HTMLDivElement>(null);
  const [wideLayout, setWideLayout] = React.useState(false);
  React.useEffect(() => {
    const el = rootRef.current;
    if (!el || typeof ResizeObserver !== 'function') return undefined;
    const ro = new ResizeObserver((entries) => {
      const w = Number(entries?.[entries.length - 1]?.contentRect?.width || 0);
      setWideLayout(w >= 720);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  function activePanel() {
    if (!privacyKnown) return <SkeletonBlock lines={4} />;
    switch (tab) {
      case 'memories': return <MemoriesTab features={features} wideLayout={wideLayout} />;
      case 'inject': return <InjectTab features={features} />;
      case 'governance': return <GovernanceTab features={features} />;
      default: return <MemoriesTab features={features} wideLayout={wideLayout} />;
    }
  }

  return (
    <div ref={rootRef} className="mem-root" data-css-version={CSS_VERSION} data-view={debug ? 'debug' : 'simple'}
      data-dsh-theme={resolvedScheme} data-theme={resolvedScheme} data-color-scheme={resolvedScheme}
      data-private={privateMode ? '1' : undefined} style={{ colorScheme: resolvedScheme }}>
      <div className="dsh-scope mem-dsh" data-dsh-theme={resolvedScheme} style={{ display: 'contents' }}>
        <TabsRoot value={tab} onValueChange={setTab}>
          <Toolbar features={features} setDebug={setDebug} />
          <div className="mem-body">
            {sections.map(([key]) => (
              <TabPanel key={key} value={key} className="mem-tab-panel">
                {key === tab && activePanel()}
              </TabPanel>
            ))}
          </div>
        </TabsRoot>
      </div>
    </div>
  );
}
