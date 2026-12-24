import * as React from 'react';
import { createThemeBridge, type PanelProps } from './store/usePanelSession';
import type { RecordData } from './core/api';
import { MemoryPanel } from './MemoryPanel';

const h = React.createElement;
const PANEL_ID = 'memory';
const NS = 'memory.panel';
const zh = { panel: '记忆' };
const en = { panel: 'Memory' };

function optionalService(c: RecordData, name: string) {
  if (!c || typeof c !== 'object') return null;
  if (typeof c.get === 'function') return c.get(name) ?? null;
  return name in c ? (c[name] ?? null) : null;
}

function canInject(c: RecordData) {
  return Boolean(c && typeof c === 'object' && 'inject' in c && typeof c.inject === 'function');
}

type IconProps = { size?: number; active?: boolean };

function MemoryIcon(props: IconProps) {
  const size = (props && props.size) || 18;
  const active = !!(props && props.active);
  return h('svg', {
    viewBox: '0 0 24 24',
    width: size,
    height: size,
    'aria-hidden': true,
    style: { display: 'block', color: 'currentColor', opacity: active ? 1 : 0.78 },
  },
  h('circle', { cx: 12, cy: 12, r: 9.2, fill: 'none', stroke: 'currentColor', strokeWidth: 1.5, opacity: active ? 0.95 : 0.6 }),
  h('circle', { cx: 12, cy: 12, r: 5.4, fill: 'none', stroke: 'currentColor', strokeWidth: 1.2, opacity: 0.45 }),
  h('circle', { cx: 12, cy: 12, r: 2.3, fill: 'currentColor' }),
  h('circle', { cx: 18.2, cy: 6.6, r: 1.25, fill: 'currentColor', opacity: 0.9 }),
  h('circle', { cx: 6.2, cy: 16.4, r: 1.05, fill: 'currentColor', opacity: 0.8 }));
}

export default {
  inject: ['slots', 'locale', 'connection'],
  apply(ctx: RecordData) {
    ctx.effect?.(() => ctx.locale?.register(NS, { zh, en }), 'memory-panel: dictionaries');
    const t = ctx.locale ? ctx.locale.bind(NS) : (key: string) => (zh as Record<string, string>)[key] ?? key;
    const themeSource = createThemeBridge(ctx);

    const listeners = new Set<(id: string) => void>();
    let lastFocusedSession: string | undefined;
    const focusedSession = {
      getId: () => lastFocusedSession,
      subscribe(listener: (id: string) => void) {
        listeners.add(listener);
        return () => { listeners.delete(listener); };
      },
    };
    const bindSessionsStore = (store: RecordData, hostEffect: ((setup: () => () => void) => void) | null) => {
      if (!store) return undefined;
      const isChatSid = (sid: unknown) => typeof sid === 'string' && Boolean(sid.trim());
      const sync = () => {
        const sessions: RecordData[] = Object.values(store.getSnapshot().byId || {});
        const active = sessions.find((session) => (session.retainedBy?.mainView ?? 0) > 0 && isChatSid(session.id));
        const fallbackChat = !active && !lastFocusedSession
          ? sessions.find((session) => isChatSid(session.id))
          : null;
        const id = active?.id || fallbackChat?.id;
        if (!id || id === lastFocusedSession) return;
        lastFocusedSession = id;
        for (const listener of listeners) listener(id);
      };
      sync();
      if (hostEffect) {
        hostEffect(() => store.subscribe(sync));
        return;
      }
      return store.subscribe(sync);
    };
    const directSessions = optionalService(ctx, 'sessions');
    if (directSessions?.list) {
      bindSessionsStore(directSessions.list, typeof ctx.effect === 'function' ? ctx.effect.bind(ctx) : null);
    } else if (canInject(ctx)) {
      ctx.inject(['sessions'], (sessionCtx: RecordData) => {
        const svc = optionalService(sessionCtx, 'sessions');
        return bindSessionsStore(svc?.list, typeof sessionCtx?.effect === 'function' ? sessionCtx.effect.bind(sessionCtx) : null);
      });
    }

    ctx.slots.inject('sidebar.panellist', () => ctx.slots.register({
      name: 'sidebar.panellist',
      id: PANEL_ID,
      order: 15,
      locale: NS,
      label: () => t('panel'),
    }, MemoryIcon));

    ctx.slots.inject('main', () => ctx.slots.register({
      name: 'main',
      key: PANEL_ID,
      locale: NS,
    }, (props: Partial<PanelProps> = {}) => h(MemoryPanel, {
      ...props,
      connection: props.connection || ctx.connection,
      focusedSession,
      themeSource,
    })));
  },
};
