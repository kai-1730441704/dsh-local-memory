import { useSyncExternalStore } from 'react';

export type Scheme = 'light' | 'dark';
type Listener = (scheme: Scheme) => void;
type Snapshot = { active?: { colorScheme?: unknown } } | null | undefined;
type Cleanup = void | (() => void) | { dispose(): void };

interface Services {
  theme: { getTheme(): Snapshot };
  on: (name: 'theme/change', change: (snapshot: Snapshot) => void) => Cleanup;
  effect: (setup: () => () => void, name: string) => Cleanup;
  inject: (names: string[], bind: (ctx: unknown) => void) => Cleanup;
}

export interface ThemeBridge {
  getScheme(): Scheme;
  isAuthoritative(): boolean;
  subscribe(listener: Listener): () => void;
}

function optionalService<K extends keyof Services>(ctx: unknown, key: K): Services[K] | undefined {
  if (!ctx || typeof ctx !== 'object') return;
  try {
    const host = ctx as Partial<Services> & { get?(name: K): Services[K] };
    const value = key in host ? (host as Partial<Services>)[key] : undefined;
    if (typeof value === 'function') return value.bind(host) as Services[K];
    return value ?? host.get?.(key);
  } catch {
    return undefined;
  }
}

function dispose(cleanup: Cleanup) {
  if (typeof cleanup === 'function') cleanup();
  else cleanup?.dispose?.();
}

export function normalizeScheme(value: unknown): Scheme | null {
  return value === 'dark' || value === 'light' ? value : null;
}

function mediaQuery() {
  try {
    return globalThis.window?.matchMedia?.('(prefers-color-scheme: dark)');
  } catch {
    return undefined;
  }
}

export function detectDomOrMediaScheme(media?: MediaQueryList): Scheme {
  const body = globalThis.document?.body;
  const root = globalThis.document?.documentElement;
  if (body?.hasAttribute('data-ds-dark-theme')) return 'dark';
  return normalizeScheme(body?.getAttribute('data-theme'))
    ?? normalizeScheme(body?.getAttribute('data-color-scheme'))
    ?? normalizeScheme(root?.getAttribute('data-ds-theme-source'))
    ?? normalizeScheme(root?.getAttribute('data-theme'))
    ?? normalizeScheme(root?.getAttribute('data-color-scheme'))
    ?? ((media ?? mediaQuery())?.matches ? 'dark' : 'light');
}

export function createThemeBridge(ctx?: unknown): ThemeBridge {
  const listeners = new Set<Listener>();
  let current = detectDomOrMediaScheme();
  let authoritative = false;
  let media: MediaQueryList | undefined;
  let observer: MutationObserver | undefined;
  let stopHost: (() => void) | undefined;

  function emit(scheme: Scheme) {
    if (current === scheme) return;
    current = scheme;
    for (const notify of listeners) notify(scheme);
  }

  function syncFallback() {
    if (!authoritative && listeners.size) emit(detectDomOrMediaScheme(media));
  }

  function stopFallback() {
    if (media?.removeEventListener) media.removeEventListener('change', syncFallback);
    else media?.removeListener?.(syncFallback);
    observer?.disconnect();
    media = observer = undefined;
  }

  function startFallback() {
    media = mediaQuery();
    if (media?.addEventListener) media.addEventListener('change', syncFallback);
    else media?.addListener?.(syncFallback);
    const doc = globalThis.document;
    const Observer = globalThis.MutationObserver ?? doc?.defaultView?.MutationObserver;
    if (doc && Observer) {
      observer = new Observer(syncFallback);
      const attributeFilter = ['data-ds-dark-theme', 'data-ds-theme-source', 'data-theme', 'data-color-scheme'];
      for (const node of [doc.documentElement, doc.body]) {
        if (node) observer.observe(node, { attributes: true, attributeFilter });
      }
    }
    syncFallback();
  }

  function applySnapshot(snapshot: Snapshot) {
    const scheme = normalizeScheme(snapshot?.active?.colorScheme);
    if (!scheme) return;
    authoritative = true;
    stopFallback(); // Even a matching snapshot transfers authority to the host.
    emit(scheme);
  }

  function readTheme(service?: Services['theme']) {
    try { applySnapshot(service?.getTheme()); } catch { /* Service may still be starting. */ }
  }

  function startHost() {
    let active = true;
    let bound = false;
    let injection: Cleanup;
    let effect: Cleanup;
    let subscription: Cleanup;
    const unsubscribe = () => {
      const previous = subscription;
      subscription = undefined;
      dispose(previous);
    };

    function bind(host: unknown) {
      if (!active || bound) return;
      const theme = optionalService(host, 'theme');
      if (typeof theme?.getTheme !== 'function') return;
      bound = true;
      readTheme(theme);
      const on = optionalService(host, 'on');
      if (!on) return;
      const setup = () => {
        if (active) subscription = on('theme/change', snapshot => {
          if (active) applySnapshot(snapshot);
        });
        return unsubscribe;
      };
      const runEffect = optionalService(host, 'effect');
      if (runEffect) effect = runEffect(setup, 'shared client theme sync');
      else setup();
    }

    bind(ctx);
    if (!bound) injection = optionalService(ctx, 'inject')?.(['theme'], bind);
    return () => {
      active = false;
      unsubscribe();
      dispose(effect);
      dispose(injection);
    };
  }

  readTheme(optionalService(ctx, 'theme'));
  return {
    getScheme: () => authoritative || listeners.size ? current : detectDomOrMediaScheme(),
    isAuthoritative: () => authoritative,
    subscribe(listener) {
      const notify: Listener = scheme => listener(scheme);
      listeners.add(notify);
      if (listeners.size === 1) {
        stopHost = startHost();
        if (!authoritative) startFallback();
      }
      return () => {
        if (!listeners.delete(notify) || listeners.size) return;
        stopFallback();
        stopHost?.();
        stopHost = undefined;
      };
    },
  };
}

const fallback = createThemeBridge();

export function useResolvedTheme(source?: ThemeBridge | null): Scheme {
  const bridge = source ?? fallback;
  return useSyncExternalStore(bridge.subscribe, bridge.getScheme, bridge.getScheme);
}
