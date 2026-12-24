import { useCallback, useLayoutEffect, useRef, useSyncExternalStore } from 'react';
import type { ZodType } from 'zod';

export type SseState = 'idle' | 'connecting' | 'live' | 'reconnecting' | 'polling' | 'closed';
type Request = (signal: AbortSignal) => void | Promise<unknown>;

export interface SseOptions<T> {
  event?: string;
  schema?: ZodType<T>;
  // Refreshes are opt-in. Check the current policy again at each delivery.
  isAuthorized?: () => boolean;
  onReconnect?: Request;
  poll?: Request;
  pollMs?: number;
  onError?: (error: unknown) => void;
}

export interface SseHub<T> {
  getState(): SseState;
  subscribe(listener: (data: T) => void, onStateChange?: () => void): () => void;
}

interface Channel {
  event: string;
  receive: EventListener;
  transition(state: SseState): void;
}

// Only active URLs live in this map. Each channel owns its parser and refresh policy.
const streams = new Map<string, Stream>();

class Stream {
  private channels = new Set<Channel>();
  private source?: EventSource;
  private state: SseState = 'idle';
  private retry?: ReturnType<typeof setTimeout>;
  private failures = 0;
  private readonly doc = globalThis.document;

  constructor(private readonly url: string) {}

  add(channel: Channel) {
    this.channels.add(channel);
    if (this.channels.size === 1) {
      this.doc?.addEventListener('visibilitychange', this.visibility);
      this.visibility();
    } else {
      this.source?.addEventListener(channel.event, channel.receive);
      channel.transition(this.state);
    }
    return () => {
      this.source?.removeEventListener(channel.event, channel.receive);
      this.channels.delete(channel);
      if (!this.channels.size) {
        this.doc?.removeEventListener('visibilitychange', this.visibility);
        this.stop();
        this.state = 'closed';
        streams.delete(this.url);
      }
    };
  }

  private transition(state: SseState) {
    this.state = state;
    for (const channel of this.channels) channel.transition(state);
  }

  private stop() {
    clearTimeout(this.retry);
    this.retry = undefined;
    const source = this.source;
    this.source = undefined;
    if (!source) return;
    for (const channel of this.channels) source.removeEventListener(channel.event, channel.receive);
    source.removeEventListener('open', this.live);
    source.removeEventListener('ready', this.live);
    source.removeEventListener('error', this.failed);
    source.close();
  }

  private visibility = () => {
    if (this.doc?.visibilityState === 'hidden') {
      this.stop();
      this.transition('idle');
    } else if (!this.source && this.retry === undefined) {
      this.connect();
    }
  };

  private live = () => {
    if (this.state === 'live') return; // Hosts can send both open and ready.
    this.failures = 0;
    this.transition('live');
  };

  private failed = () => {
    // Take over retries from EventSource so there is only one reconnect loop.
    this.stop();
    const ceiling = Math.min(30_000, 1_000 * 2 ** this.failures++);
    const delay = Math.round(ceiling * (0.5 + Math.random() * 0.5));
    this.retry = setTimeout(() => {
      this.retry = undefined;
      this.connect();
    }, delay);
    this.transition('reconnecting');
  };

  private connect() {
    if (typeof EventSource !== 'function') {
      this.transition('polling');
      return;
    }
    try {
      this.source = new EventSource(this.url);
    } catch {
      this.failed();
      return;
    }
    this.source.addEventListener('open', this.live);
    this.source.addEventListener('ready', this.live);
    this.source.addEventListener('error', this.failed);
    for (const channel of this.channels) this.source.addEventListener(channel.event, channel.receive);
    this.transition(this.failures ? 'reconnecting' : 'connecting');
  }
}

export function createSseHub<T = unknown>(url: string, options: SseOptions<T> = {}): SseHub<T> {
  type Subscriber = { listener: (data: T) => void; onStateChange?: () => void };
  const subscribers = new Set<Subscriber>();
  const authorized = () => options.isAuthorized?.() ?? true;
  let state: SseState = 'idle';
  let release: (() => void) | undefined;
  let pollTimer: ReturnType<typeof setTimeout> | undefined;
  let pending: AbortController | undefined;

  async function request(run: Request, signal: AbortSignal) {
    try {
      if (!signal.aborted && authorized()) await run(signal);
    } catch (error) {
      if (!signal.aborted) options.onError?.(error);
    }
  }

  function schedulePoll(signal: AbortSignal) {
    const poll = options.poll;
    if (!poll || signal.aborted) return;
    pollTimer = setTimeout(async () => {
      await request(poll, signal);
      schedulePoll(signal);
    }, Math.max(1, options.pollMs ?? 8_000));
  }

  function transition(next: SseState) {
    if (state === next) return;
    state = next;
    clearTimeout(pollTimer);
    pending?.abort();
    pending = undefined;
    if (next === 'live' || next === 'polling' || next === 'reconnecting') {
      pending = new AbortController();
      const { signal } = pending;
      // The first snapshot may predate subscription. Catch up once per live connection.
      if (next !== 'reconnecting' && options.onReconnect) void request(options.onReconnect, signal);
      if (next !== 'live') schedulePoll(signal);
    }
    for (const sub of subscribers) sub.onStateChange?.();
  }

  const channel: Channel = {
    event: options.event ?? 'message',
    transition,
    receive(event) {
      if (!authorized()) return;
      let data: T;
      try {
        const raw = JSON.parse((event as MessageEvent<string>).data);
        if (options.schema) {
          const result = options.schema.safeParse(raw);
          if (!result.success) return;
          data = result.data;
        } else {
          data = raw;
        }
      } catch {
        return;
      }
      for (const sub of subscribers) {
        try { sub.listener(data); } catch (error) { options.onError?.(error); }
      }
    },
  };

  return {
    getState: () => state,
    subscribe(listener, onStateChange) {
      const sub = { listener, onStateChange };
      subscribers.add(sub);
      if (subscribers.size === 1) {
        let stream = streams.get(url);
        if (!stream) {
          stream = new Stream(url);
          streams.set(url, stream);
        }
        release = stream.add(channel);
      }
      return () => {
        if (!subscribers.delete(sub) || subscribers.size) return;
        release?.();
        release = undefined;
        transition('closed');
      };
    },
  };
}

// Pass a stable hub. Changing a render callback must not reconnect the transport.
export function useSseSubscription<T>(hub: SseHub<T>, onMessage: (data: T) => void): SseState {
  const latest = useRef(onMessage);
  useLayoutEffect(() => { latest.current = onMessage; });
  const subscribe = useCallback((notify: () => void) =>
    hub.subscribe(data => latest.current(data), notify), [hub]);
  return useSyncExternalStore(subscribe, hub.getState, hub.getState);
}
