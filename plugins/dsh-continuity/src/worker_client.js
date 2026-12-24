const PREFIX = 'continuity.';
export const HARD_FLUSH_TIMEOUT_MS = 2000;
const newer = (next, current) => !current || next.source_seq > current.source_seq
  || (next.source_seq === current.source_seq && next.revision > current.revision);

export class WorkerClient {
  constructor(discover, signal) {
    this.discover = discover;
    this.signal = signal;
    this.methods = new Map();
    this.source = undefined;
    this.projections = new Map();
  }

  async call(method, params, timeoutMs) {
    let worker;
    let call;
    try {
      worker = this.discover();
      call = typeof worker === 'function' ? worker : worker?.call?.bind(worker);
    } catch {}
    if (worker !== this.source) {
      this.source = worker;
      this.methods.clear();
    }
    if (this.signal.aborted || this.methods.get(method)?.status === 'unsupported') return;
    const status = (value) => {
      if (!this.signal.aborted && this.source === worker) this.methods.set(method, { status: value, updatedAt: Date.now() });
    };
    if (!call) {
      status('offline');
      return;
    }
    let timer;
    let onAbort;
    const deadline = new Promise((resolve) => {
      timer = setTimeout(() => resolve({ timedOut: true }), timeoutMs);
      onAbort = () => resolve({ closed: true });
      this.signal.addEventListener('abort', onAbort, { once: true });
    });
    try {
      const response = await Promise.race([
        Promise.resolve().then(async () => ({ result: await call(PREFIX + method, params, timeoutMs) })),
        deadline,
      ]);
      if (response.closed) return;
      if (response.timedOut) {
        status('timeout');
        return;
      }
      if (response.result?.error) throw response.result.error;
      status('ready');
      return response.result?.jsonrpc === '2.0' ? response.result.result : response.result;
    } catch (error) {
      status(Number(error?.code) === -32601 ? 'unsupported'
        : /timed?\s*out|timeout/i.test(String(error?.message)) ? 'timeout' : 'degraded');
    } finally {
      clearTimeout(timer);
      this.signal.removeEventListener('abort', onAbort);
    }
  }

  flush(params) {
    return this.call('pre_compact_flush', params, params.level === 'hard' ? HARD_FLUSH_TIMEOUT_MS : 1500);
  }

  enrich(params) {
    return this.call('fetch_enrichment', params, 150);
  }

  async sync(params) {
    const key = params.session_id;
    const queue = this.projections.get(key) ?? { running: false };
    if (!newer(params, queue.latest)) return;
    queue.latest = { source_seq: params.source_seq, revision: params.revision };
    queue.next = params;
    this.projections.set(key, queue);
    if (queue.running) return;
    queue.running = true;
    try {
      while (queue.next && !this.signal.aborted) {
        const current = queue.next;
        queue.next = undefined;
        await this.call('sync_snapshot', current, 2000);
      }
    } finally {
      queue.running = false;
    }
  }

  health() {
    return Object.fromEntries([...this.methods].map(([method, state]) => [method, { ...state }]));
  }
}
