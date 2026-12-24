import { spawn } from 'node:child_process';
import readline from 'node:readline';
import {
  BACKOFF_SCHEDULE_MS, DEFAULT_RECALL_GUARD_MS, MAX_PENDING_RPCS, WARMING_PROBE_INTERVAL_MS,
  WARMING_PROBE_MAX_ATTEMPTS, buildSandboxAllowedRoots, isSandbox, resolveModelAssetRoot,
} from './environment.js';

const URGENT_CONTROL_METHODS = new Set(['privacy.sync', 'memory.forget', 'memory.permanent_forget']);
const SECONDARY_CONTROL_METHODS = new Set(['privacy.status', 'runtime.configure', 'recall.clear_prewarm']);
const URGENT_CONTROL_HEADROOM = 16;
const SECONDARY_CONTROL_HEADROOM = 12;

function rpcTimeout(method, timeoutMs) {
  return new Error(`mem_worker RPC timeout (${method}, ${timeoutMs}ms)`);
}

// A caller can stop waiting while the worker is still running the audit.
function waitForHealth(promise, timeoutMs) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(rpcTimeout('health.status', timeoutMs)), timeoutMs);
    promise.then(
      (result) => { clearTimeout(timer); resolve(result); },
      (err) => { clearTimeout(timer); reject(err); },
    );
  });
}

export async function runReverseRpc(handler, msg, ctrl, timeoutMs) {
  const { signal } = ctrl;
  const failure = () => ({ ok: false, error: signal.reason === 'timeout' ? 'network_error' : 'aborted' });
  if (signal.aborted) return failure();
  let close, onAbort;
  // Some adapters ignore AbortSignal while next() is pending. Keep the actual
  // iterator so cancellation can request its release without waiting on it.
  function watch(stream) {
    const iterator = stream[Symbol.asyncIterator]?.() ?? stream[Symbol.iterator]();
    let closed = false;
    close = () => {
      if (closed) return { done: true };
      closed = true;
      return iterator.return?.() ?? { done: true };
    };
    return { [Symbol.asyncIterator]: () => ({ next: () => iterator.next(), return: close }) };
  }
  const aborted = new Promise(resolve => {
    onAbort = () => {
      resolve(failure());
      try { Promise.resolve(close?.()).catch(() => {}); } catch {}
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
  const timer = setTimeout(() => ctrl.abort('timeout'), timeoutMs);
  timer.unref?.();
  try {
    return await Promise.race([aborted, handler(msg, signal, watch)]);
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', onAbort);
  }
}

export class MemWorkerClient {
  constructor(config) {
    const {
      pythonBin, workerScript, dbPath, hotDir, logPath, logger, prewarmModels,
      onReady, onNotification, onReverseRpc,
    } = config;
    this.pythonBin = pythonBin;
    this.workerScript = workerScript;
    this.dbPath = dbPath;
    this.hotDir = hotDir;
    this.logPath = logPath || '';
    this.logger = logger || console;
    this.sandbox = isSandbox(config);
    this.modelAssetRoot = resolveModelAssetRoot(config);
    this.runtime = {
      retrieval_profile: config.retrieval_profile ?? 'v2_safe',
      cloud_llm_enabled: config.cloudEnabled ?? typeof onReverseRpc === 'function',
      route_status: config.routeStatus ?? 'route_unconfigured',
    };
    this.gpuDisabled = config.gpu_allowed === false || config.l3_lockout === true;
    this.prewarmModels = prewarmModels !== false;
    this.onSpawn = config.onSpawn;
    this.onDisconnect = config.onDisconnect;
    this.onReady = typeof onReady === 'function' ? onReady : null;
    this.onNotification = typeof onNotification === 'function' ? onNotification : null;
    this.onReverseRpc = typeof onReverseRpc === 'function' ? onReverseRpc : null;

    this.proc = null;
    this.rl = null;
    this.disposed = false;
    this.nextId = 1;
    this.pending = new Map();
    this._inflightHealth = null;
    this.maxPending = MAX_PENDING_RPCS;
    this._reverseControllers = new Set();
    this._reverseTail = Promise.resolve();

    this.backoffIdx = 0;
    this.restartTimer = null;
    this.probeTimer = null;
    this.probeAttempts = 0;
    this.startedAt = 0;
    this.stdinBackpressured = false;

    this.state = 'WARMING'; // WARMING | READY | DEGRADED
    this.degradedReason = null;
    this.nextRetryAt = null;
  }

  start() {
    if (this.disposed || this.proc) return;
    if (this.restartTimer) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    this.nextRetryAt = null;
    this.state = 'WARMING';
    this.degradedReason = null;
    this.stdinBackpressured = false;

    const args = [
      this.workerScript,
      '--db',
      this.dbPath,
      '--hot-dir',
      this.hotDir,
    ];
    const disablePrewarm = this.prewarmModels === false || process.env.DSH_MEM_NO_PREWARM === '1';
    if (disablePrewarm) {
      args.push('--no-prewarm');
    } else if (this.sandbox) {
      args.push('--prewarm');
    }

    const allowedRoots = this.sandbox ? buildSandboxAllowedRoots(this.dbPath, this.hotDir, this.workerScript) : '';
    let proc;
    try {
      proc = spawn(this.pythonBin, args, {
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
        env: {
          ...process.env,
          ...(this.modelAssetRoot && { DSH_MEM_MODEL_ROOT: this.modelAssetRoot }),
          DSH_MEM_CLOUD_ENABLED: this.runtime.cloud_llm_enabled ? '1' : '0',
          DSH_MEM_CLOUD_ROUTE_STATUS: this.runtime.route_status,
          DSH_MEM_RETRIEVAL_PROFILE: this.runtime.retrieval_profile,
          DSH_OWNER_TIMEZONE: process.env.DSH_OWNER_TIMEZONE || 'Asia/Shanghai',
          PYTHONUNBUFFERED: '1',
          PYTHONIOENCODING: 'utf-8',
          DSH_MEM_HOT_DIR: this.hotDir,
          ...(this.gpuDisabled ? { DSH_MEM_GPU_ALLOWED: '0' } : {}),
          ...(this.sandbox ? { DSH_MEM_SANDBOX: '1', PYTHONDONTWRITEBYTECODE: '1' } : {}),
          ...(allowedRoots ? { DSH_MEM_ALLOWED_ROOTS: allowedRoots } : {}),
          ...(this.logPath ? { DSH_AUTO_RECALL_LOG: this.logPath } : {}),
        },
      });
    } catch (err) {
      this._teardownAndSchedule(null, `spawn failed: ${err?.message || String(err)}`);
      return;
    }

    this._reverseTail = Promise.resolve();
    this.proc = proc;
    this.runtimeKey = undefined;
    this.onSpawn?.();
    this.startedAt = Date.now();
    let tornDown = false;
    const teardownOnce = (reason) => {
      if (tornDown) return;
      tornDown = true;
      this._teardownAndSchedule(proc, reason);
    };

    this.rl = readline.createInterface({ input: proc.stdout, crlfDelay: Infinity });
    this.rl.on('line', (line) => { if (proc === this.proc) this._handleStdoutLine(line); });
    this.rl.on('error', (err) => {
      this.logger.warn?.(`[mem_worker] stdout readline error: ${err?.message || err}`);
    });

    proc.stdin.on('error', (err) => {
      this.logger.error?.(`[mem_worker] stdin error: ${err?.message || err}`);
      teardownOnce(`stdin error: ${err?.message || err}`);
    });

    proc.stdin.on('drain', () => {
      this.stdinBackpressured = false;
    });

    proc.stderr.on('data', (chunk) => {
      const msg = chunk.toString('utf8').trim();
      if (msg) {
        if (typeof this.logger.info === 'function') {
          this.logger.info(`[mem_worker] ${msg}`);
        } else {
          console.error(`[mem_worker] ${msg}`);
        }
      }
    });

    proc.on('error', (err) => {
      this.logger.error?.(`[mem_worker] process error: ${err?.message || err}`);
      teardownOnce(`process error: ${err?.message || err}`);
    });

    proc.on('exit', (code, signal) => {
      teardownOnce(`exited (code=${code}, signal=${signal})`);
    });

    proc.on('close', (code, signal) => {
      teardownOnce(`closed (code=${code}, signal=${signal})`);
    });

    this._startWarmingProbes();
  }

  _stopWarmingProbes() {
    this.probeOwner = null;
    if (this.probeTimer) {
      clearTimeout(this.probeTimer);
      this.probeTimer = null;
    }
    this.probeAttempts = 0;
  }

  _startWarmingProbes() {
    this._stopWarmingProbes();
    const owner = this.probeOwner = Symbol('warming');
    const runProbe = async () => {
      if (owner !== this.probeOwner) return;
      this.probeTimer = null;
      if (this.disposed || !this.proc) return;
      if (this.state !== 'WARMING') return;

      this.probeAttempts += 1;
      try {
        const res = await this.call('health.status', {}, 4500);
        // _handleStdoutLine owns the READY transition and invalidates this probe.
        if (owner !== this.probeOwner) return;
        if (res?.state === 'DEGRADED') {
          this.state = 'DEGRADED';
          this.degradedReason = res.warmup_error || 'worker_reported_degraded';
          this._stopWarmingProbes();
          return;
        }
      } catch (err) {
        if (owner !== this.probeOwner) return;
        this.degradedReason = err?.message || String(err);
      }

      if (this.probeAttempts >= WARMING_PROBE_MAX_ATTEMPTS) {
        this.state = 'DEGRADED';
        this.degradedReason = this.degradedReason || 'warmup_probe_exhausted';
        this._stopWarmingProbes();
        return;
      }

      this.probeTimer = setTimeout(runProbe, WARMING_PROBE_INTERVAL_MS);
    };

    this.probeTimer = setTimeout(runProbe, 200);
  }

  updateRuntime(next) {
    if (!this.sandbox || this.disposed) return Promise.resolve();
    const { retrieval_profile, cloud_llm_enabled, route_status } = next;
    const key = JSON.stringify([retrieval_profile, cloud_llm_enabled, route_status]);
    if (this.runtimeKey === key) return this.runtimeUpdate;
    this.runtime = { retrieval_profile, cloud_llm_enabled, route_status };
    if (!cloud_llm_enabled) {
      for (const ctrl of this._reverseControllers) ctrl.cloudDisabled = true;
      this.abortReverse();
    }
    if (!this.proc) return Promise.resolve();
    this.runtimeKey = key;
    this.runtimeUpdate = this.call('runtime.configure', this.runtime).catch(error => {
      if (this.runtimeKey === key) this.runtimeKey = undefined;
      throw error;
    });
    return this.runtimeUpdate;
  }

  abortReverse(sid) {
    for (const ctrl of this._reverseControllers) if (!sid || ctrl.sessionId === sid) ctrl.abort();
  }

  _abortAllReverseRpcs() {
    for (const ctrl of this._reverseControllers) {
      try { ctrl.abort(); } catch {}
    }
    this._reverseControllers.clear();
  }

  _dispatchReverseRpc(msg) {
    const targetProc = this.proc;
    const ctrl = new AbortController();
    ctrl.requestId = msg.id;
    ctrl.sessionId = msg.params?.sessionId;
    this._reverseControllers.add(ctrl);
    const run = async () => {
      let result;
      try {
        if (this.disposed || !targetProc || targetProc !== this.proc || targetProc.killed) return;
        if (!this.runtime.cloud_llm_enabled) result = { ok: true, skipped: 'cloud_disabled' };
        else if (ctrl.signal.aborted) result = { ok: false, error: 'aborted' };
        else if (typeof this.onReverseRpc === 'function') {
          result = await runReverseRpc(this.onReverseRpc, msg, ctrl, 45000);
        } else {
          result = { ok: false, error: 'route_unavailable' };
        }
      } catch {
        result = { ok: false, error: 'network_error' };
      } finally {
        this._reverseControllers.delete(ctrl);
      }
      if (ctrl.cloudDisabled) result = { ok: true, skipped: 'cloud_disabled' };
      if (
        this.disposed
        || targetProc !== this.proc
        || targetProc.killed
        || !targetProc.stdin
        || !targetProc.stdin.writable
        || targetProc.stdin.destroyed
        || targetProc.stdin.writableEnded
      ) {
        return;
      }
      try {
        targetProc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result: result ?? { ok: false, error: 'empty' } })}\n`);
      } catch {}
    };
    this._reverseTail = this._reverseTail.then(run, run).catch(() => {});
  }

  _teardownAndSchedule(targetProc, reason) {
    if (targetProc && this.proc && targetProc !== this.proc) {
      return;
    }

    this._stopWarmingProbes();
    this._abortAllReverseRpcs();
    this._rejectAllPending(new Error(`mem_worker unavailable: ${reason}`));

    if (this.rl) {
      try {
        this.rl.close();
      } catch {
        // ignore
      }
      this.rl = null;
    }

    const activeProc = targetProc || this.proc;
    this.proc = null;
    this.stdinBackpressured = false;

    if (activeProc && !activeProc.killed) {
      try {
        activeProc.stdin?.destroy();
        activeProc.kill('SIGTERM');
      } catch {
        // ignore
      }
    }

    this.state = 'DEGRADED';
    this.degradedReason = reason;

    if (this.disposed) return;

    this.onDisconnect?.();
    if (this.startedAt > 0 && Date.now() - this.startedAt >= 30000) {
      this.backoffIdx = 0;
    }

    const delay = BACKOFF_SCHEDULE_MS[Math.min(this.backoffIdx, BACKOFF_SCHEDULE_MS.length - 1)];
    this.backoffIdx = Math.min(this.backoffIdx + 1, BACKOFF_SCHEDULE_MS.length - 1);
    this.nextRetryAt = Date.now() + delay;

    this.logger.warn?.(`[mem_worker] ${reason}; restarting in ${delay}ms`);
    if (this.restartTimer) clearTimeout(this.restartTimer);
    this.restartTimer = setTimeout(() => {
      this.restartTimer = null;
      this.start();
    }, delay);
  }

  retryNow() {
    if (this.disposed) return;
    if (!this.proc) {
      this.backoffIdx = 0;
      this.start();
      return;
    }
    if (this.state !== 'READY') {
      this.state = 'WARMING';
      this.degradedReason = null;
      this._startWarmingProbes();
    }
  }

  _handleStdoutLine(line) {
    const trimmed = line.trim();
    if (!trimmed) return;
    let msg;
    try {
      msg = JSON.parse(trimmed);
    } catch {
      return;
    }
    if (msg.method === 'host.abort') {
      for (const ctrl of this._reverseControllers) if (ctrl.requestId === msg.params?.id) ctrl.abort();
      return;
    }
    if (msg.id == null) {
      if (typeof msg.method === 'string') {
        try { this.onNotification?.(msg); } catch {}
      }
      return;
    }
    // Intercept Worker -> Host reverse RPC requests (method present + id present) BEFORE pending lookup.
    if (typeof msg.method === 'string') {
      this._dispatchReverseRpc(msg);
      return;
    }
    const entry = this._takePending(msg.id);
    if (!entry) return;

    if (msg.error) {
      const err = new Error(msg.error.message || 'RPC Error');
      err.code = msg.error.code;
      err.data = msg.error.data;
      entry.reject(err);
    } else {
      if (entry.method === 'health.status' && msg.result?.state) {
        const prevState = this.state;
        this.state = msg.result.state;
        if (this.state === 'READY') {
          this.degradedReason = null;
          this._stopWarmingProbes();
          if (prevState !== 'READY') {
            try { this.onReady?.(); } catch {}
          }
        } else if (this.state === 'DEGRADED' && msg.result.warmup_error) {
          this.degradedReason = msg.result.warmup_error;
        }
      }
      entry.resolve(msg.result);
    }
  }

  _takePending(id) {
    const entry = this.pending.get(id);
    if (!entry) return;
    clearTimeout(entry.timer);
    this.pending.delete(id);
    if (this._inflightHealth?.id === id) this._inflightHealth = null;
    return entry;
  }

  _rejectAllPending(err) {
    for (const id of this.pending.keys()) {
      this._takePending(id).reject(err);
    }
  }

  call(method, params = {}, timeoutMs = 5000) {
    if (this.disposed) {
      return Promise.reject(new Error('mem_worker disposed'));
    }
    if (!this.proc || !this.proc.stdin || !this.proc.stdin.writable || this.proc.stdin.destroyed) {
      const error = new Error(this.degradedReason || 'mem_worker unavailable');
      if (this.restartTimer) error.code = 'WORKER_RESTARTING';
      return Promise.reject(error);
    }
    const shareHealth = method === 'health.status' && (!params || Object.keys(params).length === 0);
    if (shareHealth && this._inflightHealth?.proc === this.proc) {
      return waitForHealth(this._inflightHealth.promise, timeoutMs);
    }
    const headroom = URGENT_CONTROL_METHODS.has(method) ? URGENT_CONTROL_HEADROOM
      : SECONDARY_CONTROL_METHODS.has(method) ? SECONDARY_CONTROL_HEADROOM : 0;
    const limit = this.maxPending + headroom;
    if (this.pending.size >= limit) {
      return Promise.reject(new Error(`mem_worker queue full (maxPending=${limit})`));
    }
    if (this.stdinBackpressured && method === 'recall.query') {
      return Promise.reject(new Error('mem_worker stdin backpressured'));
    }

    const id = this.nextId++;
    const payload = `${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`;

    const rpcTimeoutMs = shareHealth ? Math.max(timeoutMs, 10000) : timeoutMs;
    const promise = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this._takePending(id)?.reject(rpcTimeout(method, rpcTimeoutMs));
      }, rpcTimeoutMs);

      this.pending.set(id, { resolve, reject, timer, method });
    });
    if (shareHealth) this._inflightHealth = { proc: this.proc, id, promise };
    try {
      const ok = this.proc.stdin.write(payload);
      if (!ok) {
        this.stdinBackpressured = true;
      }
    } catch (err) {
      this._takePending(id)?.reject(err);
    }
    return shareHealth ? waitForHealth(promise, timeoutMs) : promise;
  }

  async recall(params = {}, timeoutMs = DEFAULT_RECALL_GUARD_MS) {
    const effectiveTimeout = Math.max(20, Math.min(timeoutMs, DEFAULT_RECALL_GUARD_MS));
    return this.call('recall.query', params, effectiveTimeout);
  }

  getState() {
    return this.state;
  }

  getDegradedReason() {
    return this.degradedReason;
  }

  getNextRetryAt() {
    return this.nextRetryAt;
  }

  dispose() {
    this.disposed = true;
    this._stopWarmingProbes();
    this._abortAllReverseRpcs();
    if (this.restartTimer) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    this._rejectAllPending(new Error('mem_worker disposed'));
    if (this.rl) {
      try {
        this.rl.close();
      } catch {
        // ignore
      }
      this.rl = null;
    }
    const proc = this.proc;
    this.proc = null;
    if (!proc) return;
    return new Promise((resolve) => {
      const timer = setTimeout(() => proc.kill('SIGTERM'), 7000);
      proc.once('close', () => { clearTimeout(timer); resolve(); });
      proc.stdin?.end();
      if (!this.sandbox) proc.kill('SIGTERM');
    });
  }
}
