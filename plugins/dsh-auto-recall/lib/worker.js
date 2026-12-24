import { HARD_TIMEOUT_MS } from './limits.js';
import { currentTurnRestricted, protectedIds } from './group-turn.js';

export function createRecallWorker({
  ctx, runtimeConfig, runtimeState, counters, v2UnsupportedWorkers, v2DetectedWorkers, v2SupportedWorkers,
  v2Probes, onWorkerChanged,
}) {
  const isV2 = (worker) => worker?.supportsV2 === true || v2DetectedWorkers.has(worker);

  // Include the capability probe and any submission chained behind it.
  const submissions = new Map();
  function notifyV2(worker, method, params, ...options) {
    if (method !== 'memory.turn') return submit(worker, method, params, ...options);
    const sid = params.session_id;
    const state = submissions.get(sid) ?? { pending: new Set(), errors: 0 };
    submissions.set(sid, state);
    const settle = (value) => {
      if (!value || value.ok === false || value.skipped || value.redacted) state.errors++;
      state.pending.delete(request);
      if (!state.pending.size && !state.errors) submissions.delete(sid);
      return value;
    };
    const request = Promise.resolve(submit(worker, method, params, ...options)).then(settle, () => settle(null));
    state.pending.add(request);
    return request;
  }

  async function drainPendingTurns(sessionId, timeoutMs = 2000) {
    const until = Date.now() + timeoutMs;
    for (;;) {
      const state = submissions.get(sessionId);
      const pending = state?.pending.size ?? 0;
      if (!pending || Date.now() >= until) {
        const errors = state?.errors ?? 0;
        if (!pending) submissions.delete(sessionId);
        return { drained: !pending, pending, errors };
      }
      let timer;
      try {
        await Promise.race([Promise.all([...state.pending]),
          new Promise(resolve => { timer = setTimeout(resolve, until - Date.now()); })]);
      } finally { clearTimeout(timer); }
    }
  }

  function submit(worker, method, params, revision = counters.privacyRevision, timeoutMs = 250, req) {
    if (typeof worker?.call !== 'function' || !isV2(worker) || v2UnsupportedWorkers.has(worker)) return;
    const probe = v2Probes.get(worker);
    if (probe) {
      return probe.then(() => {
        if (v2SupportedWorkers.has(worker)) return submit(worker, method, params, revision, timeoutMs, req);
      });
    }
    const request = Promise.resolve().then(() => {
      if (method === 'session.close') {
        const close = { ...params, privateMode: params.privateMode || runtimeConfig.privateMode,
          noTraceMode: params.noTraceMode || runtimeConfig.noTraceMode };
        delete close.previous_assistant;
        return worker.call(method, close, timeoutMs);
      }
      if (!runtimeConfig.privateMode && !runtimeConfig.noTraceMode && revision === counters.privacyRevision) {
        const ids = protectedIds(ctx, params.session_id, req?.generation);
        if (req?.generationCurrent?.() === false || currentTurnRestricted(ctx, params.session_id, req, params.turn_id, ids)) return;
        // Standalone callers can provide the worker directly without a registered service.
        const current = getWorker();
        if (((current || onWorkerChanged) && current !== worker) || worker.isForgetFrozen?.() || revision !== counters.privacyRevision) return;
        if (ids?.has(String(params.previous_assistant?.turn_id))) delete params.previous_assistant;
        return worker.call(method, params, timeoutMs);
      }
    }).then((res) => {
      if (res) v2SupportedWorkers.add(worker);
      return res;
    }).catch((err) => {
      if (Number(err?.code) === -32601) v2UnsupportedWorkers.add(worker);
    }).finally(() => {
      if (v2Probes.get(worker) === request) v2Probes.delete(worker);
    });
    if (!v2SupportedWorkers.has(worker)) v2Probes.set(worker, request);
    return request;
  }

  let injectedWorker = null;
  let observedWorker;

  function getWorker() {
    let worker;
    try {
      worker = ctx.get?.('dshMemoryWorker') ?? ctx.dshMemoryWorker ?? injectedWorker;
    } catch {
      worker = injectedWorker;
    }
    const previous = observedWorker;
    observedWorker = worker;
    if (previous !== undefined && previous !== worker) onWorkerChanged?.();
    return worker;
  }

  if (typeof ctx.inject === 'function') {
    try {
      ctx.inject(['dshMemoryWorker'], (workerCtx) => {
        const worker = workerCtx.dshMemoryWorker ?? workerCtx.get?.('dshMemoryWorker') ?? null;
        injectedWorker = worker;
        getWorker();

        workerCtx.on?.('dispose', () => {
          if (injectedWorker === worker) { injectedWorker = null; getWorker(); }
        });
      });
    } catch {
      // getWorker can still resolve the optional service on demand.
    }
  }

  async function recallWithHardTimeout(worker, params, guardMs) {
    if (guardMs <= 5) {
      return { timedOut: true, fallbackReason: 'deadline_exhausted' };
    }
    if (!worker || typeof worker.recall !== 'function') {
      return { timedOut: true, fallbackReason: 'no_worker' };
    }
    const workerState = typeof worker.getState === 'function' ? worker.getState() : 'READY';
    if (workerState === 'WARMING' || workerState === 'DEGRADED') {
      runtimeState.status = workerState;
      return { timedOut: true, fallbackReason: `worker_${workerState.toLowerCase()}` };
    }

    const deadlineMs = Date.now() + guardMs;
    let timer = null;
    try {
      const timeoutPromise = new Promise((resolve) => {
        timer = setTimeout(
          () => resolve({ timedOut: true, fallbackReason: `timeout_${HARD_TIMEOUT_MS}ms` }),
          guardMs
        );
      });
      const rpcPromise = worker
        .recall({ ...params, deadline_ts: deadlineMs / 1000, deadlineMs }, guardMs)
        .then((res) => ({ timedOut: false, res }))
        .catch(() => ({ timedOut: true, fallbackReason: 'rpc_error' }));
      return await Promise.race([rpcPromise, timeoutPromise]);
    } catch (err) {
      runtimeState.status = 'DEGRADED';
      runtimeState.lastError = err?.message || String(err);
      return { timedOut: true, fallbackReason: 'rpc_error' };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  return { isV2, notifyV2, drainPendingTurns, getWorker, recallWithHardTimeout };
}
