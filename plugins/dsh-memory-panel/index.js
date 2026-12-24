import path from 'node:path';
import { Config, normalizeConfig } from './lib/config.js';
import { resolveDbPath, resolveHotDir, resolvePythonBin, resolveWorkerScript } from './lib/environment.js';
import { createPanelEvents } from './lib/events.js';
import { createEffectiveConfig } from './lib/effective-config.js';
import { createExposure } from './lib/exposure.js';
import { bindScopedEffect } from './lib/_shared/http-transport.js';
import { createHttpBinding } from './lib/http.js';
import { acquirePanelInstanceLock } from './lib/instance-lock.js';
import { createRecallConfig } from './lib/recall-config.js';
import { createGovernance } from './lib/governance.js';
import { createReverseRpc } from './lib/reverse-rpc.js';
import { v2Routes } from './lib/routes.js';
import { createRpcActions } from './lib/rpc-actions.js';
import { createRpcEnvelope } from './lib/rpc-envelope.js';
import { createPanelSync } from './lib/sync.js';
import { createV2Dispatch } from './lib/v2-dispatch.js';
import { MemWorkerClient } from './lib/worker-client.js';
import { createWorkerService } from './lib/worker-service.js';

export { Config, normalizeConfig };
export const name = 'dsh-memory-panel';
export const inject = [];
export { MemWorkerClient };

export function apply(ctx, rawConfig = {}) {
  const config = normalizeConfig(rawConfig);
  const logger = ctx.logger?.('dsh-memory-panel') ?? console;
  const { sandbox } = config;
  const workerScript = resolveWorkerScript(config);
  const dbPath = resolveDbPath(config);
  // The SQLite reservation lasts until the worker has finished shutting down.
  const releaseInstanceLock = acquirePanelInstanceLock(
    name,
    dbPath === ':memory:' ? ':memory:' : path.dirname(dbPath),
    config,
  );
  const hotDir = resolveHotDir(config, dbPath);
  const pythonBin = resolvePythonBin(config.pythonBin);
  const logPath = config.logPath || process.env.DSH_AUTO_RECALL_LOG || '';

  let disposed = false;
  let localRecallReader = () => ({ retrieval_profile: config.retrieval_profile });
  const state = {
    prospectiveSyncTail: Promise.resolve(),
    prospectiveLoops: [],
    lastLlmRoute: null,
    getRecallConfig() {
      try {
        return (ctx.get?.('dshAutoRecall') ?? ctx.dshAutoRecall)?.getRuntimeConfig?.()
          ?? localRecallReader();
      } catch {
        return {};
      }
    },
    get disposed() { return disposed; },
  };

  const {
    getDshMood, sseClients, broadcastPanelEvent, listenForMood, detachMoodListener,
  } = createPanelEvents({ ctx });

  const handleReverseRpc = createReverseRpc({
    ctx,
    config,
    sandbox,
    state,
    authorize: meta => governance.authorize(meta),
    getRoutePolicy: sid => getDshMood()?.getExposurePolicy?.(sid, { readOnly: true }),
  });

  function runtimeSettings() {
    const route = handleReverseRpc.routeStatus();
    return {
      retrieval_profile: state.getRecallConfig().retrieval_profile ?? config.retrieval_profile,
      cloud_llm_enabled: route.enabled,
      route_status: route.status,
    };
  }

  const startup = runtimeSettings();
  const worker = new MemWorkerClient({
    pythonBin,
    workerScript,
    dbPath,
    hotDir,
    logPath,
    logger,
    sandbox,
    prewarmModels: config.prewarmModels,
    onReverseRpc: handleReverseRpc,
    modelAssetRoot: config.modelAssetRoot,
    retrieval_profile: startup.retrieval_profile,
    cloudEnabled: startup.cloud_llm_enabled,
    routeStatus: startup.route_status,
    gpu_allowed: config.gpu_allowed,
    l3_lockout: config.l3_lockout,
    onDisconnect: () => { if (sandbox) governance.disconnect(); },
    onReady: () => {
      if (sandbox) {
        state.refreshRuntime();
        governance.reconnect();
      }
      void syncProspectiveCache();
    },
    onNotification: (msg) => {
      if (msg?.method === 'memory.forgotten') governance.committed(msg.params);
    },
  });

  const {
    getAutoRecall, getLocalRecallConfig, updateLocalRecallConfig,
    getAutoRecallSnapshot, buildDegradedOverview, configureRecall,
  } = createRecallConfig({ ctx, config, worker, hotDir });
  localRecallReader = getLocalRecallConfig;

  const {
    isPanelPrivateMode, isPanelNoTraceMode, getPanelExposure,
    NO_TRACE_BLOCKED_WORKER_METHODS, NO_TRACE_BLOCKED_ENDPOINTS,
  } = createExposure({ getAutoRecall, getDshMood, getLocalRecallConfig });

  const { syncProspectiveCache } = createPanelSync({
    state, sandbox, worker, isPanelPrivateMode, broadcastPanelEvent,
  });

  const governance = createGovernance({
    state,
    worker,
    getPanelExposure,
    getAutoRecall,
    getDshMood,
    getContinuity: () => ctx.get?.('dshContinuity') ?? ctx.dshContinuity,
    broadcastPanelEvent,
    syncProspectiveCache,
    isPanelPrivateMode,
    isPanelNoTraceMode,
    clearClaims: () => workerService.clearClaims(),
  });
  if (sandbox) state.syncPrivacy = governance.syncPrivacy;

  state.syncRuntime = () => worker.updateRuntime(runtimeSettings());
  state.refreshRuntime = () => { void state.syncRuntime().catch(() => {}); };
  state.routeStatus = handleReverseRpc.routeStatus;
  state.effective = createEffectiveConfig({
    worker,
    getAutoRecall,
    getLocalRecallConfig,
    routeStatus: state.routeStatus,
  });

  const workerService = createWorkerService({
    sandbox,
    worker,
    state,
    isPanelPrivateMode,
    isPanelNoTraceMode,
    NO_TRACE_BLOCKED_WORKER_METHODS,
    getDshMood,
    getPanelExposure,
    syncProspectiveCache,
  });

  if (typeof ctx.provide === 'function') {
    ctx.provide('dshMemoryWorker', workerService);
  }

  worker.start();
  listenForMood({ worker, syncPrivacy: state.syncPrivacy, syncProspectiveCache, getPanelExposure });
  configureRecall();
  // Inspect the adapter registry locally. Only a transition sends a control RPC.
  const runtimeTimer = sandbox ? setInterval(state.refreshRuntime, 1000) : undefined;
  runtimeTimer?.unref?.();

  const dispatchV2 = createV2Dispatch({
    state,
    worker,
    getPanelExposure,
    NO_TRACE_BLOCKED_ENDPOINTS,
    isPanelPrivateMode,
    syncProspectiveCache,
  });
  const dispatchAction = createRpcActions({
    sandbox,
    worker,
    getAutoRecallSnapshot,
    updateLocalRecallConfig,
    buildDegradedOverview,
    governance,
    state,
    getPanelExposure,
    getDshMood,
    broadcastPanelEvent,
    syncProspectiveCache,
    isPanelPrivateMode,
  });

  async function dispatchRpc(endpoint, payload = {}) {
    const autoRecall = getAutoRecall();
    const privateMode = payload.privateMode === true || payload.private_mode === true
      || (autoRecall ? autoRecall.getRuntimeConfig?.()?.privateMode === true : getLocalRecallConfig().privateMode === true);
    const sandboxParams = sandbox ? { ...payload, privateMode } : payload;
    if (Object.hasOwn(v2Routes, endpoint)) {
      return dispatchV2(endpoint, payload, privateMode);
    }
    return dispatchAction(endpoint, payload, autoRecall, privateMode, sandboxParams);
  }

  const envelope = createRpcEnvelope({ dispatchRpc, buildDegradedOverview });
  const { bindConnection, release } = createHttpBinding({ ctx, state, sseClients, ...envelope });

  let closing;
  const closePanel = async () => {
    disposed = true;
    governance.dispose();
    clearInterval(runtimeTimer);
    try {
      try {
        detachMoodListener();
      } finally {
        sseClients.dispose();
        release();
      }
    } finally {
      try { await worker.dispose(); } finally { releaseInstanceLock(); }
    }
  };
  const dispose = () => (closing ??= closePanel());
  bindScopedEffect(ctx, () => dispose);

  if (typeof ctx.inject === 'function') {
    ctx.inject(['connection', 'webServer'], bindConnection);
  }
  bindConnection(ctx, true);

  return {
    worker: workerService,
    cloudStartup: state.cloudStartup,
    cloudStatus: handleReverseRpc.selfCheck,
  };
}

export default { name, inject, Config, apply };
