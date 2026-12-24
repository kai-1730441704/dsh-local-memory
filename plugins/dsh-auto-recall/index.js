import { experiments } from './lib/experiments.js';
import { createAdoption } from './lib/adoption.js';
import crypto from 'node:crypto';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { createActiveTool } from './lib/active-tool.js';
import { registerAssistantReplies } from './lib/assistant-replies.js';
import { createHotReader } from './lib/hot-files.js';
import { Config, createRuntimeConfig, normalizeConfig, normalizeProfile, updateRuntimeLimits } from './lib/config.js';
import { resolveHotDir } from './lib/message.js';
import { registerPreStep } from './lib/pre-step.js';
import { createPrivacy } from './lib/privacy.js';
import { createTrace } from './lib/trace.js';
import { createRecallWorker } from './lib/worker.js';

let createUserMessage = null;
try {
  const mod = await import('@deepseek-ai/dsh-llm');
  if (typeof mod.createUserMessage === 'function') {
    createUserMessage = mod.createUserMessage;
  }
} catch {
  // A pnpm-linked plugin can be outside the dsh dependency tree.
}

if (!createUserMessage && process.env.DSH_RUNTIME_DIR) {
  try {
    const host = createRequire(path.resolve(process.env.DSH_RUNTIME_DIR, 'package.json'));
    const mod = await import(pathToFileURL(host.resolve('@deepseek-ai/dsh-llm')).href);
    if (typeof mod.createUserMessage === 'function') createUserMessage = mod.createUserMessage;
  } catch {
    // Standalone tests can run without a DSH installation.
  }
}

if (!createUserMessage) {
  createUserMessage = (input) => {
    const message = structuredClone({
      ...input,
      id: crypto.randomUUID(),
      role: 'user',
    });
    return Object.freeze(message);
  };
}

export { Config, normalizeConfig };
export const name = 'dsh-auto-recall';
export const inject = ['agents'];

export function apply(ctx, rawConfig = {}) {
  const config = normalizeConfig(rawConfig);
  const hotDir = resolveHotDir(config);
  const logPath =
    config.logPath ||
    process.env.DSH_AUTO_RECALL_LOG ||
    path.join(hotDir, 'auto-recall.jsonl');

  const hotCache = new Map();
  const turnRequests = new WeakMap();
  const recallByTurn = new WeakMap();
  const isQqOrigin = (channel, sessionId, rpcId) =>
    String(channel).toLowerCase() === 'qq' ||
    String(sessionId ?? '').startsWith('qq:') ||
    String(rpcId ?? '').startsWith('qq:');

  // Strictly runtime-only state (never persisted back to config)
  const runtimeState = {
    status: config.enabled ? 'WARMING' : 'DISABLED', // DISABLED | WARMING | READY | DEGRADED | PAUSED
    lastError: null,
    lastLatencyMs: 0,
  };

  const runtimeConfig = createRuntimeConfig(config);

  const traceRing = [];
  const v2UnsupportedWorkers = new WeakSet();
  const v2DetectedWorkers = new WeakSet();
  const v2SupportedWorkers = new WeakSet();
  const v2Probes = new WeakMap();
  const privacyListeners = new Set();
  const counters = { traceSeq: 0, privacyRevision: 0 };
  let adoption;
  function invalidatePrivacy() {
    counters.privacyRevision++;
    adoption?.clear();
    for (const notify of [...privacyListeners]) notify();
  }

  const { isV2, notifyV2, drainPendingTurns, getWorker, recallWithHardTimeout } = createRecallWorker({
    ctx, runtimeConfig, runtimeState, counters, v2UnsupportedWorkers, v2DetectedWorkers, v2SupportedWorkers, v2Probes, onWorkerChanged: invalidatePrivacy,
  });
  const pushTrace = createTrace({ logPath, counters, traceRing, runtimeConfig });
  const {
    resolveMoodExposure, matchesPrivateKeyword, containsCredential, isHotSectionPrivate,
    filterAllowedRecallItems, traceQueryValue,
  } = createPrivacy({ ctx, runtimeConfig, isV2 });
  const readHotFilesLocal = createHotReader({ hotDir, hotCache, isHotSectionPrivate });
  adoption = createAdoption({ctx,runtimeConfig,counters,resolveMoodExposure,createUserMessage,matchesPrivateKeyword,getWorker});
  getWorker(); // Observe the initial service before any request or subscription.
  const syncActiveTool = createActiveTool({ adoption,
    ctx, config, runtimeConfig, counters, turnRequests, recallByTurn, getWorker, isQqOrigin,
    resolveMoodExposure, matchesPrivateKeyword, filterAllowedRecallItems, containsCredential, pushTrace,
  });
  syncActiveTool();

  registerAssistantReplies({
    ctx, runtimeConfig, counters, turnRequests, getWorker, notifyV2, resolveMoodExposure, matchesPrivateKeyword,
  });

  registerPreStep({ adoption,
    ctx, config, runtimeConfig, runtimeState, counters, isQqOrigin, createUserMessage, pushTrace, turnRequests,
    recallByTurn, v2DetectedWorkers, getWorker, isV2, notifyV2, recallWithHardTimeout,
    resolveMoodExposure, matchesPrivateKeyword, filterAllowedRecallItems, traceQueryValue, readHotFilesLocal,
  });

  const api = {
    drainPendingTurns,
    getPrivacyStamp(_sessionId) {
      const worker = getWorker();
      const epoch = worker?.getForgetEpoch?.();
      return { privacyRevision: counters.privacyRevision, privateMode: runtimeConfig.privateMode, noTraceMode: runtimeConfig.noTraceMode,
        forgetEpoch: Number.isSafeInteger(epoch) ? epoch : 0, forgetFrozen: !Number.isSafeInteger(epoch) || worker.isForgetFrozen?.() !== false };
    },
    onPrivacyStampChanged(listener) {
      const notify = () => { try { listener()?.catch?.(() => {}); } catch {} };
      privacyListeners.add(notify);
      return () => { privacyListeners.delete(notify); };
    },
    onForgetStateChanged: invalidatePrivacy,
    forget() { traceRing.length = 0; hotCache.clear(); invalidatePrivacy(); },
    getRecentTraces() {
      return traceRing.slice();
    },
    getRuntimeConfig() {
      return { ...runtimeConfig };
    },
    getRuntimeState() {
      return { ...runtimeState };
    },
    updateRuntimeConfig(patch = {}) {
      if (Object.hasOwn(patch, 'retrieval_profile') && normalizeProfile(patch.retrieval_profile) !== patch.retrieval_profile) {
        throw new RangeError('invalid retrieval_profile');
      }
      const noTraceChanged = typeof patch.noTraceMode === 'boolean' && patch.noTraceMode !== runtimeConfig.noTraceMode;
      const changed = [...experiments, 'enabled','paused','shadow','activeRecallEnabled','privateMode','noTraceMode','allowPrivateRecall']
        .some(k => typeof patch[k] === 'boolean' && patch[k] !== runtimeConfig[k])
        || (Object.hasOwn(patch,'retrieval_profile') && patch.retrieval_profile !== runtimeConfig.retrieval_profile)
        || Array.isArray(patch.privateKeywords);
      for (const key of experiments) {
        if (typeof patch[key] === 'boolean') runtimeConfig[key] = patch[key];
      }
      if (Object.hasOwn(patch,'retrieval_profile')) runtimeConfig.retrieval_profile = patch.retrieval_profile;
      if (typeof patch.enabled === 'boolean') runtimeConfig.enabled = patch.enabled;
      if (typeof patch.cloudEnabled === 'boolean') runtimeConfig.cloudEnabled = patch.cloudEnabled;
      if (typeof patch.paused === 'boolean') runtimeConfig.paused = patch.paused;
      if (typeof patch.shadow === 'boolean') runtimeConfig.shadow = patch.shadow;
      if (typeof patch.contextualRecall === 'boolean') runtimeConfig.contextualRecall = patch.contextualRecall;
      if (typeof patch.recallIntentGate === 'boolean') runtimeConfig.recallIntentGate = patch.recallIntentGate;
      if (typeof patch.focusedRecall === 'boolean') runtimeConfig.focusedRecall = patch.focusedRecall;
      if (typeof patch.recallEvidenceGate === 'boolean') runtimeConfig.recallEvidenceGate = patch.recallEvidenceGate;
      if (typeof patch.activeRecallEnabled === 'boolean') runtimeConfig.activeRecallEnabled = patch.activeRecallEnabled;
      if (typeof patch.privateMode === 'boolean') runtimeConfig.privateMode = patch.privateMode;
      if (typeof patch.noTraceMode === 'boolean') runtimeConfig.noTraceMode = patch.noTraceMode;
      if (typeof patch.allowPrivateRecall === 'boolean') runtimeConfig.allowPrivateRecall = patch.allowPrivateRecall;
      if (typeof patch.qqCompact === 'boolean') runtimeConfig.qqCompact = patch.qqCompact;
      if (typeof patch.logRawText === 'boolean') runtimeConfig.logRawText = patch.logRawText;
      updateRuntimeLimits(runtimeConfig, patch);
      if (Array.isArray(patch.privateKeywords)) {
        runtimeConfig.privateKeywords = patch.privateKeywords.map(String);
      }

      if (changed) invalidatePrivacy();
      if (noTraceChanged) {
        try { (ctx.get?.('dshMood') ?? ctx.dshMood)?.notifyNoTraceMode?.(runtimeConfig.noTraceMode); } catch {}
      }
      if (typeof patch.privateMode === 'boolean' || typeof patch.noTraceMode === 'boolean') {
        void getWorker()?.syncPrivacy?.('*');
      }
      syncActiveTool();
      if (!runtimeConfig.enabled) {
        runtimeState.status = 'DISABLED';
      } else if (runtimeConfig.paused) {
        runtimeState.status = 'PAUSED';
      } else {
        runtimeState.status = getWorker()?.getState?.() || 'READY';
      }
      getWorker()?.refreshRuntime?.();
      return { config: { ...runtimeConfig }, state: { ...runtimeState } };
    },
  };

  if (typeof ctx.provide === 'function') {
    ctx.provide('dshAutoRecall', api);
    const w = getWorker();
    void w?.syncPrivacy?.('*');
    w?.refreshRuntime?.();
  }
  return api;
}

export default { name, inject, Config, apply };
