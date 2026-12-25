import { readLocalHotUsage } from './environment.js';

export function createRecallConfig({ ctx, config, worker, hotDir }) {
  const localConfig = {
    enabled: Boolean(config.autoRecallEnabled ?? false),
    privateMode: false,
    noTraceMode: false,
    paused: false,
    shadow: false,
    retrieval_profile: config.retrieval_profile ?? 'v2_safe',
    careStateTopic: false,
    groundedAssociationEnabled: false,
    activeTokenBudgetEnabled: false,
  };

  function getAutoRecall() {
    try {
      return ctx.get?.('dshAutoRecall') ?? ctx.dshAutoRecall ?? null;
    } catch {
      return null;
    }
  }

  function getLocalRecallConfig() {
    return { ...localConfig };
  }

  function updateLocalRecallConfig(patch = {}) {
    if (typeof patch.enabled === 'boolean') localConfig.enabled = patch.enabled;
    if (typeof patch.privateMode === 'boolean') localConfig.privateMode = patch.privateMode;
    if (typeof patch.noTraceMode === 'boolean') localConfig.noTraceMode = patch.noTraceMode;
    if (typeof patch.paused === 'boolean') localConfig.paused = patch.paused;
    if (typeof patch.shadow === 'boolean') localConfig.shadow = patch.shadow;
    if (['v2_safe', 'c1_live', 'c1_shadow'].includes(patch.retrieval_profile)) {
      localConfig.retrieval_profile = patch.retrieval_profile;
    }
    return {
      config: { ...localConfig },
      state: { status: worker.getState() },
    };
  }

  let configuredAutoRecall = null;

  function applyConfiguredAutoRecall(targetCtx) {
    const ar = typeof targetCtx.get === 'function' ? targetCtx.get('dshAutoRecall') : targetCtx.dshAutoRecall;
    if (!ar || ar === configuredAutoRecall) return;
    if (typeof ar.updateRuntimeConfig === 'function') {
      ar.updateRuntimeConfig({ enabled: config.autoRecallEnabled });
    }
    configuredAutoRecall = ar;
  }

  function configureRecall() {
    if (typeof config.autoRecallEnabled === 'boolean') {
      applyConfiguredAutoRecall(ctx);

      if (typeof ctx.inject === 'function') {
        ctx.inject(['dshAutoRecall'], applyConfiguredAutoRecall);
      }
    }
  }

  function getAutoRecallSnapshot() {
    const ar = getAutoRecall();
    if (ar) {
      return {
        state: ar.getRuntimeState(),
        config: ar.getRuntimeConfig(),
      };
    }
    return {
      state: { status: worker.getState() },
      config: { ...localConfig },
    };
  }

  async function buildDegradedOverview(reason) {
    const hotUsage = await readLocalHotUsage(hotDir);
    const issueMsg = reason || worker.getDegradedReason() || 'worker_unavailable';
    return {
      state: worker.getState() === 'WARMING' ? 'WARMING' : 'DEGRADED',
      degraded: true,
      degradedReason: issueMsg,
      retrievalHealth: { level: 'L3', degraded: true, reason: issueMsg },
      nextRetryAt: worker.getNextRetryAt(),
      epoch: 0,
      db_bytes: 0,
      counts: {},
      hot_usage: hotUsage,
      audit: { ok: false, issues: [issueMsg] },
      autoRecall: getAutoRecallSnapshot(),
    };
  }

  return {
    getAutoRecall,
    getLocalRecallConfig,
    updateLocalRecallConfig,
    getAutoRecallSnapshot,
    buildDegradedOverview,
    configureRecall,
  };
}
