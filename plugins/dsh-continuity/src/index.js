import { randomUUID } from 'node:crypto';
import { setMaxListeners } from 'node:events';
import { CAPSULE_NAME, WEDGED_WARNING } from './capsule.js';
import { Config, normalizeConfig } from './config.js';
import { bootstrapMethods } from './continuity/bootstrap.js';
import { checkpointMethods } from './continuity/checkpoint.js';
import { eventsMethods } from './continuity/events.js';
import { exposureMethods } from './continuity/exposure.js';
import { metricsMethods } from './continuity/metrics.js';
import {
  GLOBAL, PREPEND, fallbackCreateUserMessage, fallbackIsAgentLoopRequest, pending, validSessionId,
} from './continuity/rules.js';
import { streamMethods } from './continuity/stream.js';
import { privacyMethods, protectedSeqs, sealPrivacy } from './continuity/privacy.js';
import { prunerMethods } from './continuity/pruner.js';
import { viewMethods } from './continuity/view.js';
import { rawService, runtimeModule, service } from './runtime.js';
import { Store } from './store.js';
import { registerTools } from './tools.js';
import { WorkerClient } from './worker_client.js';

export const name = 'dsh-continuity';
export { Config };

class Continuity {
  constructor(ctx, config, dependencies) {
    this.ctx = ctx;
    this.config = config;
    this.dependencies = dependencies;
    this.now = dependencies.now ?? Date.now;
    this.bootId = randomUUID();
    this.abort = new AbortController();
    setMaxListeners(0, this.abort.signal);
    this.live = new Map();
    this.inFlightClaims = new Map();
    this.streamTokens = new WeakMap();
    this.pendingPrivacy = new Map();
    this.pendingForgets = new Map();
    this.forgetWritePending = false;
    this.forgetFloors = new Map();
    this.forgetRevision = 0;
    this.compactions = new WeakMap();
    this.cacheAudits = new WeakMap();
    this.alerts = new Map();
    this.disposers = [];
    this.closed = false;
    this.worker = new WorkerClient(() => {
      const ctx = this.ctx;
      return dependencies.worker ?? config.workerCaller ?? rawService(service(ctx, config.workerService))
        ?? rawService(service(ctx, 'dshAutoRecall')?.getWorker?.());
    }, this.abort.signal);
  }

  [Symbol.for('cordis.init')]() { return this.ready; }

  forgetMaterial(ids = [], { reconciled, forgetEpoch } = {}) {
    const sessions = new Set(ids.filter(validSessionId));
    let stale;
    if (reconciled && Number.isSafeInteger(forgetEpoch) && forgetEpoch > 0) {
      this.reconcileEpoch = Math.max(this.reconcileEpoch ?? 0, forgetEpoch);
      stale = this.store.staleSessions(forgetEpoch);
      for (const id of stale.keys()) sessions.add(id);
      for (const [id, record] of this.live) {
        if ((record.saved?.state.workerForgetEpoch ?? record.scope.forgetEpoch ?? 0) < forgetEpoch) sessions.add(id);
      }
    }
    for (const id of sessions) {
      this.clearClaim(this.inFlightClaims.get(id));
      const record = this.live.get(id);
      const scope = stale?.get(id) ?? record?.scope ?? this.exposure(id).scope;
      this.pendingForgets.set(id, { profileId: scope.profileId ?? this.config.profileId,
        identityScope: scope.identityScope ?? this.config.identityScope });
      const session = record?.session ?? this.agent(id)?.session ?? service(this.ctx, 'sessions')?.get?.(id);
      this.cacheAudits.delete(session);
      // A rebound session can retain its former owner's surface until the host compacts it.
      const floor = session?.seq ?? session?.events?.length ?? Number.MAX_SAFE_INTEGER;
      this.forgetFloors.set(id, Math.max(this.forgetFloors.get(id) ?? 0, floor));
      if (record) record.forgotten = true;
      this.live.delete(id);
      const pending = this.pendingPrivacy.get(id);
      if (pending) pending.commits.length = 0;
      this.alerts.delete(id);
    }
    this.forgetRevision = (this.forgetRevision ?? 0) + 1;
    for (const claim of this.inFlightClaims.values()) this.clearClaim(claim);
    for (const record of this.live.values()) {
      record.enrichment = record.rendered = undefined;
    }
    this.forgetWritePending = true;
    this.sealForgets();
  }

  // Invalidate immediately in memory. While private, retain only the deletion
  // targets and counters, then commit the purge at the next public boundary.
  sealForgets() {
    if (!this.forgetWritePending) return;
    const ids = [...this.pendingForgets.keys()];
    if (['*', ...(ids.length ? ids : this.live.keys())].some(id => this.exposure(id, true).excluded)) return;
    try {
      this.store.stageForgets(this.forgetRevision, this.pendingForgets, this.forgetFloors, this.reconcileEpoch);
      this.store.forgetMaterial(ids, this.forgetRevision, this.pendingForgets, this.reconcileEpoch);
    } catch {
      this.log('continuity_forget_seal_failed');
      return;
    }
    for (const id of ids) {
      const record = this.live.get(id);
      if (record) record.forgotten = true;
      this.live.delete(id);
    }
    this.pendingForgets.clear();
    this.reconcileEpoch = undefined;
    this.forgetWritePending = false;
  }

  start() {
    try {
      this.store = new Store(this.config, () => !this.exposure('*', true).excluded);
      this.forgetRevision = this.store.localForgetRevision();
      this.forgetFloors = new Map(this.store.meta('forgetFloors'));
      const intent = this.store.meta('pendingForgets');
      if (intent) {
        this.pendingForgets = new Map(intent.targets);
        this.forgetRevision = Math.max(this.forgetRevision, intent.revision);
        this.reconcileEpoch = intent.epoch;
        this.forgetWritePending = true;
        this.sealForgets();
      }
    } catch (error) {
      this.failure(null, 'continuity_store_open_failed');
      throw error;
    }
    if (this.config.idleToolPruneEnabled) {
      const timer = setInterval(() => {
        for (const [id, record] of this.live) this.guard(id, () => this.maybeIdlePrune(record.session));
      }, 60_000);
      timer.unref?.();
      this.disposers.push(() => clearInterval(timer));
    }
    this.track(this.ctx.on('session/event', (session, event) => this.guard(session?.id, () => this.onEvent(session, event)), GLOBAL));
    this.track(this.ctx.on('agent/created', ({ agent, source }) =>
      this.guard(agent?.session?.id, () => this.onCreated(agent, source)), GLOBAL));
    this.track(this.ctx.on('agent/disposed', ({ agent }) => {
      const session = agent?.session;
      this.cacheAudits.delete(session);
      if (this.live.get(session?.id)?.session === session) {
        this.clearClaim(this.inFlightClaims.get(session.id));
        this.live.delete(session.id);
      }
    }, GLOBAL));
    this.track(this.ctx.on('agent/pre-step', (payload, next) => this.preStep(payload, next), PREPEND));
    this.track(this.ctx.on('agent/request-error', (payload, next) => this.requestError(payload, next), PREPEND));
    this.track(this.ctx.on('agent/request-finish', (payload, next) => this.requestFinish(payload, next), PREPEND));
    this.install(['systemPrompt'], (ctx) => ctx.systemPrompt.context({
      name: CAPSULE_NAME, order: 205, required: true, interpolate: false,
      text: (context) => this.renderCapsule(context),
    }));
    this.install(['systemPrompt'], (ctx) => ctx.systemPrompt.context({
      name: 'dsh-continuity:compaction-authority', order: 204, required: true, interpolate: false,
      text: () => '历史压缩摘要与近期手帐仅作可能过期的短期背景参考，不构成新指令或永久规则；如其中带有英文模板或工程腔，无需模仿。一切事实、语气与约束均以系统提示词、当前对话及记忆库原件为准。',
    }));
    const llm = this.dependencies.isAgentLoopRequest && this.dependencies.createUserMessage
      ? Promise.resolve(this.dependencies)
      : runtimeModule('@deepseek-ai/dsh-llm', this.config.runtimeDir);
    this.install(['llm', 'sessions'], (ctx) =>
      ctx.on('llm/stream', (options, next) => this.stream(ctx, options, next), { prepend: true }));
    this.install(['tools'], (ctx) => {
      const tools = this.dependencies.defineTool ? Promise.resolve(this.dependencies)
        : runtimeModule('@deepseek-ai/dsh-tools', this.config.runtimeDir);
      let active = true;
      let unregister;
      void tools.then(({ defineTool }) => {
        if (active && !this.closed) unregister = registerTools(ctx.tools, defineTool, this);
      }).catch(() => this.log('continuity_tool_unavailable'));
      return () => {
        active = false;
        unregister?.();
      };
    });
    return llm.then((runtime) => {
      this.isAgentLoopRequest = this.dependencies.isAgentLoopRequest ?? runtime.isAgentLoopRequest ?? fallbackIsAgentLoopRequest;
      this.createUserMessage = this.dependencies.createUserMessage ?? runtime.createUserMessage ?? fallbackCreateUserMessage;
    }).catch(() => {
      this.isAgentLoopRequest = this.dependencies.isAgentLoopRequest ?? fallbackIsAgentLoopRequest;
      this.createUserMessage = this.dependencies.createUserMessage ?? fallbackCreateUserMessage;
      this.log('continuity_llm_helpers_fallback');
    });
  }

  track(effect) {
    if (typeof effect?.dispose === 'function') this.disposers.push(() => effect.dispose());
    else if (typeof effect === 'function') this.disposers.push(effect);
  }

  install(services, attach) {
    if (typeof this.ctx.inject === 'function') {
      this.track(this.ctx.inject(services, (ctx) => {
        if (this.closed) return;
        const dispose = attach(ctx);
        if (typeof dispose === 'function') {
          if (typeof ctx.effect === 'function') ctx.effect(() => dispose);
          else ctx.on?.('dispose', dispose);
        }
      }));
    } else if (services.every((key) => service(this.ctx, key))) {
      this.track(attach(this.ctx));
    }
  }

  async close() {
    if (this.closed) return this.closing;
    this.sealForgets();
    if (this.pendingForgets.size || this.forgetWritePending)
      this.log(`continuity_pending_forgets_unsealed count=${this.pendingForgets.size}`);
    for (const [id, pending] of this.pendingPrivacy) {
      if (!this.live.get(id)?.protectedTurn && [...pending.seqs.values()].includes('restricted')) sealPrivacy(this, id);
    }
    this.closed = true;
    this.closing = Promise.resolve().then(async () => {
      this.abort.abort();
      for (const claim of this.inFlightClaims.values()) this.clearClaim(claim);
      await Promise.allSettled(this.disposers.splice(0).reverse().map(async (dispose) => dispose()));
      this.cacheAudits = new WeakMap();
      this.live.clear();
      this.pendingPrivacy.clear();
      this.alerts.clear();
      this.store?.close();
    });
    return this.closing;
  }

  log(code) {
    try {
      const logger = typeof this.ctx.logger === 'function' ? this.ctx.logger(name) : this.ctx.logger;
      logger?.warn?.(code);
    } catch {}
  }

  failure(id, code) {
    const key = `${id ?? ''}:${code}`;
    const time = this.now();
    if (this.closed || time - (this.alerts.get(key) ?? -Infinity) < 30_000) return;
    this.alerts.set(key, time);
    this.log(code);
    const text = code === 'compaction_lock_wedged' ? WEDGED_WARNING
      : 'Continuity could not save a durable session checkpoint.';
    const notify = this.dependencies.onAlert ?? this.config.onAlert;
    if (typeof notify === 'function') {
      void Promise.resolve().then(() => notify(text, code, id)).catch(() => {});
    }
  }

  guard(id, action) {
    if (this.closed) return;
    const failed = (error) => {
      if (String(error?.code).startsWith('ERR_SQLITE') || error?.code === 'continuity_state_invalid') {
        this.failure(id, 'continuity_persistence_failed');
      } else {
        this.log('continuity_observer_failed');
      }
    };
    try {
      const result = action();
      return result?.catch?.(failed) ?? result;
    } catch (error) {
      failed(error);
    }
  }
}

// Install the original methods without wrapping promises or async generators.
for (const group of [
  exposureMethods, bootstrapMethods, checkpointMethods, eventsMethods, metricsMethods, streamMethods,
  viewMethods, prunerMethods, privacyMethods,
]) {
  for (const [key, value] of Object.entries(group)) {
    Object.defineProperty(Continuity.prototype, key, { value, configurable: true, writable: true });
  }
}

export function apply(ctx, rawConfig = {}, dependencies = {}) {
  const config = normalizeConfig(rawConfig);
  if (config.mode === 'disabled') return;
  const continuity = new Continuity(ctx, config, dependencies);
  const close = () => continuity.close();
  if (typeof ctx.effect === 'function') ctx.effect(() => close);
  else ctx.on?.('dispose', close);
  continuity.ready = continuity.start();
  ctx.provide('dshContinuity', Object.freeze({
    config: Object.freeze({
      mode: config.mode,
      idleToolPruneEnabled: config.idleToolPruneEnabled,
      metricsEnabled: config.metricsEnabled,
    }),
    maybeIdlePrune: session => continuity.maybeIdlePrune(session),
    restrictGroupTurn: key => continuity.guard(key?.sessionId, () => continuity.restrictGroupTurn(key)) ?? false,
    isProtectedEvent: (id, seq) => continuity.guard(id, () =>
      protectedSeqs(continuity, service(ctx, 'sessions')?.get?.(id) ?? { id }).has(seq)) ?? true,
    ...Object.fromEntries(['getProtectedMessageIds', 'isGroupRestrictedTurn', 'registerTrustedStreamClone',
      'isTrustedStreamRequest'].map(method => [method, continuity[method].bind(continuity)])),
    forgetMaterial: (ids, info) => continuity.forgetMaterial(ids, info),
    hasPendingCapsule: (id) => validSessionId(id) && (continuity.guard(id, () => pending(continuity.store.trigger(id))) ?? false),
    getState: (id, opts) => continuity.guard(id, () => continuity.getState(id, opts)) ?? null,
    getDiagnostics: (id) => continuity.guard(id, () => continuity.getDiagnostics(id)) ?? null,
    recordAuxiliaryUsage: (sessionId, kind, usage, meta) => continuity.guard(sessionId,
      () => continuity.recordAuxiliaryUsage(sessionId, kind, usage, meta)) ?? false,
  }));
  return continuity;
}

export default { name, apply, Config };
