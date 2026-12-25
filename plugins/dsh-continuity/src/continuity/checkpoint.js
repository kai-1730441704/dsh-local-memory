import { canDisclose, legacyDesktopScope, matchesScope } from './exposure.js';
import { deferPrivacy, forgetVector } from './privacy.js';
import { localWorkingState, prefixStamp, publicWorkingState, rawService, service } from '../runtime.js';
import { measurePressure } from '../thresholds.js';
import { OVERFLOW, hardFlushDeadline, untilAborted } from './rules.js';

export const checkpointMethods = {
  beforeQueuedTurn({ saved, scope, session }, positions) {
    const first = positions.reduce((a, b) => Math.min(a, b));
    if (first <= saved?.source_seq) {
      const pending = deferPrivacy(this, session.id);
      pending.invalidateFrom = Math.min(first, pending.invalidateFrom ?? Infinity);
      saved = undefined;
    }
    const previous = saved ? localWorkingState(saved.state, this.now()) : publicWorkingState();
    return { saved, state: previous, baseline: saved?.state.baseline ?? 'other',
      window: { scope, updatedAt: 0, commitments: [] }, rendered: undefined, enrichment: undefined };
  },

  checkpoint(record, reason, { sync = true } = {}) {
    const id = record.session.id;
    if (this.isGroupRestrictedTurn(id)) return false;
    const policy = this.exposure(id);
    if (record.forgotten || record.protectedTurn || policy.excluded || !matchesScope(record.scope, policy.scope)) return false;
    const now = this.now();
    const source_seq = Math.max(record.lastSeq, record.saved?.source_seq ?? -1);
    const revision = source_seq === record.saved?.source_seq ? record.saved.revision + 1 : 0;
    const started = performance.now();
    record.window.scope = policy.scope;
    if (record.enrichment && !matchesScope(record.enrichment.scope, policy.scope)) record.enrichment = undefined;
    const working = localWorkingState(record.state, now);
    const state = {
      ...working,
      logSeq: record.lastSeq, prefixStamp: prefixStamp(record, record.lastSeq), baseline: record.baseline,
      reason, scope: policy.scope, workerForgetEpoch: forgetVector(this, policy).workerForgetEpoch, admissionJournal: true,
    };
    const snapshot = { source_seq, revision, updated_at: now, boot_id: this.bootId, state };
    const gaps = [...record.excluded].filter(seq => seq > (record.saved?.state.logSeq ?? -1));
    if (!this.store.write(id, snapshot, record.window, gaps)) return false;
    record.state = working;
    record.saved = snapshot;
    record.checkpointMs = performance.now() - started;
    if (sync && canDisclose(this.exposure(id), record)) void this.worker.sync(this.workerParams(record, snapshot));
    return true;
  },

  workerParams(record, snapshot) {
    const { authVersion, binding_epoch, scope } = this.exposure(record.session.id);
    const legacy = legacyDesktopScope(this, scope);
    return {
      ...(legacy ? {} : {
        authVersion, binding_epoch,
        profile_id: scope.profileId, identity_scope: scope.identityScope,
      }),
      session_id: record.session.id,
      window_id: record.session.id, source_seq: snapshot.source_seq, revision: snapshot.revision,
      rolling_state: publicWorkingState(localWorkingState(snapshot.state, this.now())),
      active_episode_ver: null,
    };
  },

  async flush(record, level, reason) {
    if (this.isGroupRestrictedTurn(record.session.id)) return;
    if (record.forgotten || record.protectedTurn || this.exposure(record.session.id).excluded) return;
    const previous = record.saved?.state.logSeq ?? -1;
    const id = record.session.id;
    this.guard(id, () => this.store.withoutBusyWait(() => {
      if (level === 'hard') this.checkpoint(record, reason, { sync: false });
      this.store.audit(id, 'pre_compact_flush', this.now(), { level, reason, sourceSeq: record.lastSeq });
    }));
    const policy = this.exposure(id);
    if (!canDisclose(policy, record) || !matchesScope(record.scope, policy.scope)) return;
    if (record.hardFlush && level === 'hard') return record.hardFlush;
    const snapshot = {
      source_seq: Math.max(record.lastSeq, record.saved?.source_seq ?? -1),
      revision: record.saved?.revision ?? 0,
      state: { ...record.state },
    };
    const base = this.workerParams(record, snapshot);
    const commitments = (record.window?.commitments ?? [])
      .filter((c) => c && c.zone === 'normal' && c.text)
      .map(({ text, zone, open }) => ({ text, zone, open }));
    const flush = this.worker.flush({
      ...base,
      rolling_state: commitments.length ? { ...base.rolling_state, commitments } : base.rolling_state,
      level,
      source_seq_from: Math.min(record.lastSeq, previous + 1), source_seq_to: record.lastSeq,
    });
    if (level === 'soft') return flush;
    record.hardFlush = flush;
    try { await flush; } finally { if (record.hardFlush === flush) record.hardFlush = undefined; }
  },

  async preStep({ agent, signal } = {}, next) {
    const session = agent?.session;
    if (!this.canTrack(session, agent)) return next();
    const deadline = hardFlushDeadline(signal);
    const record = this.guard(session.id, () => this.record(session));
    let timer;
    if (record && !deadline.aborted) try {
      const policy = this.config.compaction ?? rawService(service(this.ctx, 'compaction'))?.config;
      const pressure = await untilAborted(Promise.race([
        measurePressure({ agent, signal, tokenMeter: service(this.ctx, 'tokenMeter'), llm: service(this.ctx, 'llm'), policy }),
        new Promise((resolve) => { timer = setTimeout(resolve, 100); }),
      ]), deadline);
      clearTimeout(timer);
      if (pressure && !this.closed && !deadline.aborted) {
        record.thresholds = pressure;
        record.overflowRecovery = false;
        const stage = pressure.currentTokens >= pressure.hardTokens ? 2 : pressure.currentTokens >= pressure.softTokens ? 1 : 0;
        const previous = record.pressureStage;
        record.pressureStage = stage;
        if (stage >= 2) {
          const flush = previous < 2 ? this.guard(session.id, () => this.flush(record, 'hard', 'hard_pressure')) : record.hardFlush;
          if (flush) await untilAborted(flush, deadline);
        } else if (stage >= 1 && previous < 1) {
          void this.guard(session.id, () => this.flush(record, 'soft', 'soft_pressure'));
        }
      }
    } catch {
      // Host routing and token measurement are optional inputs to the pressure hook.
    } finally {
      clearTimeout(timer);
    }
    try {
      return await next();
    } finally {
      if (record) this.guard(session.id, () => this.checkWedged(record));
    }
  },

  async requestFinish({ agent, reason, signal } = {}, next) {
    if (reason?.kind !== 'error' && reason?.kind !== 'aborted') return await next();
    return await this.requestError({ agent, failure: reason.failure, signal }, next, 'finish');
  },

  async requestError({ agent, failure, signal } = {}, next, hook = 'error') {
    const session = agent?.session;
    if (failure?.code !== OVERFLOW || !this.canTrack(session, agent)) return await next();
    const record = this.guard(session.id, () => this.record(session));
    if (record) {
      // Some hosts emit both hooks. Older hosts may omit the request signal.
      const prior = record.lastOverflow;
      const now = performance.now();
      if (prior && prior.hook !== hook && (signal && prior.signal
        ? signal === prior.signal : record.hardFlush || now - prior.at < 500)) return await next();
      const overflow = { hook, signal, at: now };
      record.lastOverflow = overflow;
      record.overflowRecovery = true;
      try {
        await this.guard(session.id, () => untilAborted(this.flush(record, 'hard', 'context_overflow'), hardFlushDeadline(signal)));
      } finally {
        overflow.at = performance.now();
      }
    }
    try {
      return await next();
    } finally {
      if (record) this.guard(session.id, () => this.checkWedged(record));
    }
  },
};
