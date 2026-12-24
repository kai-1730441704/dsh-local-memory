import { canDisclose, legacyDesktopScope, matchesScope } from './exposure.js';
import { RECENT_MS, buildCapsule, buildWorkFold, freshHandoff, recentNormal } from '../capsule.js';
import { freshDialogue, localWorkingState, scopeSessionId, sessionSubagent } from '../runtime.js';
import { pending, validSessionId } from './rules.js';
import { CONTINUITY_POLICY } from '../policy-tuning.js';

// A preassembled capsule may be sent much later, without another render.
function workLifetime(capsule, state, now) {
  if (!capsule.includes('【工作折页】')) return {};
  const ttl = CONTINUITY_POLICY.workFocusTtlMs;
  const dates = [state.lastWorkAt, state.cwdAt, state.pathsAt, state.todosAt]
    .filter(at => Number.isFinite(at) && at <= now && at + ttl > now);
  return { workRenderedAt: now, workExpiresAt: dates.length ? Math.min(...dates) + ttl : now };
}

export const viewMethods = {
  renderCapsule(context) {
    const id = scopeSessionId(context);
    const subject = context?.session ?? context?.agent?.session ?? context?.scope?.session ?? context?.scope;
    if (!validSessionId(id) || sessionSubagent(subject, context?.agent ?? context?.scope)) return '';
    return this.guard(id, () => {
      const record = this.live.get(id);
      if (record && !this.canTrack(record.session)) return '';
      const trigger = this.store.trigger(id);
      const policy = this.exposure(id);
      const privateMode = !canDisclose(policy, record) || record && !matchesScope(record.scope, policy.scope);
      if (!pending(trigger) && !record?.wedged && !(this.config.compactAlertEnabled && record?.pressureStage)) return '';
      const now = this.now();
      if (policy.workOnly && record && !record.protectedTurn && !record.restrictedTurn && !record.queuedRestriction
          && matchesScope(record.scope, policy.scope)) {
        const fold = buildWorkFold(record.state, { now, workLocked: true });
        const capsule = buildCapsule({ trigger, now, workLocked: true,
          state: fold && { ...fold, lastWorkAt: record.state.lastWorkAt }, baseline: 'chinese', wedged: record.wedged });
        record.rendered = fold && capsule.includes('【工作折页】')
          ? { scope: policy.scope, capsule, workOnly: true, ...workLifetime(capsule, record.state, now) } : undefined;
        return capsule;
      }
      const enrichment = !privateMode && matchesScope(record?.enrichment?.scope, policy.scope) && record?.enrichment?.gen === trigger?.pending_gen
        ? record?.enrichment?.result : undefined;
      const visible = (sourceId, window) => {
        const source = this.exposure(sourceId);
        return canDisclose(source, this.live.get(sourceId)) && (!window || matchesScope(window.scope, source.scope)
          && window.scope?.bindingInstanceId === policy.scope.bindingInstanceId);
      };
      const startup = trigger?.reason === 'new_session' || (trigger?.reason === 'crash_resumed'
        && record?.saved?.state?.logSeq === -1 && !record.window.updatedAt);
      const windows = !pending(trigger) || privateMode || trigger.reason === 'fork' ? []
        : startup ? this.store.windows(now - RECENT_MS, now, visible)
          : [record?.window ?? this.store.window(id)].filter(w => w && matchesScope(w.scope, policy.scope));
      const saved = record?.saved?.state ?? this.store.read(id)?.state;
      const savedState = !privateMode && matchesScope(saved?.scope, policy.scope) ? saved : undefined;
      const recent = recentNormal(windows, enrichment, now, visible,
        enrichment && legacyDesktopScope(this, policy.scope) ? id : undefined);
      const source = windows[0]?.scene ?? savedState;
      const state = localWorkingState(source, now);
      const capsule = buildCapsule({
        trigger, state, now,
        recent, identityAnchor: this.config.identityAnchor,
        handoff: record?.handoff && freshHandoff(record.handoff, now),
        wedged: record?.wedged, compactAlert: this.config.compactAlertEnabled && record?.pressureStage > 0,
        privateMode, shielded: policy.shielded, workLocked: Boolean(policy.workLocked),
        workText: record?.state?.lastUser || undefined, baseline: record?.baseline ?? savedState?.baseline ?? 'other',
      });
      if (record) record.rendered = privateMode ? undefined : { scope: policy.scope, capsule, ...workLifetime(capsule, state, now) };
      return capsule;
    }) ?? '';
  },

  getState(id, opts = {}) {
    if (!validSessionId(id) || this.closed || this.pendingForgets.has(id)) return null;
    const snapshot = this.store.read(id);
    const trigger = this.store.trigger(id);
    if (!snapshot && !trigger) return null;
    const now = this.now();
    const policy = this.exposure(id);
    const state = snapshot && canDisclose(policy, this.live.get(id)) && matchesScope(snapshot.state.scope, policy.scope)
      ? localWorkingState(snapshot.state, now) : null;
    if (state) {
      if (state.lastUser && state.lastUserAt == null && snapshot.updated_at != null && !freshDialogue(snapshot.updated_at, now)) {
        state.lastUser = '';
        delete state.userLocalOnly;
        delete state.userWork;
      }
      if (state.lastAssistant && state.lastAssistantAt == null && snapshot.updated_at != null && !freshDialogue(snapshot.updated_at, now)) {
        state.lastAssistant = '';
        delete state.assistantLocalOnly;
        delete state.assistantWork;
      }
      if (opts?.publicOnly === true) {
        if (state.userLocalOnly) state.lastUser = '';
        if (state.assistantLocalOnly) state.lastAssistant = '';
      }
    }
    return {
      sessionId: id, ...trigger,
      ...(snapshot ? { source_seq: snapshot.source_seq, revision: snapshot.revision, updated_at: snapshot.updated_at,
        ...(state ?? {}) } : {}),
    };
  },

  diagnosticsFor(record) {
    return {
      idlePruneRunning: Boolean(record?.tools?.running),
      thresholds: record?.thresholds ? { ...record.thresholds } : null,
      checkpoint: record?.saved ? { reason: record.saved.state.reason, sourceSeq: record.saved.source_seq,
        revision: record.saved.revision, elapsedMs: record.checkpointMs } : null,
      activeCompaction: record?.activeCompaction ? { ...record.activeCompaction,
        shadowedRange: record.activeCompaction.shadowedRange && { ...record.activeCompaction.shadowedRange } } : null,
      compaction_lock_wedged: record?.wedged === true,
    };
  },

  getDiagnostics(id) {
    if (this.closed || (id != null && !validSessionId(id))) return null;
    const compact = id && this.compactionMetrics(id);
    return {
      ...this.diagnosticsFor(this.live.get(id)),
      ...(id ? { ...compact, audit: this.store.audits(id), metricsEnabled: this.metricsEnabled(id) } : {}),
      ...(!id ? { sessions: [...this.live].map(([sessionId, record]) => ({ sessionId, ...this.diagnosticsFor(record) })) } : {}),
      metrics: { ...this.store.metrics(id), ...(id && { cacheAudit: compact.cacheAudit }) }, worker: this.worker.health(),
    };
  },

  forceCheckpoint(session) {
    if (!this.canTrack(session)) return false;
    if (this.forgetWritePending && !this.exposure(session.id, true).excluded) this.sealForgets();
    return this.guard(session.id, () => this.checkpoint(this.record(session), 'manual')) ?? false;
  },
};
