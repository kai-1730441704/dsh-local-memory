import {
  assistantCompleted, compactionInfo, eventMessage, foldWorkingEvent, protectedEvent, replaceOp,
} from '../runtime.js';
import {
  isCompactionSource, isHumanMessage, language, messageText, publicRecord, safeText,
} from '../sanitizer.js';
import { isNoOpAssistant } from './rules.js';
import {
  checkpoint, deferPrivacy, excludePosition, forgetVector, isPruneEvent, protectedSeqs,
  restrictedEvent, sameForgetVector, sealPrivacy,
} from './privacy.js';
import { matchesScope } from './exposure.js';
import { cacheRatio } from './metrics.js';
import { samplingBlocked } from './cache-audit.js';
import { summaryTag } from './evidence.js';

function requestUsage(data) {
  if (data.usage !== undefined || !Array.isArray(data.stream)) return data.usage;
  // DSH assistant/attempt may carry only the raw stream.
  const last = data.stream.findLast(entry => (entry?.chunk ?? entry)?.type === 'usage');
  return (last?.chunk ?? last)?.usage;
}

export const eventsMethods = {
  foldEvent(record, event, now, policy = this.exposure(record.session.id)) {
    if (record.excluded.has(event.seq) || policy.excluded || protectedEvent(event) || restrictedEvent(this, event, policy)) return;
    let channel = 'web';
    if (event.type === 'user/message') {
      const message = eventMessage(event.data);
      if (!isHumanMessage(message, event.data)) return;
      const source = message?.source ?? event.data?.source;
      channel = safeText(source?.platform ?? source?.channel, 32) || 'web';
    } else if (event.type === 'assistant/message') {
      if (isNoOpAssistant(event.data)) return;
    }
    const previous = record.window.commitments[0];
    foldWorkingEvent(record, event, {
      now, channel, privateMode: policy.privateMode, shielded: policy.shielded,
    });
    if (record.window.commitments[0] !== previous) record.window.commitments[0].seq = event.seq;
  },

  isReplacement(event, { summaryId, generationAdvanced }) {
    if (event.type !== 'user/message') return false;
    const operation = replaceOp(event);
    if (operation === 'replace') return true;
    const source = eventMessage(event.data)?.source ?? event.data?.source;
    // Live events use the surface generation. Restore can correlate a metadata-free checkpoint to its summary.
    return operation == null && isCompactionSource(source)
      && (generationAdvanced === true || (Boolean(summaryId) && source.compactionId === summaryId));
  },

  attestedReplacement(record, event, replay, policy = {}) {
    const message = eventMessage(event?.data);
    if (event?.type !== 'user/message' || !checkpoint(message)) return false;
    if (replay) {
      if (replay.has(event.seq) || record.excluded.has(event.seq)) return false;
      const meta = this.store.checkpointMeta(record.session.id);
      return Boolean(meta && meta.replace_seq === event.seq
        && (meta.mode === 'public_slice' || meta.mode === 'clean')
        && matchesScope(meta.source_scope, record.scope));
    }
    const plan = this.compactions.get(record.session);
    if (!plan || !(plan.mode === 'public_slice' || plan.mode === 'clean') || !plan.journalApplied
        || typeof plan.summaryTag !== 'string' || policy.hidden || policy.excluded
        || policy.restricted || policy.bystanderFrozen || policy.recallDenied
        || !matchesScope(plan.scope, policy.scope)) return false;
    try {
      if (!sameForgetVector(plan, forgetVector(this, policy))) return false;
    } catch { return false; }
    const text = messageText(message);
    const body = /<compacted-summary>\s*([\s\S]*?)\s*<\/compacted-summary>/iu.exec(text)?.[1] ?? text.trim();
    return plan.summaryTag === summaryTag(this, record.session.id, body);
  },

  onEvent(session, event) {
    const agent = this.agent(session?.id);
    if (!this.canTrack(session, agent)) return;
    if (this.forgetWritePending && !protectedEvent(event) && !this.exposure(session.id, true).excluded) this.sealForgets();
    const record = this.record(session, event.seq);
    const id = session.id;
    const data = event.data ?? {};
    const now = this.now();
    record.lastSeq = Math.max(event.seq, record.lastSeq);
    const policy = this.exposure(id);
    const replaceGen = session.surface?.replaceGeneration ?? record.replaceGen;
    const replace = this.isReplacement(event, { generationAdvanced: replaceGen > record.replaceGen });
    record.replaceGen = replaceGen;
    if (record.resumedProtectedTurn && (event.type === 'turn/start' || event.type === 'turn/end'
      || event.type === 'user/message')) {
      if (event.type !== 'turn/end') record.protectedTurn = false;
      record.resumedProtectedTurn = false;
    }
    const restricted = this.trackRestricted(record, event, undefined, policy);
    if (isPruneEvent(event) && (restricted || policy.excluded || policy.restricted || policy.bystanderFrozen
        || record.protectedTurn || record.restrictedTurn)) return;
    if (restricted) {
      if (event.type === 'turn/end' && !record.restrictedTurn) record.resumedProtectedTurn = record.protectedTurn = false;
      if (event.type === 'step/start') record.position = { turn: data.turn, step: data.step };
      this.clearClaim(this.inFlightClaims.get(id));
      record.summary = event.type === 'compaction/summary' ? { ...compactionInfo(data, event), seq: event.seq, summary: '' } : undefined;
      // Preserve the host's replacement generation, but keep the protected
      // checkpoint itself masked and out of the working state.
      if (replace && !record.restrictedTurn) return this.replacement(record, event);
      return;
    }
    if (event.type === 'compaction/start' || event.type === 'compaction/end' || event.type === 'session/end-seed') {
      const stats = this.compactions.get(session);
      if (event.type === 'compaction/end' && stats && !policy.hidden && !stats.skipAudit) {
        record.lastJournal = { journalApplied: stats.journalApplied, fallbackReason: stats.fallbackReason };
      }
      this.compactions.delete(session);
    }
    // Keep only positions until writes are permitted again.
    if (policy.excluded || record.protectedTurn || protectedEvent(event) || record.excluded.has(event.seq)) {
      if ((event.type === 'user/message' && !replace) || event.type === 'turn/start') record.protectedTurn = true;
      if (event.type === 'turn/end') record.protectedTurn = false;
      excludePosition(record, event.seq);
      const pending = deferPrivacy(this, id);
      pending.seqs.set(event.seq, 'private');
      if (replace && checkpoint(eventMessage(data))) {
        pending.commits.push({ seq: event.seq, now, stats: {
          mode: 'private_short_circuit', ...forgetVector(this, policy),
        } });
      }
      record.summary = undefined;
      this.clearClaim(this.inFlightClaims.get(id));
      return;
    }
    sealPrivacy(this, id);
    if (replace) return this.replacement(record, event);

    this.observeTools?.(record, event, policy, now);

    // Only live host events count. Resume replays captureSummary separately.
    if (event.type === 'assistant/message' || event.type === 'assistant/attempt' || event.type === 'compaction/summary') {
      const compact = event.type === 'compaction/summary';
      const stats = compact && this.compactions.get(session);
      if (!stats?.auditHandled && !stats?.skipAudit && ![event, event.meta, data, data.meta].some(samplingBlocked)) {
        this.guard(id, () => this.recordCacheUsage(session, compact ? 'compaction' : 'main', requestUsage(data), data, policy));
      }
    }

    if (record.saved?.state.admissionJournal && this.needsAdmission(event)) {
      this.guard(id, () => this.store.withoutBusyWait(() => this.store.admit(id, event.seq)));
    }

    this.foldEvent(record, event, now, policy);
    switch (event.type) {
      case 'step/start': record.position = { turn: data.turn, step: data.step }; break;
      case 'step/end':
        if (++record.steps % 6 === 0) this.checkpoint(record, 'rolling_step');
        break;
      case 'turn/end':
        this.clearClaim(this.inFlightClaims.get(id), { unlessSettling: true });
        this.checkWedged(record);
        this.checkpoint(record, 'turn_end');
        break;
      case 'assistant/attempt': this.clearClaim(this.inFlightClaims.get(id)); break;
      case 'assistant/message':
        if (assistantCompleted(data)) this.recordPostCompactMetrics(record, event);
        this.acceptAssistant(record, event);
        break;
      case 'compaction/start':
        record.activeCompaction = { ...compactionInfo(data, event), startSeq: event.seq };
        void this.guard(id, () => this.flush(record, 'hard', 'compaction_start'));
        if (data.turn == null && typeof agent?.whenIdle === 'function') {
          void Promise.resolve().then(() => agent.whenIdle()).then(() =>
            this.guard(id, () => this.checkWedged(record))).catch(() => {});
        }
        break;
      case 'compaction/summary':
        this.captureSummary(record, event);
        break;
      case 'compaction/prune':
        this.guard(id, () => this.cacheAuditFor(session, policy)?.mark('prune'));
        this.store.audit(id, 'compaction_prune', now, { seq: event.seq });
        break;
      case 'compaction/end':
        if (record.activeCompaction?.compactionId === safeText(data.compactionId, 90)) {
          record.activeCompaction = undefined;
          record.wedged = false;
        }
        record.summary = undefined;
        break;
      case 'session/end-seed':
        if (record.activeCompaction?.startSeq < event.seq) {
          record.activeCompaction = undefined;
          record.wedged = false;
        }
        break;
    }
  },

  needsAdmission(event) {
    if (event.type === 'user/message') return !isCompactionSource(eventMessage(event.data)?.source ?? event.data?.source);
    return ['turn/start', 'assistant/message', 'working-directory/change', 'tool/call', 'todo/write'].includes(event.type);
  },

  captureSummary(record, event) {
    const data = event.data ?? {};
    const info = compactionInfo(data, event);
    const source = data.shadowedSeqs ?? data.sourceEventSeqs;
    const seqs = Array.isArray(source) && new Set(source);
    const plan = this.compactions.get(record.session);
    const policy = this.exposure(record.session.id);
    const protectedSpan = plan?.touched || (plan && (!sameForgetVector(plan, forgetVector(this, policy))
      || !matchesScope(plan.scope, policy.scope))) ||
      [...protectedSeqs(this, record.session)].some(seq => seqs ? seqs.has(seq)
        : !info.shadowedRange || (seq >= info.shadowedRange.start && seq <= info.shadowedRange.end));
    const summary = Array.isArray(data.summary) ? messageText({ content: data.summary }) : data.summary;
    record.summary = { ...info, seq: event.seq, cacheReadRatio: policy.hidden || plan?.skipAudit ? null : cacheRatio(data.usage),
      summary: !protectedSpan && !policy.hidden && publicRecord(data) ? safeText(summary) : '' };
    if (record.activeCompaction && record.summary.compactionId === record.activeCompaction.compactionId) {
      record.activeCompaction.shadowedRange ??= record.summary.shadowedRange;
    }
  },

  replacement(record, event, reason = 'compaction_replace') {
    const id = record.session.id;
    const data = event.data ?? {};
    const message = eventMessage(data);
    const source = message?.source ?? data.source;
    const summary = record.summary;
    const compactionId = summary?.compactionId || safeText(source?.compactionId, 90)
      || record.activeCompaction?.compactionId;
    const masked = record.excluded.has(event.seq);
    const metrics = !masked && this.metricsEnabled(id) && [data, message, message?.source, data.source].every(publicRecord)
      ? { summaryLanguage: language(messageText(message)), baseline: record.baseline } : undefined;
    const plan = this.compactions.get(record.session);
    // Do not bless a request begun before a concurrent forget with the new epoch.
    const policy = this.exposure(id);
    const version = reason === 'crash_resumed' ? { workerForgetEpoch: 0, localForgetRevision: 0 }
      : plan ?? { ...forgetVector(this, policy), scope: policy.scope };
    const provenance = { ...version, mode: masked ? 'private_short_circuit' : (plan?.mode ?? 'native_fallback'),
      cacheReadRatio: masked || policy.hidden || plan?.skipAudit ? null : plan?.cacheReadRatio ?? summary?.cacheReadRatio };
    if (provenance.evidence) {
      const text = messageText(message);
      const body = /<compacted-summary>\s*([\s\S]*?)\s*<\/compacted-summary>/iu.exec(text)?.[1] ?? text.trim();
      if (masked || !checkpoint(message) || policy.hidden || policy.restricted || policy.recallDenied
          || !matchesScope(plan.scope, policy.scope) || !sameForgetVector(plan, forgetVector(this, policy))
          || plan.summaryTag !== summaryTag(this, id, body)) delete provenance.evidence;
    }
    const gen = this.store.open(id, reason, this.now(), {
      replaceSeq: event.seq, compactionId, metrics, checkpoint: provenance,
    });
    if (!gen) return;
    if (reason !== 'crash_resumed' && !policy.hidden && !plan?.skipAudit) {
      this.guard(id, () => this.cacheAuditFor(record.session, policy)?.mark('compaction'));
      if (!masked && plan?.journalApplied && matchesScope(plan.scope, policy.scope)) record.scopeChanged = false;
    }
    record.pressureStage = 0;
    record.overflowRecovery = false;
    record.thresholds = undefined;
    if (!this.exposure(id).hidden) {
      this.store.audit(id, 'compaction_replace', this.now(), {
        seq: event.seq, gen, ...(summary ? {
          summarySeq: summary.seq, provider: summary.provider, model: summary.model, shadowedRange: summary.shadowedRange,
        } : compactionInfo({}, event)),
      });
    }
    if (reason !== 'crash_resumed') {
      this.checkpoint(record, reason, { sync: false });
      void this.guard(id, () => this.enrich(record, this.store.trigger(id)));
    }
  },
};
