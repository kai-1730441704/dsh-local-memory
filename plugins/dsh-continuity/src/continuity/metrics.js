import { eventMessage, eventsSince, service } from '../runtime.js';
import { language, messageText, publicRecord, safeText } from '../sanitizer.js';
import { isNoOpAssistant, validSessionId } from './rules.js';
import { toolResidue } from './pruner.js';
import { checkpointSeq, forgetVector, staleCheckpoint } from './privacy.js';
import { CacheAudit, normalizeUsage, samplingBlocked } from './cache-audit.js';

export function cacheRatio(usage) {
  return normalizeUsage(usage)?.hitRatio ?? null;
}

function activeSession(plugin, id) {
  return plugin.live.get(id)?.session ?? plugin.agent(id)?.session ?? service(plugin.ctx, 'sessions')?.get?.(id);
}

export const metricsMethods = {
  cacheAuditFor(session, policy) {
    if (!this.canTrack(session) || samplingBlocked(policy) || policy.hidden || policy.restricted
        || this.live.get(session.id)?.protectedTurn || !this.store.metricsEnabled(session.id, this.config.metricsEnabled)) return;
    let audit = this.cacheAudits.get(session);
    if (!audit) {
      audit = new CacheAudit(this.config.cacheAudit);
      this.cacheAudits.set(session, audit);
    }
    return audit;
  },

  recordCacheUsage(session, kind, usage, meta, policy = this.exposure(session.id)) {
    if (samplingBlocked(meta) || samplingBlocked(usage)) return false;
    return this.cacheAuditFor(session, policy)?.record(kind, usage, {
      at: this.now(), contentGeneration: session.surface?.contentGeneration,
      replaceGeneration: session.surface?.replaceGeneration, reusableHistoryTokens: meta?.reusableHistoryTokens,
    }) ?? false;
  },

  recordAuxiliaryUsage(sessionId, kind, usage, meta) {
    if (!validSessionId(sessionId) || !['distill', 'judge', 'aux'].includes(kind)) return false;
    const session = activeSession(this, sessionId);
    return Boolean(session && this.recordCacheUsage(session, kind, usage, meta));
  },

  compactionMetrics(id) {
    const session = activeSession(this, id);
    const meta = this.store.checkpointMeta(id);
    const stats = session && this.compactions.get(session);
    const journal = stats ?? this.live.get(id)?.lastJournal;
    const policy = this.exposure(id);
    const vector = forgetVector(this, policy);
    const pending = this.pendingPrivacy.get(id)?.commits ?? [];
    return {
      compactionCount: (meta?.compaction_count ?? 0) + new Set(pending.map(entry => entry.seq)).size,
      lastCompactionMode: stats?.mode ?? pending.at(-1)?.stats.mode ?? meta?.mode ?? null,
      maxCarryGen: stats?.maxCarryGen ?? meta?.max_carry_gen ?? 0,
      carryCount: stats?.carryCount ?? meta?.carry_count ?? 0,
      summaryRatio: stats?.summaryRatio ?? meta?.summary_ratio ?? null,
      cacheReadRatio: stats ? stats.cacheReadRatio ?? null : meta?.cache_read_ratio ?? null,
      journalApplied: journal?.journalApplied ?? null,
      fallbackReason: journal?.fallbackReason ?? null,
      cacheAudit: policy.hidden || policy.restricted ? null : this.cacheAudits.get(session)?.snapshot() ?? null,
      instructionMismatchCount: meta?.instruction_mismatch_count ?? 0,
      checkpointForgetStale: Boolean(session && checkpointSeq(session) != null && staleCheckpoint(session, vector, meta, policy.scope)),
      unprunedLargeToolChars: policy.excluded ? 0 : toolResidue(session, undefined, this.live.get(id)?.tools?.burst).chars,
      idlePruneCount: this.live.get(id)?.tools?.idlePruneCount ?? 0,
      idlePruneReplacementCount: this.live.get(id)?.tools?.idlePruneReplacementCount ?? 0,
      lastIdlePruneReplacements: this.live.get(id)?.tools?.lastIdlePruneReplacements ?? 0,
      lastIdlePruneReclaimedChars: this.live.get(id)?.tools?.lastIdlePruneReclaimedChars ?? 0,
    };
  },

  metricsEnabled(id) {
    return !this.exposure(id).hidden && this.store.metricsEnabled(id, this.config.metricsEnabled !== false);
  },

  recordPostCompactMetrics(record, event) {
    if (isNoOpAssistant(event.data)) return;
    const message = eventMessage(event.data);
    const text = messageText(message);
    if (!text.trim()) return;
    if (this.metricsEnabled(record.session.id) && [event.data, message, message?.source].every(publicRecord)) {
      this.store.replyMetric(record.session.id, event.seq, language(text));
    }
  },

  checkWedged(record) {
    if (record.protectedTurn || this.exposure(record.session.id).excluded) return;
    const lock = record.activeCompaction;
    if (!lock || record.wedged || this.live.get(record.session.id) !== record) return;
    for (const event of eventsSince(record.session, lock.startSeq + 1)) {
      if (event.type === 'session/end-seed' || (event.type === 'compaction/end'
          && safeText(event.data?.compactionId, 90) === lock.compactionId)) {
        record.activeCompaction = undefined;
        return;
      }
    }
    record.wedged = true;
    this.failure(record.session.id, 'compaction_lock_wedged');
    this.store.audit(record.session.id, 'compaction_lock_wedged', this.now(), { startSeq: lock.startSeq, compactionId: lock.compactionId });
  },
};
