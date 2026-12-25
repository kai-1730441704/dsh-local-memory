import { isDeepStrictEqual } from 'node:util';
import { canDisclose, legacyDesktopScope, matchesScope } from './exposure.js';
import { excludePosition, isPruneEvent, protectedSeqs, sealPrivacy } from './privacy.js';
import { freshHandoff } from '../capsule.js';
import { eventsSince, localWorkingState, prefixStamp, protectedEvent, publicWorkingState } from '../runtime.js';
import { safeText } from '../sanitizer.js';
import { pending, seqOf } from './rules.js';

export const bootstrapMethods = {
  record(session, beforeSeq = Infinity) {
    const cached = this.live.get(session.id);
    const policy = this.exposure(session.id);
    const { scope } = policy;
    if (cached?.session === session && matchesScope(cached.scope, scope)) return cached;
    if (cached) {
      cached.forgotten = true;
      this.clearClaim(this.inFlightClaims.get(session.id));
    }
    const invalidated = this.pendingPrivacy.get(session.id)?.invalidateFrom != null;
    const stored = invalidated ? undefined : this.store.read(session.id);
    const saved = matchesScope(stored?.state?.scope, scope) ? stored : undefined;
    const scopeChanged = Boolean(cached?.scopeChanged || (cached && !matchesScope(cached.scope, scope)) || (stored && !saved));
    if (cached && ['profileId', 'identityScope', 'bindingInstanceId'].some(k => cached.scope[k] !== scope[k])) {
      this.cacheAudits.delete(session);
    } else if (cached && !policy.hidden) this.cacheAudits.get(session)?.mark('policy');
    const window = invalidated ? undefined : this.store.window(session.id);
    const record = {
      activeCompaction: cached?.session === session ? cached.activeCompaction : undefined,
      tools: cached?.session === session ? cached.tools : {
        turnsSinceLastTool: 0, lastToolResultAt: null, prunedCurrentBurst: false, burst: 0,
        idlePruneCount: 0, lastIdlePruneReclaimedChars: 0,
      },
      session, scope, scopeChanged, saved, state: localWorkingState(saved?.state, this.now()),
      excluded: protectedSeqs(this, { id: session.id }),
      protectedIds: cached?.protectedIds ?? new Set(),
      window: window && matchesScope(window.scope, scope) ? window : { scope, updatedAt: 0, commitments: [] },
      lastSeq: seqOf(session), steps: 0, baseline: saved?.state?.baseline ?? 'other',
      replaceGen: session.surface?.replaceGeneration ?? 0, pressureStage: 0,
    };
    if (!saved && !this.exposure(session.id).excluded) {
      const cwd = safeText(session.header?.cwd, 150);
      if (cwd) {
        record.state.cwd = cwd;
        record.state.cwdAt = record.state.lastWorkAt = this.now();
      }
    }
    const inherited = session.inheritedEventCount ?? 0, parent = session.header?.parentSession;
    const source = this.live.get(typeof parent === 'string' ? parent : parent?.id ?? parent?.sessionId);
    const log = eventsSince(session);
    if (inherited) {
      const verified = source && isDeepStrictEqual(log.slice(0, inherited), eventsSince(source.session).slice(0, inherited));
      const denied = verified && this.guard(session.id, () => protectedSeqs(this, source.session));
      for (let n = 0; n < inherited; n++) if (!denied || denied.has(n)) excludePosition(record, n);
    }
    const redacted = this.store.redacted(session.id);
    for (const [seq, kind] of this.pendingPrivacy.get(session.id)?.seqs ?? []) redacted.set(seq, kind);
    for (const event of log) if (event.seq < beforeSeq) this.trackRestricted(record, event, redacted);
    this.live.set(session.id, record);
    return record;
  },

  async onCreated(agent, source) {
    const session = agent?.session;
    if (!this.canTrack(session, agent)) return;
    if (this.forgetWritePending && !this.exposure(session.id, true).excluded) this.sealForgets();
    const record = this.record(session);
    if (record.created) return;
    record.created = true;
    const now = this.now();
    const resume = source === 'resume';
    if (!resume && source !== 'startup' && source !== 'fork') return;
    if (this.exposure(session.id).excluded) return;
    sealPrivacy(this, session.id);
    if (!resume) {
      record.resetAt = now;
      const parent = session.header?.parentSession;
      const seeded = Boolean(parent || source === 'fork' || session.header?.isSeeded === true || (session.inheritedEventCount ?? 0) > 0);
      const parentId = typeof parent === 'string' ? parent : parent?.id ?? parent?.sessionId;
      if (parentId && !record.excluded.size && canDisclose(this.exposure(session.id), record)
          && canDisclose(this.exposure(parentId), this.live.get(parentId))) {
        const parentSnapshot = this.store.read(parentId)?.state;
        const parentScope = this.exposure(parentId).scope;
        const allowed = matchesScope(parentSnapshot?.scope, parentScope) &&
          parentScope.bindingInstanceId === record.scope.bindingInstanceId;
        const parentState = localWorkingState(allowed ? parentSnapshot : undefined, now);
        record.state = { ...record.state, ...parentState, cwd: record.state.cwd || parentState.cwd };
      }
      record.window = { scope: record.scope, updatedAt: 0, commitments: [] };
      record.handoff = seeded ? '' : freshHandoff(this.config.handoffPath, now);
      this.checkpoint(record, seeded ? 'fork' : 'startup', { sync: false });
      this.store.open(session.id, seeded ? 'fork' : 'new_session', now);
    } else {
      const saved = record.saved?.state;
      const existing = this.store.trigger(session.id);
      // Never re-fold a previous owner's log into a new binding.
      if (!saved && (!existing || record.scope.bindingInstanceId != null)) return;
      const diverged = saved?.logSeq >= 0 && (saved.logSeq > record.lastSeq
        || saved.prefixStamp !== prefixStamp(record, saved.logSeq));
      if (diverged) {
        record.state = publicWorkingState();
        record.window = { scope: record.scope, updatedAt: 0, commitments: [] };
        record.baseline = 'other';
        this.store.audit(session.id, 'restored_log_changed', now);
      }
      record.resetAt = now;
      if (diverged) this.store.open(session.id, 'crash_resumed', now, { rebase: true });
      const foldFrom = (diverged ? -1 : saved?.logSeq ?? -1) + 1;
      const replaceFrom = (diverged ? -1 : existing?.replace_seq ?? -1) + 1;
      const since = Math.max(session.inheritedEventCount ?? 0, Math.min(foldFrom, replaceFrom));
      const policy = this.exposure(session.id);
      const admitted = this.store.admitted(session.id);
      const redacted = this.store.redacted(session.id);
      let privateCompaction = false;
      for (const event of eventsSince(session, since)) {
        // record() already checked each prune against its own source and content.
        if (isPruneEvent(event)) continue;
        // A crash can leave a protected turn without its terminal event.
        if (event.type === 'turn/start') record.protectedTurn = false;
        const unchecked = saved?.admissionJournal && event.seq > saved.logSeq && !admitted.has(event.seq);
        if (event.type === 'compaction/start') privateCompaction = unchecked || record.excluded.has(event.seq) || protectedEvent(event);
        if (event.type === 'compaction/end' || event.type === 'session/end-seed') privateCompaction = false;
        if (privateCompaction || (unchecked && this.needsAdmission(event))
          || record.excluded.has(event.seq) || protectedEvent(event) || record.protectedTurn) {
          excludePosition(record, event.seq);
          if ((!privateCompaction && event.type === 'user/message' && !this.isReplacement(event, {})) || event.type === 'turn/start') record.protectedTurn = true;
          if (event.type === 'turn/end') record.protectedTurn = false;
          record.summary = undefined;
          continue;
        }
        if (event.type === 'compaction/summary') this.captureSummary(record, event);
        else if (this.isReplacement(event, { summaryId: record.summary?.compactionId })) {
          if (event.seq >= replaceFrom) this.replacement(record, event, 'crash_resumed');
        } else if (event.type === 'compaction/end' || event.type === 'session/end-seed') {
          record.summary = undefined;
        } else if (event.seq >= foldFrom && !redacted.has(event.seq)) {
          this.foldEvent(record, event, now, policy);
        }
      }
      record.summary = undefined;
      record.resumedProtectedTurn = record.protectedTurn;
      const restored = this.store.trigger(session.id);
      if (record.saved || pending(restored)) {
        if (!pending(restored)) {
          this.store.open(session.id, 'crash_resumed', now);
        } else if (restored.reason !== 'crash_resumed') {
          this.store.setRestoreReason(session.id, restored.pending_gen, 'crash_resumed', now);
        }
        this.checkpoint(record, 'resume', { sync: false });
      }
    }
    const trigger = this.store.trigger(session.id);
    if (pending(trigger) && trigger.reason !== 'fork') await this.enrich(record, trigger);
  },

  async enrich(record, trigger) {
    const initial = this.exposure(record.session.id);
    if (!canDisclose(initial, record) || !matchesScope(record.scope, initial.scope)) return;
    const revision = this.forgetRevision;
    const legacy = legacyDesktopScope(this, initial.scope);
    const result = await this.worker.enrich({
      ...(legacy ? {} : {
        authVersion: initial.authVersion, binding_epoch: initial.binding_epoch,
        profile_id: initial.scope.profileId, identity_scope: initial.scope.identityScope,
      }),
      session_id: record.session.id, kind: trigger.reason, zone: 'normal', max_items: 5,
    });
    const current = this.exposure(record.session.id);
    if (!result || this.closed || this.live.get(record.session.id) !== record || !canDisclose(current, record)
        || revision !== this.forgetRevision || !matchesScope(initial.scope, current.scope)
        || initial.authVersion != null && result.authVersion !== initial.authVersion) return;
    if (this.store.trigger(record.session.id)?.pending_gen === trigger.pending_gen) {
      record.enrichment = { scope: initial.scope, gen: trigger.pending_gen, result };
    }
  },
};
