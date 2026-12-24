import { existsSync, mkdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { pathToFileURL } from 'node:url';
import { prepareContinuitySchema, runTx } from './migrations/index.js';
import { encodeEvidence } from './continuity/evidence.js';

function decode(value) {
  try { return JSON.parse(value); } catch (error) {
    throw Object.assign(new Error('Invalid continuity state in SQLite', { cause: error }), { code: 'continuity_state_invalid' });
  }
}

function openReader(file) {
  if (!existsSync(file)) return new DatabaseSync(':memory:', { readOnly: true });
  // Even a read-only SQLite handle can create sidecars on a checkpointed WAL file.
  // Immutable readers skip the WAL, so use a live reader if it has pending frames.
  const wal = statSync(file + '-wal', { throwIfNoEntry: false });
  if (wal?.size && !existsSync(file + '-shm')) {
    throw new Error('Continuity WAL requires recovery before private boot');
  }
  if (wal?.size || existsSync(file + '-journal')) return new DatabaseSync(file, { readOnly: true });
  return new DatabaseSync(pathToFileURL(file).href + '?immutable=1', { readOnly: true });
}

export class Store {
  constructor(config, canWrite = () => true) {
    this.profileId = config.profileId;
    this.identityScope = config.identityScope;
    this.statements = new Map();
    const writable = () => !config.readOnly && !config.privateMode && !config.noTrace && !config.noTraceMode && canWrite();
    if (!writable()) this.deferred = { config, canWrite: writable };
    this.openDatabase(config, Boolean(this.deferred));
  }

  openDatabase(config, readOnly = false) {
    const file = join(config.dataDir, 'continuity_state.sqlite');
    if (!readOnly) {
      mkdirSync(config.dataDir, { recursive: true });
      // Preflight checkpointed files before a writable catalog read can create sidecars.
      if (existsSync(file) && !existsSync(file + '-wal') && !existsSync(file + '-journal')) {
        const probe = openReader(file);
        try { prepareContinuitySchema(probe, { readOnly: true }); } finally { probe.close(); }
      }
    }
    const db = readOnly ? openReader(file) : new DatabaseSync(file);
    try {
      prepareContinuitySchema(db, { readOnly });
      this.db = db;
    } catch (error) {
      db.close();
      throw error;
    }
  }

  enableWrites() {
    if (!this.deferred) return;
    const { config, canWrite } = this.deferred;
    if (!canWrite()) throw new Error('private continuity store');
    const reader = this.db;
    this.openDatabase(config);
    reader.close();
    this.statements.clear();
    this.deferred = undefined;
  }

  key(sessionId) {
    if (typeof sessionId !== 'string' || !sessionId || sessionId.includes('\0')) throw new Error('Invalid continuity session ID');
    return `${this.profileId}\0${this.identityScope}\0${sessionId}`;
  }

  statement(sql) {
    if (this.deferred && !sql.trimStart().startsWith('SELECT')) this.enableWrites();
    if (!this.statements.has(sql)) {
      try { this.statements.set(sql, this.db.prepare(sql)); }
      catch (error) {
        if (this.deferred && error.message.startsWith('no such table:')) return { get: () => undefined, all: () => [] };
        throw error;
      }
    }
    return this.statements.get(sql);
  }

  transaction(action) {
    this.enableWrites();
    return runTx(this.db, action);
  }

  withoutBusyWait(action) {
    // The hard checkpoint precedes the host waterfall. A rival writer must not stall admission.
    this.enableWrites();
    this.db.exec('PRAGMA busy_timeout = 0');
    try { return action(); } finally { this.db.exec('PRAGMA busy_timeout = 5000'); }
  }

  exclude(sessionId, seq) {
    this.statement('INSERT OR IGNORE INTO continuity_excluded_event (key, seq) VALUES (?, ?)').run(this.key(sessionId), seq);
  }

  redact(id, seq, kind) {
    this.statement('INSERT OR IGNORE INTO continuity_redacted_seq (key, seq, kind) VALUES (?, ?, ?)')
      .run(this.key(id), seq, kind);
  }

  redacted(id) {
    return new Map(this.statement('SELECT seq, kind FROM continuity_redacted_seq WHERE key = ?')
      .all(this.key(id)).map(row => [row.seq, row.kind]));
  }

  checkpointMeta(id) {
    const row = this.statement('SELECT * FROM continuity_checkpoint_meta WHERE key = ?').get(this.key(id));
    if (!row) return;
    // SQLite preserves the spelling used by legacy column declarations in SELECT *.
    for (const name of Object.keys(row)) {
      const lower = name.toLowerCase();
      if (lower === name) continue;
      row[lower] = row[name];
      delete row[name];
    }
    if (row.source_scope) row.source_scope = decode(row.source_scope);
    return row;
  }

  instructionMismatch(id) {
    this.statement(`INSERT INTO continuity_checkpoint_meta (key, instruction_mismatch_count) VALUES (?, 1)
      ON CONFLICT (key) DO UPDATE SET instruction_mismatch_count = instruction_mismatch_count + 1`).run(this.key(id));
  }

  commitCheckpoint(id, seq, now, stats) {
    const epoch = stats.epoch ?? Math.max(stats.workerForgetEpoch ?? 0, stats.localForgetRevision ?? 0);
    this.statement(`INSERT INTO continuity_checkpoint_meta
      (key, replace_seq, forget_epoch, worker_forget_epoch, local_forget_revision, source_scope,
       created_at, mode, max_carry_gen, carry_count, summary_ratio, cache_read_ratio, evidence_meta_json, compaction_count)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
      ON CONFLICT (key) DO UPDATE SET replace_seq = excluded.replace_seq, forget_epoch = excluded.forget_epoch,
        worker_forget_epoch = excluded.worker_forget_epoch, local_forget_revision = excluded.local_forget_revision,
        source_scope = excluded.source_scope, evidence_meta_json = excluded.evidence_meta_json,
        created_at = excluded.created_at, mode = excluded.mode, max_carry_gen = excluded.max_carry_gen,
        carry_count = excluded.carry_count, summary_ratio = excluded.summary_ratio, cache_read_ratio = excluded.cache_read_ratio,
        compaction_count = compaction_count + 1 WHERE replace_seq < excluded.replace_seq`)
      .run(this.key(id), seq, epoch, stats.workerForgetEpoch ?? null, stats.localForgetRevision ?? null,
        stats.scope ? JSON.stringify(stats.scope) : null, now, stats.mode, stats.maxCarryGen ?? 0, stats.carryCount ?? 0,
        stats.summaryRatio ?? null, stats.cacheReadRatio ?? null, encodeEvidence(id, seq, stats));
  }

  // A crash may precede the next checkpoint. Record only permitted tail
  // positions, so entering no-trace requires no write, even for an existing session.
  admit(sessionId, seq) {
    this.statement('INSERT OR IGNORE INTO continuity_open_tail VALUES (?, ?)').run(this.key(sessionId), seq);
  }

  admitted(sessionId) {
    return new Set(this.statement('SELECT seq FROM continuity_open_tail WHERE key = ?')
      .all(this.key(sessionId)).map(row => row.seq));
  }

  excluded(sessionId) {
    return new Set(this.statement('SELECT seq FROM continuity_excluded_event WHERE key = ?')
      .all(this.key(sessionId)).map((row) => row.seq));
  }

  invalidateSnapshot(id, from) {
    const key = this.key(id);
    this.transaction(() => {
      const removed = this.statement('DELETE FROM session_continuity_state WHERE key=? AND source_seq>=?').run(key, from);
      if (removed.changes) this.statement('DELETE FROM continuity_window WHERE key=?').run(key);
    });
  }

  read(sessionId) {
    const row = this.statement(`SELECT source_seq, revision, boot_id, updated_at, state
      FROM session_continuity_state WHERE key = ?`).get(this.key(sessionId));
    return row && { ...row, state: decode(row.state) };
  }

  localForgetRevision() {
    return this.statement('SELECT revision FROM continuity_forget_state WHERE profile_id = ? AND identity_scope = ?')
      .get(this.profileId, this.identityScope)?.revision ?? 0;
  }

  meta(name) {
    const row = this.statement('SELECT value FROM continuity_meta WHERE profile_id=? AND identity_scope=? AND name=?')
      .get(this.profileId, this.identityScope, name);
    return row && decode(row.value);
  }

  // Commit the intent separately so a failed purge can be retried after restart.
  stageForgets(revision, targets, floors, epoch) {
    this.transaction(() => {
      const save = this.statement(`INSERT INTO continuity_meta VALUES (?, ?, ?, ?)
        ON CONFLICT (profile_id, identity_scope, name) DO UPDATE SET value=excluded.value`);
      save.run(this.profileId, this.identityScope, 'pendingForgets', JSON.stringify({ revision, targets: [...targets], epoch }));
      save.run(this.profileId, this.identityScope, 'forgetFloors', JSON.stringify([...floors]));
    });
  }

  staleSessions(epoch) {
    const rows = this.statement(`SELECT session_id, json_extract(state, '$.scope') AS scope
      FROM session_continuity_state WHERE profile_id=? AND identity_scope=?
      AND coalesce(json_extract(state, '$.workerForgetEpoch'), json_extract(state, '$.scope.forgetEpoch'), 0) < ?`)
      .all(this.profileId, this.identityScope, epoch);
    return new Map(rows.map(row => [row.session_id, row.scope && decode(row.scope)]));
  }

  forgetMaterial(sessionIds, revision = undefined, operationScopes, epoch) {
    this.transaction(() => {
      if (epoch > 0) {
        const prefix = `${this.profileId}\0${this.identityScope}\0`;
        this.statement(`DELETE FROM continuity_checkpoint_meta WHERE substr(CAST(key AS BLOB), 1, ?) = CAST(? AS BLOB)
          AND coalesce(worker_forget_epoch, 0) < ?`).run(Buffer.byteLength(prefix), prefix, epoch);
      }
      if (revision !== undefined) this.statement(`INSERT INTO continuity_forget_state VALUES (?, ?, ?)
        ON CONFLICT (profile_id, identity_scope) DO UPDATE SET revision = MAX(revision, excluded.revision)`)
        .run(this.profileId, this.identityScope, revision);
      for (const id of sessionIds) {
        const key = this.key(id);
        for (const table of ['session_continuity_state', 'continuity_window', 'continuity_trigger',
          'continuity_open_tail', 'continuity_audit', 'continuity_metrics',
          'continuity_redacted_seq', 'continuity_checkpoint_meta']) {
          this.statement(`DELETE FROM ${table} WHERE key = ?`).run(key);
        }
      }
      if (operationScopes) this.statement("DELETE FROM continuity_meta WHERE profile_id=? AND identity_scope=? AND name='pendingForgets'")
        .run(this.profileId, this.identityScope);
    });
  }

  write(sessionId, snapshot, window, exclusions = []) {
    const key = this.key(sessionId);
    return this.transaction(() => {
      const result = this.statement(`INSERT INTO session_continuity_state VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (key) DO UPDATE SET source_seq = excluded.source_seq, revision = excluded.revision,
          boot_id = excluded.boot_id, updated_at = excluded.updated_at, state = excluded.state
        WHERE excluded.source_seq > source_seq OR (excluded.source_seq = source_seq AND excluded.revision > revision)`)
        .run(key, this.profileId, this.identityScope, sessionId, snapshot.source_seq, snapshot.revision,
          snapshot.boot_id, snapshot.updated_at, JSON.stringify(snapshot.state));
      if (result.changes && window) {
        for (const seq of exclusions) this.exclude(sessionId, seq);
        this.statement('DELETE FROM continuity_open_tail WHERE key = ? AND seq <= ?').run(key, snapshot.source_seq);
        this.statement(`INSERT INTO continuity_window VALUES (?, ?, ?, ?, ?) ON CONFLICT (key) DO UPDATE SET
          updated_at = excluded.updated_at, state = excluded.state`)
          .run(key, this.profileId, this.identityScope, window.updatedAt, JSON.stringify(window));
      }
      return result.changes > 0;
    });
  }

  windows(since, now, visible = () => true) {
    const page = this.statement(`SELECT w.updated_at, w.rowid AS cursor, w.state, s.session_id, s.state AS snapshot FROM continuity_window w
      JOIN session_continuity_state s ON s.key = w.key
      WHERE w.profile_id = ? AND w.identity_scope = ?
      AND w.updated_at > ? AND (w.updated_at, w.rowid) < (?, ?)
      ORDER BY w.updated_at DESC, w.rowid DESC LIMIT 32`);
    const windows = [];
    let at = now, cursor = Number.MAX_SAFE_INTEGER;
    for (;;) {
      const rows = page.all(this.profileId, this.identityScope, Math.max(0, since), at, cursor);
      for (const row of rows) {
        const window = decode(row.state);
        if (!visible(row.session_id, window)) continue;
        if (!windows.length) window.scene = decode(row.snapshot);
        windows.push({ ...window, session_id: row.session_id });
        if (windows.length === 20) return windows;
      }
      if (rows.length < 32) return windows;
      ({ updated_at: at, cursor } = rows.at(-1));
    }
  }

  window(sessionId) {
    const row = this.statement('SELECT state FROM continuity_window WHERE key = ?').get(this.key(sessionId));
    return row && decode(row.state);
  }

  trigger(sessionId) {
    return this.statement(`SELECT pending_gen, acknowledged_gen, ack_seq, replace_seq, compaction_id, reason, updated_at
      FROM continuity_trigger WHERE key = ?`).get(this.key(sessionId));
  }

  open(sessionId, reason, now, { replaceSeq, compactionId, metrics, checkpoint, rebase = false } = {}) {
    const key = this.key(sessionId);
    return this.transaction(() => {
      this.statement('INSERT OR IGNORE INTO continuity_trigger (key, updated_at) VALUES (?, ?)').run(key, now);
      if (rebase) {
        this.statement('DELETE FROM continuity_checkpoint_meta WHERE key = ?').run(key);
        this.statement('UPDATE continuity_trigger SET replace_seq = -1 WHERE key = ?').run(key);
        this.statement("DELETE FROM continuity_metrics WHERE key = ? AND json_array_length(replies) < 3").run(key);
      }
      if (replaceSeq != null) {
        const updated = this.statement(`UPDATE continuity_trigger SET pending_gen = pending_gen + 1, reason = ?,
          replace_seq = ?, compaction_id = ?, updated_at = ? WHERE key = ? AND replace_seq < ?
          RETURNING pending_gen`).get(reason, replaceSeq, compactionId ?? null, now, key, replaceSeq);
        if (updated && checkpoint) this.commitCheckpoint(sessionId, replaceSeq, now, checkpoint);
        if (updated && metrics) this.statement(`INSERT INTO continuity_metrics
          (key, gen, summary_language, baseline, last_reply_seq) VALUES (?, ?, ?, ?, ?)`)
          .run(key, updated.pending_gen, metrics.summaryLanguage, metrics.baseline, replaceSeq);
        if (updated) this.statement(`DELETE FROM continuity_metrics WHERE key = ? AND gen < ?`)
          .run(key, updated.pending_gen - 127);
        return updated?.pending_gen;
      }
      return this.statement(`UPDATE continuity_trigger SET pending_gen = pending_gen + 1, reason = ?,
        updated_at = ? WHERE key = ? RETURNING pending_gen`).get(reason, now, key).pending_gen;
    });
  }

  setRestoreReason(sessionId, gen, reason, now) {
    this.statement(`UPDATE continuity_trigger SET reason = ?, updated_at = ?
      WHERE key = ? AND pending_gen = ? AND acknowledged_gen < ?`)
      .run(reason, now, this.key(sessionId), gen, gen);
  }

  acknowledge(sessionId, gen, seq, now) {
    return this.transaction(() => this.statement(`
      UPDATE continuity_trigger SET acknowledged_gen = ?, ack_seq = ?, updated_at = ?
      WHERE key = ? AND pending_gen = ? AND acknowledged_gen < ?
    `).run(gen, seq, now, this.key(sessionId), gen, gen).changes > 0);
  }

  audit(sessionId, kind, now, details = {}) {
    const key = this.key(sessionId);
    this.transaction(() => {
      this.statement('INSERT INTO continuity_audit (key, at, kind, details) VALUES (?, ?, ?, ?)')
        .run(key, now, kind, JSON.stringify(details));
      this.statement(`DELETE FROM continuity_audit WHERE key = ? AND id < COALESCE(
        (SELECT id FROM continuity_audit WHERE key = ? ORDER BY id DESC LIMIT 1 OFFSET 127), 0)`).run(key, key);
    });
  }

  audits(sessionId, limit = 12) {
    return this.statement('SELECT at, kind, details FROM continuity_audit WHERE key = ? ORDER BY id DESC LIMIT ?')
      .all(this.key(sessionId), limit).map((row) => ({ ...row, details: decode(row.details) }));
  }

  metricsEnabled(sessionId, fallback) {
    const row = this.statement('SELECT metrics_enabled FROM continuity_settings WHERE key = ?').get(this.key(sessionId));
    return row ? row.metrics_enabled === 1 : fallback;
  }

  setMetrics(sessionId, enabled) {
    this.statement(`INSERT INTO continuity_settings VALUES (?, ?) ON CONFLICT (key)
      DO UPDATE SET metrics_enabled = excluded.metrics_enabled`).run(this.key(sessionId), Number(enabled));
  }

  replyMetric(sessionId, seq, language) {
    const key = this.key(sessionId);
    this.statement(`UPDATE continuity_metrics SET replies = json_insert(replies, '$[#]', ?), last_reply_seq = ?
      WHERE key = ? AND gen = (SELECT gen FROM continuity_metrics WHERE key = ? ORDER BY gen DESC LIMIT 1)
        AND last_reply_seq < ? AND json_array_length(replies) < 3`)
      .run(language, seq, key, key, seq);
  }

  metrics(sessionId) {
    const rows = sessionId
      ? this.statement('SELECT * FROM continuity_metrics WHERE key = ? ORDER BY gen DESC LIMIT 128').all(this.key(sessionId))
      : this.statement(`SELECT * FROM continuity_metrics WHERE substr(CAST(key AS BLOB), 1, ?) = CAST(? AS BLOB)
          ORDER BY rowid DESC LIMIT 128`)
        .all(Buffer.byteLength(`${this.profileId}\0${this.identityScope}\0`), `${this.profileId}\0${this.identityScope}\0`);
    const samples = rows.map(({ gen, summary_language, baseline, replies }) => {
      const replyLanguages = decode(replies);
      return { gen, summaryLanguage: summary_language, baseline, replyLanguages,
        persona_drift_score: baseline === 'chinese' && replyLanguages.length
          ? replyLanguages.filter((value) => value === 'english' || value === 'non-chinese').length / replyLanguages.length : null };
    });
    const observed = samples.filter((sample) => sample.persona_drift_score !== null);
    const eligible = samples.filter((sample) => sample.baseline === 'chinese');
    return { samples, englishSummaryRate: eligible.length
      ? eligible.filter((sample) => sample.summaryLanguage === 'english').length / eligible.length : null,
    persona_drift_score: observed.length
      ? observed.reduce((sum, sample) => sum + sample.persona_drift_score, 0) / observed.length : null };
  }

  close() {
    this.db.close();
  }
}
