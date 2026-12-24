import stores from '../_contracts/sqlite-stores.json' with { type: 'json' };
import { prepareSchema, SqliteMigrationError } from '../_shared/sqlite-migrate.js';

export { runTx } from '../_shared/sqlite-migrate.js';

// Old forget_epoch values were lossy maxima. Leave both new coordinates NULL.
const checkpointFields = {
  replace_seq: 'INTEGER NOT NULL DEFAULT -1',
  forget_epoch: 'INTEGER NOT NULL DEFAULT 0',
  worker_forget_epoch: 'INTEGER',
  local_forget_revision: 'INTEGER',
  source_scope: 'TEXT',
  created_at: 'INTEGER',
  mode: 'TEXT',
  max_carry_gen: 'INTEGER',
  carry_count: 'INTEGER',
  summary_ratio: 'REAL',
  cache_read_ratio: 'REAL',
  compaction_count: 'INTEGER NOT NULL DEFAULT 0',
  instruction_mismatch_count: 'INTEGER NOT NULL DEFAULT 0',
  evidence_meta_json: 'TEXT',
};

const initStatements = [
  `CREATE TABLE IF NOT EXISTS session_continuity_state (
    key TEXT PRIMARY KEY, profile_id TEXT NOT NULL, identity_scope TEXT NOT NULL,
    session_id TEXT NOT NULL, source_seq INTEGER NOT NULL, revision INTEGER NOT NULL,
    boot_id TEXT NOT NULL, updated_at INTEGER NOT NULL, state TEXT NOT NULL
  )`,
  `CREATE TABLE IF NOT EXISTS continuity_excluded_event (
    key TEXT NOT NULL, seq INTEGER NOT NULL, PRIMARY KEY (key, seq)
  ) WITHOUT ROWID`,
  `CREATE TABLE IF NOT EXISTS continuity_redacted_seq (
    key TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('private','restricted')),
    PRIMARY KEY (key, seq)
  ) WITHOUT ROWID`,
  `CREATE TABLE IF NOT EXISTS continuity_checkpoint_meta (
    key TEXT PRIMARY KEY,
    ${Object.entries(checkpointFields).map(([name, type]) => name + ' ' + type).join(',\n    ')}
  )`,
  `CREATE TABLE IF NOT EXISTS continuity_forget_state (
    profile_id TEXT NOT NULL, identity_scope TEXT NOT NULL, revision INTEGER NOT NULL,
    PRIMARY KEY (profile_id, identity_scope)
  ) WITHOUT ROWID`,
  `CREATE TABLE IF NOT EXISTS continuity_meta (
    profile_id TEXT NOT NULL, identity_scope TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY (profile_id, identity_scope, name)
  ) WITHOUT ROWID`,
  `CREATE TABLE IF NOT EXISTS continuity_open_tail (
    key TEXT NOT NULL, seq INTEGER NOT NULL, PRIMARY KEY (key, seq)
  ) WITHOUT ROWID`,
  `CREATE TABLE IF NOT EXISTS continuity_window (
    key TEXT PRIMARY KEY, profile_id TEXT NOT NULL, identity_scope TEXT NOT NULL,
    updated_at INTEGER NOT NULL, state TEXT NOT NULL
  )`,
  `CREATE INDEX IF NOT EXISTS continuity_window_recent
    ON continuity_window (profile_id, identity_scope, updated_at DESC)`,
  `CREATE TABLE IF NOT EXISTS continuity_trigger (
    key TEXT PRIMARY KEY, pending_gen INTEGER NOT NULL DEFAULT 0, acknowledged_gen INTEGER NOT NULL DEFAULT 0,
    ack_seq INTEGER, replace_seq INTEGER NOT NULL DEFAULT -1, compaction_id TEXT,
    reason TEXT, updated_at INTEGER NOT NULL
  )`,
  `CREATE TABLE IF NOT EXISTS continuity_audit (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL, at INTEGER NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL
  )`,
  `CREATE INDEX IF NOT EXISTS continuity_audit_key ON continuity_audit (key, id DESC)`,
  `CREATE TABLE IF NOT EXISTS continuity_metrics (
    key TEXT NOT NULL, gen INTEGER NOT NULL, summary_language TEXT NOT NULL, baseline TEXT NOT NULL,
    replies TEXT NOT NULL DEFAULT '[]', last_reply_seq INTEGER NOT NULL,
    PRIMARY KEY (key, gen)
  )`,
  `CREATE TABLE IF NOT EXISTS continuity_settings (key TEXT PRIMARY KEY, metrics_enabled INTEGER NOT NULL)`,
];

const requiredColumns = {
  session_continuity_state: ['key', 'profile_id', 'identity_scope', 'session_id', 'source_seq', 'revision',
    'boot_id', 'updated_at', 'state'],
  continuity_excluded_event: ['key', 'seq'],
  continuity_redacted_seq: ['key', 'seq', 'kind'],
  continuity_checkpoint_meta: ['key', ...Object.keys(checkpointFields)],
  continuity_forget_state: ['profile_id', 'identity_scope', 'revision'],
  continuity_meta: ['profile_id', 'identity_scope', 'name', 'value'],
  continuity_open_tail: ['key', 'seq'],
  continuity_window: ['key', 'profile_id', 'identity_scope', 'updated_at', 'state'],
  continuity_trigger: ['key', 'pending_gen', 'acknowledged_gen', 'ack_seq', 'replace_seq', 'compaction_id', 'reason', 'updated_at'],
  continuity_audit: ['id', 'key', 'at', 'kind', 'details'],
  continuity_metrics: ['key', 'gen', 'summary_language', 'baseline', 'replies', 'last_reply_seq'],
  continuity_settings: ['key', 'metrics_enabled'],
};

function columns(db, table) {
  return new Map(db.prepare("SELECT lower(name) AS name, pk FROM pragma_table_xinfo(?, 'main')")
    .all(table).map(row => [row.name, row.pk]));
}

function detectLegacy(db) {
  const catalog = db.prepare("SELECT lower(name) AS name FROM main.sqlite_schema WHERE type = 'table'").all();
  for (const { name } of catalog) {
    if (!Object.hasOwn(requiredColumns, name)) continue;
    const signature = name === 'continuity_checkpoint_meta' ? ['key', 'replace_seq', 'forget_epoch'] : requiredColumns[name];
    const found = columns(db, name);
    if (found.get(signature[0]) === 1 && signature.every(column => found.has(column))) return true;
  }
  return false;
}

function convergeV1(db) {
  for (const sql of initStatements) db.exec(sql);
  const found = columns(db, 'continuity_checkpoint_meta');
  for (const [name, type] of Object.entries(checkpointFields)) {
    if (!found.has(name)) db.exec(`ALTER TABLE continuity_checkpoint_meta ADD COLUMN ${name} ${type}`);
  }
  return 1;
}

export function prepareContinuitySchema(db, { readOnly = false } = {}) {
  // A view-only database would otherwise appear fresh to the table catalog probe.
  if (db.prepare(`SELECT 1 FROM main.sqlite_schema WHERE type = 'view'
    AND NOT EXISTS (SELECT 1 FROM main.sqlite_schema WHERE type = 'table')`).get()) {
    throw new SqliteMigrationError('UNKNOWN_LEGACY_DATABASE');
  }
  return prepareSchema(db, {
    applicationId: stores.continuity.applicationId,
    schemaVersion: 1,
    readOnly, dbPath: db.location('main'),
    initStatements, detectLegacy, convergeLegacy: convergeV1,
    migrations: [{ from: 0, to: 1, up: convergeV1 }],
    requiredTables: Object.keys(requiredColumns), requiredColumns,
  });
}
