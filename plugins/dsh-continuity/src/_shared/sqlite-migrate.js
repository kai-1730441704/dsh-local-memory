import { existsSync } from 'node:fs';

/** All callbacks receive a synchronous node:sqlite DatabaseSync. */
export class SqliteMigrationError extends Error {
  constructor(code, detail = '') {
    super(detail ? code + ': ' + detail : code);
    this.name = 'SqliteMigrationError';
    this.code = code;
  }
}

function check(condition, code, detail) {
  if (!condition) throw new SqliteMigrationError(code, detail);
}

function sync(result) {
  check(typeof result?.then !== 'function', 'ASYNC_SQLITE_CALLBACK');
  return result;
}

const depths = new WeakMap();

/**
 * A caller-owned transaction also counts as an outer transaction.
 * @param {import('node:sqlite').DatabaseSync} db
 * @param {Function} fn
 */
export function runTx(db, fn) {
  const previous = depths.get(db);
  const depth = previous ?? (db.isTransaction ? 1 : 0);
  const name = 'dsh_sp_' + depth;
  db.exec(depth ? 'SAVEPOINT ' + name : 'BEGIN IMMEDIATE');
  depths.set(db, depth + 1);
  try {
    const result = sync(fn(db));
    db.exec(depth ? 'RELEASE SAVEPOINT ' + name : 'COMMIT');
    return result;
  } catch (error) {
    // A statement with ON CONFLICT ROLLBACK can already have ended the transaction.
    if (db.isTransaction) {
      if (depth) {
        db.exec('ROLLBACK TO SAVEPOINT ' + name);
        db.exec('RELEASE SAVEPOINT ' + name);
      } else {
        db.exec('ROLLBACK');
      }
    }
    throw error;
  } finally {
    if (previous !== undefined) depths.set(db, previous);
    else depths.delete(db);
  }
}

function isVersion(value) {
  return Number.isInteger(value) && value >= 0 && value <= 0x7fffffff;
}

export function validateMigrationChain(migrations, schemaVersion) {
  check(isVersion(schemaVersion), 'INVALID_SCHEMA_VERSION');
  check(Array.isArray(migrations), 'INVALID_MIGRATION_CHAIN');
  let previous;
  for (const step of migrations) {
    check(isVersion(step?.from) && step.to === step.from + 1 &&
      (previous === undefined || step.from === previous), 'INVALID_MIGRATION_CHAIN');
    previous = step.to;
  }
  check(previous === undefined || previous === schemaVersion, 'INVALID_MIGRATION_CHAIN');
}

const lower = name => name.toLowerCase();
const quote = name => '"' + name.replaceAll('"', '""') + '"';

function tables(db) {
  return new Set(db.prepare("SELECT name FROM main.sqlite_master WHERE type = 'table'")
    .all().map(row => lower(row.name)));
}

function columns(db, table) {
  return new Set(db.prepare("SELECT name FROM pragma_table_xinfo(?, 'main')")
    .all(table).map(row => lower(row.name)));
}

function inspect(db, spec) {
  const app = db.prepare('PRAGMA main.application_id').get().application_id;
  const version = db.prepare('PRAGMA main.user_version').get().user_version;
  const catalog = tables(db);
  check(app === 0 || app === spec.applicationId, 'FOREIGN_APPLICATION_ID');
  check(version <= spec.schemaVersion, 'FUTURE_SCHEMA_VERSION');
  check(isVersion(version), 'INVALID_SCHEMA_VERSION');
  const fresh = app === 0 && version === 0 && catalog.size === 0;
  const legacy = app === 0 && !fresh;
  if (legacy) check(sync(spec.detectLegacy?.(db)) === true, 'UNKNOWN_LEGACY_DATABASE');
  return { app, version, catalog, fresh, legacy };
}

function requireTables(catalog, required = []) {
  for (const table of required) check(catalog.has(lower(table)), 'MISSING_TABLE', table);
}

function checkForeignKeys(db) {
  const violation = db.prepare('PRAGMA main.foreign_key_check').get();
  check(!violation, 'FOREIGN_KEY_VIOLATION', violation?.table);
}

function postCheck(db, spec) {
  const catalog = tables(db);
  requireTables(catalog, spec.requiredTables);
  for (const [table, names] of Object.entries(spec.requiredColumns ?? {})) {
    requireTables(catalog, [table]);
    const found = columns(db, table);
    for (const name of names) check(found.has(lower(name)), 'MISSING_COLUMN', table + '.' + name);
  }
  checkForeignKeys(db);
  check(sync(spec.postCheck?.(db)) !== false, 'POST_CHECK_FAILED');
}

const leadingTrivia = /^(?:[\s;]|--[^\n]*(?:\n|$)|\/\*[\s\S]*?\*\/)*/;
const transactionControl = /^(?:BEGIN|COMMIT|END|ROLLBACK|SAVEPOINT|RELEASE)\b/i;

// SQLite parses trigger bodies and quoted semicolons. Reject uncompiled SQL after
// the first statement instead of silently ignoring a second statement.
function executeOne(db, sql) {
  check(typeof sql === 'string' && !sql.includes('\0'), 'INVALID_STATEMENT');
  check(!transactionControl.test(sql.replace(leadingTrivia, '')), 'TRANSACTION_CONTROL_IN_MIGRATION');
  const statement = db.prepare(sql);
  check(!sql.slice(statement.sourceSQL.length).replace(leadingTrivia, ''), 'MULTIPLE_STATEMENTS');
  statement.run();
}

function executeAll(db, statements) {
  check(Array.isArray(statements), 'INVALID_STATEMENTS');
  for (const sql of statements) executeOne(db, sql);
}

function backup(db, spec, state, fileBacked) {
  if (state.fresh || (!state.legacy && state.version === spec.schemaVersion)) return;
  let path = spec.backupPath;
  if (!path && fileBacked && spec.dbPath) {
    const base = spec.dbPath + '.v' + state.version + '.bak';
    path = base;
    // Keep the snapshot from an earlier failed attempt.
    for (let n = 1; existsSync(path); n++) path = base + '.' + n;
  }
  if (path) db.prepare('VACUUM main INTO ?').run(path);
  return path;
}

function setVersion(db, version) {
  check(isVersion(version), 'INVALID_SCHEMA_VERSION');
  db.exec('PRAGMA main.user_version = ' + version);
}

function migrate(db, spec, state, migrations) {
  let version = state.version;
  const helpers = { runTx, rebuildTableOfficial12Step, schemaVersion: spec.schemaVersion };
  if (state.legacy && spec.convergeLegacy) {
    // A convergence hook may return its physical baseline. By default it
    // converges to the start of the chain, or the target if there is no chain.
    const baseline = sync(spec.convergeLegacy(db, helpers));
    version = baseline ?? Math.max(version, migrations[0]?.from ?? spec.schemaVersion);
    check(isVersion(version) && version >= state.version && version <= spec.schemaVersion,
      'INVALID_LEGACY_VERSION');
    setVersion(db, version);
  }
  for (const step of migrations) {
    if (step.from < version) continue;
    check(step.from === version, 'MISSING_MIGRATION', String(version));
    const apply = step.up ?? step.apply;
    check(step.statements !== undefined || typeof apply === 'function', 'EMPTY_MIGRATION');
    if (step.statements !== undefined) executeAll(db, step.statements);
    if (apply) sync(apply(db, helpers));
    version = step.to;
    setVersion(db, version);
  }
  check(version === spec.schemaVersion, 'MISSING_MIGRATION', String(version));
}

/**
 * spec contains applicationId, schemaVersion, initStatements, migrations
 * ({ from, to, statements?, up? }), requiredTables and requiredColumns
 * ({ tableName: [columnName, ...] }). detectLegacy must be a read-only probe.
 * Supply dbPath for automatic backups or backupPath for a specific destination.
 * Connection ownership and closing remain with the caller.
 */
export function prepareSchema(db, spec) {
  check(isVersion(spec.applicationId) && spec.applicationId !== 0, 'INVALID_APPLICATION_ID');
  check(isVersion(spec.schemaVersion), 'INVALID_SCHEMA_VERSION');
  const before = inspect(db, spec);
  if (spec.readOnly === true) {
    return {
      ok: true, readOnly: true, version: before.version,
      needsMigration: before.version < spec.schemaVersion || before.app === 0,
    };
  }
  check(!db.isTransaction, 'TRANSACTION_ALREADY_OPEN');
  const migrations = spec.migrations ?? [];
  validateMigrationChain(migrations, spec.schemaVersion);
  const fileBacked = Boolean(db.location('main'));
  const backupPath = backup(db, spec, before, fileBacked);
  db.exec('PRAGMA busy_timeout = 5000');
  db.exec('PRAGMA foreign_keys = ON');
  db.exec('PRAGMA synchronous = FULL');
  if (fileBacked && !spec.disableWal) db.exec('PRAGMA main.journal_mode = WAL');

  runTx(db, () => {
    const state = inspect(db, spec);
    if (state.app === spec.applicationId && state.version === spec.schemaVersion) {
      requireTables(state.catalog, spec.requiredTables);
      return;
    }
    if (state.fresh) {
      executeAll(db, spec.initStatements ?? []);
      setVersion(db, spec.schemaVersion);
    } else {
      migrate(db, spec, state, migrations);
    }
    if (state.app === 0) db.exec('PRAGMA main.application_id = ' + spec.applicationId);
    postCheck(db, spec);
  });
  const result = { ok: true, readOnly: false, version: spec.schemaVersion };
  if (backupPath) result.backupPath = backupPath;
  return result;
}

function guardIncomingActions(db, table) {
  // Deferral postpones constraint errors. DROP TABLE can still immediately
  // cascade deletes or write SET NULL / SET DEFAULT into referencing rows.
  const unsafe = db.prepare(
    "SELECT m.name FROM main.sqlite_master AS m, pragma_foreign_key_list(m.name, 'main') AS fk " +
    "WHERE m.type = 'table' AND fk.[table] = ? COLLATE NOCASE " +
    "AND fk.on_delete NOT IN ('NO ACTION', 'RESTRICT') LIMIT 1"
  ).get(table);
  check(!unsafe, 'REBUILD_REQUIRES_OUTER_FK_OFF', unsafe?.name);
}

function verifyCopy(db, spec, targetTable) {
  const source = 'main.' + quote(spec.table);
  const target = 'main.' + quote(targetTable);
  const count = table => db.prepare('SELECT count(*) AS n FROM ' + table).get().n;
  check(count(source) === count(target), 'ROW_COUNT_MISMATCH');
  if (spec.verifyRow) {
    check(spec.keyColumns?.length, 'MISSING_KEY_COLUMNS');
    const rows = db.prepare('SELECT * FROM ' + source);
    const names = new Map(rows.columns().map(({ name }) => [lower(name), name]));
    const keys = spec.keyColumns.map(key => {
      check(Object.hasOwn(spec.columnMap, key), 'UNMAPPED_KEY', key);
      return names.get(lower(spec.columnMap[key]));
    });
    const predicate = spec.keyColumns.map(key => quote(key) + ' IS ?').join(' AND ');
    const lookup = db.prepare('SELECT * FROM ' + target + ' WHERE ' + predicate + ' LIMIT 2');
    for (const row of rows.iterate()) {
      const matches = lookup.all(...keys.map(key => row[key]));
      check(matches.length === 1 && sync(spec.verifyRow(row, matches[0])) !== false,
        'ROW_VERIFICATION_FAILED');
    }
  }
  check(sync(spec.verifyCopy?.(db, { sourceTable: spec.table, targetTable })) !== false,
    'COPY_VERIFICATION_FAILED');
}

function replaceTable(db, spec) {
  const { table, columnMap, allowedSourceColumns } = spec;
  const targetTable = spec.newTable ?? 'new_' + table;
  const catalog = tables(db);
  requireTables(catalog, [table]);
  check(!catalog.has(lower(targetTable)), 'REBUILD_TARGET_EXISTS', targetTable);
  const allowed = new Set(allowedSourceColumns.map(lower));
  const original = columns(db, table);
  for (const name of original) check(allowed.has(name), 'UNKNOWN_SOURCE_COLUMN', name);
  const mapping = Object.entries(columnMap);
  check(mapping.length, 'EMPTY_COLUMN_MAP');
  for (const [, name] of mapping) check(original.has(lower(name)), 'MISSING_COLUMN', name);

  // Views and triggers on other tables can depend on this table indirectly.
  // SQLite reparses the whole schema during RENAME, so restore them afterwards.
  const objects = db.prepare(
    "SELECT type, name, sql FROM main.sqlite_master WHERE sql IS NOT NULL AND " +
    "(type IN ('view', 'trigger') OR (type = 'index' AND tbl_name = ? COLLATE NOCASE)) " +
    "ORDER BY CASE type WHEN 'index' THEN 1 WHEN 'view' THEN 2 ELSE 3 END, rowid"
  ).all(table);
  let oldSequence;
  if (catalog.has('sqlite_sequence')) {
    const select = db.prepare('SELECT seq FROM main.sqlite_sequence WHERE name = ? COLLATE NOCASE');
    select.setReadBigInts(true);
    oldSequence = select.get(table)?.seq;
  }
  const from = quote(table);
  const to = quote(targetTable);
  const create = spec.createTableSql;
  executeOne(db, typeof create === 'function' ? create(to) : create);
  requireTables(tables(db), [targetTable]);
  // Include the new schema itself. A newly added self-reference can cascade
  // into the replacement rows when the original table is dropped.
  if (db.prepare('PRAGMA foreign_keys').get().foreign_keys) guardIncomingActions(db, table);
  const destinations = mapping.map(([name]) => quote(name)).join(', ');
  const sources = mapping.map(([, name]) => 'src.' + quote(name)).join(', ');
  db.exec('INSERT INTO main.' + to + ' (' + destinations + ') SELECT ' +
    sources + ' FROM main.' + from + ' AS src');
  verifyCopy(db, spec, targetTable);

  for (const { type, name } of objects.toReversed()) {
    if (type !== 'index') db.exec('DROP ' + type + ' main.' + quote(name));
  }
  db.exec('DROP TABLE main.' + from);
  db.exec('ALTER TABLE main.' + to + ' RENAME TO ' + from);
  if (oldSequence !== undefined) {
    // The largest allocated AUTOINCREMENT key may have been deleted.
    db.prepare('UPDATE main.sqlite_sequence SET seq = max(seq, ?) WHERE name = ? COLLATE NOCASE')
      .run(oldSequence, table);
  }
  for (const { sql } of objects) executeOne(db, sql);
  executeAll(db, spec.recreateStatements ?? []);
  checkForeignKeys(db);
}

/**
 * Supply table, allowedSourceColumns, columnMap (target name -> source name),
 * and createTableSql (complete CREATE TABLE for newTable, default new_<table>,
 * or a function taking its quoted name). Optional verifyRow(old, next) looks
 * up each row by the target keyColumns. verifyCopy runs before the old DROP.
 * Existing indexes, views and triggers are replayed before recreateStatements.
 *
 * Standalone calls disable enforcement before BEGIN and restore it afterwards.
 * In a transaction, the caller must disable foreign_keys BEFORE opening the
 * outer transaction for cascading or SET actions. Other FKs can be deferred.
 */
export function rebuildTableOfficial12Step(db, spec) {
  const nested = db.isTransaction;
  const enforce = db.prepare('PRAGMA foreign_keys').get().foreign_keys === 1;
  const deferred = db.prepare('PRAGMA defer_foreign_keys').get().defer_foreign_keys === 1;
  if (enforce && nested) {
    checkForeignKeys(db);
    db.exec('PRAGMA defer_foreign_keys = ON');
  } else if (enforce) {
    db.exec('PRAGMA foreign_keys = OFF');
  }
  try {
    runTx(db, () => replaceTable(db, spec));
    // DROP increments SQLite's deferred violation counter even after RENAME
    // restores the parent. Clear it only after the full catalog check passed.
    if (enforce && nested && deferred) db.exec('PRAGMA defer_foreign_keys = OFF');
  } finally {
    if (enforce && nested) db.exec('PRAGMA defer_foreign_keys = ' + (deferred ? 'ON' : 'OFF'));
    if (enforce && !nested) db.exec('PRAGMA foreign_keys = ON');
  }
}
