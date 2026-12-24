import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { Store } from '../src/store.js';

const APP_ID = 0x44534300;
const pragma = (db, key) => Object.values(db.prepare('PRAGMA ' + key).get())[0];
const name = 'continuity_state.sqlite';

function fixture(t) {
  const dataDir = mkdtempSync(join(tmpdir(), '.w2-continuity-'));
  const file = join(dataDir, name);
  const config = { dataDir, profileId: 'p', identityScope: 'scope' };
  const handles = [];
  t.after(() => {
    for (const handle of handles) {
      const db = handle.db ?? handle;
      if (db.isOpen) db.close();
    }
    rmSync(dataDir, { recursive: true, force: true, maxRetries: 5 });
  });
  return {
    file, config, files: () => readdirSync(dataDir).sort(),
    open(canWrite, flags) {
      const store = new Store({ ...config, ...flags }, canWrite);
      handles.push(store);
      return store;
    },
    raw(path = file) {
      const db = new DatabaseSync(path, { readOnly: path !== file });
      handles.push(db);
      return db;
    },
  };
}

function seedLegacy(f) {
  const db = f.raw();
  db.exec(`CREATE TABLE Continuity_Checkpoint_Meta (
    key TEXT PRIMARY KEY, replace_seq INTEGER, forget_epoch INTEGER, Worker_Forget_Epoch INTEGER
  )`);
  db.prepare('INSERT INTO continuity_checkpoint_meta VALUES (?, 7, 42, NULL)').run('p\0scope\0one');
  db.close();
}

function noWrites(t) {
  const exec = t.mock.method(DatabaseSync.prototype, 'exec', sql => assert.fail('unexpected exec ' + sql));
  const prepare = DatabaseSync.prototype.prepare;
  const check = t.mock.method(DatabaseSync.prototype, 'prepare', function (sql) {
    assert.match(sql, /^\s*(?:SELECT\b|PRAGMA\s+(?:main\.)?(?:user_version|application_id|data_version)\s*$)/i);
    return prepare.call(this, sql);
  });
  return () => { check.mock.restore(); exec.mock.restore(); };
}

test('fresh v1 persists state, enforces durability and reopens without schema changes', t => {
  const f = fixture(t);
  const first = f.open();
  const { db } = first;
  assert.equal(pragma(db, 'application_id'), APP_ID);
  assert.equal(pragma(db, 'user_version'), 1);
  assert.equal(pragma(db, 'journal_mode'), 'wal');
  assert.equal(pragma(db, 'synchronous'), 2);
  assert.equal(pragma(db, 'busy_timeout'), 5000);
  assert.equal(pragma(db, 'foreign_keys'), 1);
  first.write('one', { source_seq: 3, revision: 1, boot_id: 'first', updated_at: 100, state: { focus: 'saved' } });
  const schema = pragma(db, 'schema_version');
  first.close();
  const again = f.open();
  assert.equal(pragma(again.db, 'schema_version'), schema);
  assert.equal(again.read('one').state.focus, 'saved');
  assert.deepEqual(again.db.prepare('PRAGMA foreign_key_check').all(), []);
  assert.equal(pragma(again.db, 'integrity_check'), 'ok');
  again.close();
  assert.deepEqual(f.files(), [name]);
});

test('a private legacy reader makes zero writes, then promotes and backs up the original mixed-case catalog', t => {
  const f = fixture(t);
  seedLegacy(f);
  const observer = f.raw();
  const version = pragma(observer, 'data_version');
  const before = readFileSync(f.file);
  let allowed = false;
  const restore = noWrites(t);
  const store = f.open(() => allowed);
  const reader = store.db;
  assert.equal(store.checkpointMeta('one').forget_epoch, 42);
  assert.equal(store.localForgetRevision(), 0);
  assert.equal(store.meta('pendingForgets'), undefined);
  assert.throws(() => store.audit('one', 'blocked', 1), /private continuity store/);
  assert.equal(reader.prepare('SELECT total_changes() AS n').get().n, 0);
  assert.equal(pragma(observer, 'data_version') - version, 0);
  assert.deepEqual(readFileSync(f.file), before);
  assert.deepEqual(f.files(), [name]);
  restore();

  allowed = true;
  store.admit('one', 8);
  assert.equal(reader.isOpen, false);
  assert.equal(pragma(store.db, 'application_id'), APP_ID);
  assert.equal(pragma(store.db, 'user_version'), 1);
  assert.equal(pragma(store.db, 'journal_mode'), 'wal');
  assert.deepEqual(store.admitted('one'), new Set([8]));
  const row = store.checkpointMeta('one');
  assert.equal(row.forget_epoch, 42);
  assert.equal(row.worker_forget_epoch, null);
  assert.equal(row.local_forget_revision, null);
  assert.equal(row.evidence_meta_json, null);
  assert.equal(row.source_scope, null);
  store.commitCheckpoint('one', 9, 90, { workerForgetEpoch: 4, localForgetRevision: 3, mode: 'clean' });
  assert.equal(store.checkpointMeta('one').worker_forget_epoch, 4);
  assert.equal(pragma(store.db, 'integrity_check'), 'ok');
  const snapshot = f.raw(f.file + '.v0.bak');
  assert.equal(pragma(snapshot, 'application_id'), 0);
  assert.equal(pragma(snapshot, 'user_version'), 0);
  assert.equal(snapshot.prepare('SELECT forget_epoch FROM continuity_checkpoint_meta').get().forget_epoch, 42);
  assert.equal(snapshot.prepare('SELECT * FROM continuity_checkpoint_meta').columns().length, 4);
});

test('owned v0 runs the linear upgrade and preserves checkpoint data', t => {
  const f = fixture(t);
  seedLegacy(f);
  const db = f.raw();
  db.exec(`PRAGMA application_id = ${APP_ID}`);
  db.close();
  const store = f.open();
  assert.equal(pragma(store.db, 'user_version'), 1);
  assert.equal(store.checkpointMeta('one').replace_seq, 7);
  assert.equal(store.checkpointMeta('one').source_scope, null);
  assert.equal(pragma(f.raw(f.file + '.v0.bak'), 'user_version'), 0);
});

test('private boot on a checkpointed WAL file creates no sidecars in any privacy mode', t => {
  const f = fixture(t);
  const writer = f.open();
  writer.forgetMaterial([], 3);
  writer.close();
  const bytes = readFileSync(f.file);
  assert.deepEqual(f.files(), [name]);
  noWrites(t);
  for (const flags of [{ privateMode: true }, { noTrace: true }, { noTraceMode: true }, { readOnly: true }]) {
    const store = f.open(undefined, flags);
    assert.equal(store.localForgetRevision(), 3);
    assert.throws(() => store.enableWrites(), /private continuity store/);
    assert.deepEqual(f.files(), [name]);
    store.close();
    assert.deepEqual(readFileSync(f.file), bytes);
    assert.deepEqual(f.files(), [name]);
  }
});

test('a live WAL reader sees committed intent without changing data_version or WAL content', t => {
  const f = fixture(t);
  const writer = f.open();
  writer.stageForgets(4, new Map([['one', {}]]), new Map(), 9);
  const before = [f.file, f.file + '-wal'].map(path => readFileSync(path));
  const version = pragma(writer.db, 'data_version');
  noWrites(t);
  const reader = f.open(() => false);
  assert.equal(reader.meta('pendingForgets').revision, 4);
  reader.close();
  assert.equal(pragma(writer.db, 'data_version') - version, 0);
  assert.deepEqual([f.file, f.file + '-wal'].map(path => readFileSync(path)), before);
});

test('private boot with no directory creates nothing until the first authorized write', t => {
  const f = fixture(t);
  const dataDir = join(f.config.dataDir, 'absent');
  let allowed = false;
  const restore = noWrites(t);
  const store = f.open(() => allowed, { dataDir });
  assert.equal(store.read('one'), undefined);
  assert.throws(() => store.exclude('one', 4), /private continuity store/);
  assert.equal(existsSync(dataDir), false);
  restore();
  allowed = true;
  store.exclude('one', 4);
  assert.deepEqual(store.excluded('one'), new Set([4]));
  assert.equal(pragma(store.db, 'application_id'), APP_ID);
});

for (const [description, code, sql] of [
  ['foreign', 'FOREIGN_APPLICATION_ID', 'PRAGMA journal_mode = WAL; PRAGMA application_id = 42'],
  ['unknown', 'UNKNOWN_LEGACY_DATABASE', 'CREATE TABLE other (x)'],
  ['lookalike', 'UNKNOWN_LEGACY_DATABASE', 'CREATE TABLE continuity_checkpoint_meta (key TEXT, replace_seq, forget_epoch)'],
  ['view only', 'UNKNOWN_LEGACY_DATABASE', 'CREATE VIEW other AS SELECT 1'],
  ['future', 'FUTURE_SCHEMA_VERSION', `PRAGMA application_id = ${APP_ID}; PRAGMA user_version = 2`],
]) {
  test('both Continuity open modes refuse ' + description + ' files without altering them', t => {
    const f = fixture(t);
    const db = f.raw();
    db.exec(sql);
    db.close();
    const bytes = readFileSync(f.file);
    const close = DatabaseSync.prototype.close;
    const atClose = [];
    t.mock.method(DatabaseSync.prototype, 'close', function () {
      atClose.push(f.files());
      return close.call(this);
    });
    for (const writable of [false, true]) {
      assert.throws(() => f.open(() => writable), { code });
      assert.deepEqual(atClose.splice(0), [[name]]);
      assert.deepEqual(readFileSync(f.file), bytes);
      assert.deepEqual(f.files(), [name]);
    }
  });
}

test('interrupted promotion rolls back all DDL, keeps the reader usable and retries from v0', t => {
  const f = fixture(t);
  seedLegacy(f);
  let allowed = false;
  const store = f.open(() => allowed);
  const reader = store.db;
  const catalog = db => db.prepare('SELECT * FROM sqlite_schema ORDER BY name').all();
  const before = catalog(reader);
  assert.equal(store.checkpointMeta('one').replace_seq, 7);
  const exec = DatabaseSync.prototype.exec;
  const fault = t.mock.method(DatabaseSync.prototype, 'exec', function (sql) {
    exec.call(this, sql);
    if (sql.includes('ADD COLUMN local_forget_revision')) {
      assert.equal(this.isTransaction, true);
      throw new Error('interrupted upgrade');
    }
  });
  allowed = true;
  assert.throws(() => store.enableWrites(), /interrupted upgrade/);
  fault.mock.restore();
  assert.equal(store.db, reader);
  assert.equal(store.checkpointMeta('one').replace_seq, 7);
  const check = f.raw();
  assert.deepEqual(catalog(check), before);
  assert.equal(pragma(check, 'user_version'), 0);
  assert.equal(pragma(check, 'application_id'), 0);
  check.close();
  store.enableWrites();
  assert.equal(store.checkpointMeta('one').local_forget_revision, null);
  assert.equal(pragma(store.db, 'user_version'), 1);
  assert.ok(existsSync(f.file + '.v0.bak.1'));
});

test('snapshot invalidation and audit pruning roll back independently under an outer transaction', t => {
  const store = fixture(t).open();
  const snap = { source_seq: 7, revision: 1, boot_id: 'b', updated_at: 1, state: { focus: 'saved' } };
  store.write('one', snap, { updatedAt: 1, summary: 'saved' });
  const statement = store.statement.bind(store);
  const fault = t.mock.method(store, 'statement', sql => {
    if (sql.startsWith('DELETE FROM continuity_window') || sql.startsWith('DELETE FROM continuity_audit')) {
      throw new Error('injected write failure');
    }
    return statement(sql);
  });
  store.transaction(() => {
    store.admit('one', 8);
    assert.throws(() => store.invalidateSnapshot('one', 7), /injected write failure/);
    assert.throws(() => store.audit('one', 'new', 2), /injected write failure/);
  });
  fault.mock.restore();
  assert.deepEqual(store.admitted('one'), new Set([8]));
  assert.equal(store.read('one').state.focus, 'saved');
  assert.equal(store.window('one').summary, 'saved');
  assert.deepEqual(store.audits('one'), []);
  assert.equal(store.db.isTransaction, false);
});
