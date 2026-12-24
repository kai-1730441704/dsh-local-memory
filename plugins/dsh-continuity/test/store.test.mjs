import assert from 'node:assert/strict';
import { test } from 'node:test';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { apply } from '../src/index.js';
import { Store } from '../src/store.js';
import { staleCheckpoint } from '../src/continuity/privacy.js';
import { fixture, temporaryDirectory } from './fixtures.mjs';

test('the bundled default performs no work and enabled mode requires an explicit absolute dataDir', () => {
  const ctx = new Proxy({}, { get() { assert.fail('disabled continuity accessed its host'); } });
  assert.equal(apply(ctx), undefined);
  assert.equal(apply(ctx, { mode: 'disabled', dataDir: 'ignored' }), undefined);
  assert.throws(() => apply(ctx, { mode: 'conservative' }), /explicit absolute continuity dataDir/);
  assert.throws(() => apply(ctx, { mode: 'enabled', dataDir: './logs' }), /explicit absolute continuity dataDir/);
  assert.match(readFileSync(new URL('../cordis.patch.yml', import.meta.url), 'utf8'), /mode: disabled/);
});

test('legacy checkpoint migration cannot infer a local revision from the old maximum', t => {
  const dataDir = temporaryDirectory(t);
  const config = { dataDir, profileId: 'p', identityScope: 'id' };
  const db = new DatabaseSync(join(dataDir, 'continuity_state.sqlite'));
  try {
    db.exec(`CREATE TABLE continuity_checkpoint_meta (
      key TEXT PRIMARY KEY, replace_seq INTEGER NOT NULL DEFAULT -1, forget_epoch INTEGER NOT NULL DEFAULT 0,
      created_at INTEGER, mode TEXT, max_carry_gen INTEGER, carry_count INTEGER,
      summary_ratio REAL, cache_read_ratio REAL, compaction_count INTEGER NOT NULL DEFAULT 0,
      instruction_mismatch_count INTEGER NOT NULL DEFAULT 0)`);
    db.prepare('INSERT INTO continuity_checkpoint_meta (key,replace_seq,forget_epoch) VALUES (?,1,42)').run('p\0id\0one');
  } finally { db.close(); }
  const store = new Store(config);
  const vector = { workerForgetEpoch: 42, localForgetRevision: 2 };
  try {
    assert.equal(staleCheckpoint({}, vector, store.checkpointMeta('one')), true);
    store.forgetMaterial([], 2);
    store.commitCheckpoint('one', 2, 100, { ...vector, mode: 'clean' });
    store.commitCheckpoint('one', 1, 200, { ...vector, localForgetRevision: 3, mode: 'clean' });
  } finally { store.close(); }
  const reopened = new Store(config);
  try {
    assert.equal(reopened.localForgetRevision(), 2);
    const meta = reopened.checkpointMeta('one');
    assert.equal(staleCheckpoint({}, vector, meta), false);
    assert.equal(staleCheckpoint({}, { ...vector, localForgetRevision: 3 }, meta), true);
    assert.equal(staleCheckpoint({}, { ...vector, workerForgetEpoch: 43 }, meta), true);
  } finally { reopened.close(); }
});

test('reply metrics update only the newest generation and never fall back to a superseded sample', (t) => {
  const dataDir = temporaryDirectory(t);
  const store = new Store({ dataDir, profileId: 'p', identityScope: 'id' });
  const metrics = { summaryLanguage: 'english', baseline: 'chinese' };
  try {
    store.open('one', 'compaction_replace', 10, { replaceSeq: 4, metrics });
    store.replyMetric('one', 5, 'english');
    store.open('one', 'compaction_replace', 12, { replaceSeq: 8, metrics });
    store.replyMetric('one', 7, 'other');
    store.replyMetric('one', 9, 'chinese');
    store.replyMetric('one', 9, 'other');
    store.replyMetric('one', 10, 'chinese');
    store.replyMetric('one', 11, 'english');
    store.replyMetric('one', 12, 'other');
    assert.deepEqual(store.metrics('one').samples.map(({ gen, replyLanguages }) => [gen, replyLanguages]), [
      [2, ['chinese', 'chinese', 'english']], [1, ['english']],
    ]);
  } finally { store.close(); }
});

test('set_metrics uses the continuity guard for persistence failures', async (t) => {
  const { alerts, api, makeSession, plugin, tools } = await fixture(t);
  const { agent, created } = makeSession();
  await created();
  t.mock.method(plugin.store, 'setMetrics', () => { throw Object.assign(new Error('write failed'), { code: 'ERR_SQLITE_ERROR' }); });
  const result = await tools.get('continuity_manage').execute({ action: 'set_metrics', enabled: false }, { agent });
  assert.equal(result.ok, false);
  assert.equal(api.getDiagnostics('one').metricsEnabled, true);
  assert.equal(alerts.length, 1);
});

test('WAL and FULL persist isolated snapshots, replacement generations, and CAS acknowledgements', (t) => {
  const dataDir = temporaryDirectory(t);
  const config = { dataDir, profileId: 'p', identityScope: 'id' };
  const first = new Store(config);
  const second = new Store({ ...config, profileId: 'q' });
  const third = new Store({ ...config, identityScope: 'other' });
  const snap = (source_seq, revision, focus) => ({ source_seq, revision, state: { focus }, boot_id: 'boot', updated_at: 20 });
  try {
    assert.equal(first.db.prepare('PRAGMA journal_mode').get().journal_mode, 'wal');
    assert.equal(first.db.prepare('PRAGMA synchronous').get().synchronous, 2);
    assert.equal(first.db.prepare('PRAGMA busy_timeout').get().timeout, 5000);
    assert.equal(first.db.prepare('PRAGMA foreign_keys').get().foreign_keys, 1);
    assert.equal(first.key('one'), 'p\0id\0one');
    assert.equal(first.write('one', snap(6, 0, 'latest'), { updatedAt: 20, summary: 'latest' }), true);
    assert.equal(first.write('one', snap(5, 9, 'late'), { updatedAt: 21, summary: 'late' }), false);
    assert.equal(first.write('one', snap(6, 0, 'same')), false);
    assert.equal(first.write('one', snap(6, 1, 'revision')), true);
    assert.equal(second.write('one', snap(1, 0, 'second')), true);
    assert.equal(third.write('one', snap(1, 0, 'third')), true);
    assert.equal(first.windows(0, 21)[0].summary, 'latest');
    assert.deepEqual(second.windows(0, 21), []);
    assert.ok(existsSync(join(dataDir, 'continuity_state.sqlite-wal')));
    const gen = first.open('one', 'new_session', 20);
    assert.equal(gen, 1);
    assert.equal(first.open('one', 'compaction_replace', 22, { replaceSeq: 7 }), 2);
    assert.equal(first.open('one', 'compaction_replace', 23, { replaceSeq: 7 }), undefined);
    assert.equal(first.acknowledge('one', gen, 8, 23), false);
    assert.equal(first.acknowledge('one', 2, 8, 23), true);
    assert.equal(first.acknowledge('one', 2, 9, 23), false);
    assert.equal(second.trigger('one'), undefined);
  } finally {
    third.close();
    second.close();
    first.close();
  }
  const reopened = new Store(config);
  try {
    assert.equal(reopened.read('one').state.focus, 'revision');
    assert.equal(reopened.trigger('one').ack_seq, 8);
  } finally { reopened.close(); }
});
