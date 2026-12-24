import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate as tick } from 'node:timers/promises';
import { WorkerClient } from '../src/worker_client.js';
import { fixture, message } from './fixtures.mjs';

test('worker sync coalesces revisions and never sends an older snapshot after a newer one', async () => {
  const received = [];
  const first = Promise.withResolvers();
  const abort = new AbortController();
  const worker = new WorkerClient(() => (method, params) => {
    assert.equal(method, 'continuity.sync_snapshot');
    received.push([params.source_seq, params.revision]);
    return received.length === 1 ? first.promise : undefined;
  }, abort.signal);
  const sync = (source_seq, revision) => worker.sync({ session_id: 'fixture', source_seq, revision });
  const syncing = sync(10, 1);
  await tick();
  await sync(10, 0);
  await sync(11, 0);
  await sync(11, 1);
  await sync(10, 9);
  first.resolve();
  await syncing;
  await sync(9, 12);
  await sync(11, 1);
  assert.deepEqual(received, [[10, 1], [11, 1]]);
  abort.abort();
});

test('optional worker discovery follows the auto-recall getter and resumes when the service changes', async (t) => {
  const calls = [];
  const { api, ctx, makeSession } = await fixture(t);
  const wrapped = { call() { assert.fail('RPC should use the unwrapped worker'); },
    [Symbol.for('cordis.original')]: { call(method, _params, timeout) {
      calls.push([method, timeout]);
      return { error: { code: -32601 } };
    } } };
  ctx.provide('dshAutoRecall', { getWorker: () => wrapped });
  const main = makeSession();
  await main.created();
  assert.deepEqual(calls, [['continuity.fetch_enrichment', 150]]);
  assert.equal(api.getDiagnostics(main.session.id).worker.fetch_enrichment.status, 'unsupported');
  const available = { async call(method, params) {
    calls.push([method, params.source_seq]);
    if (method.endsWith('fetch_enrichment')) return { summaries: [{ zone: 'normal', at: Date.now(), text: 'Recent worker summary' }] };
  } };
  ctx.provide('dshAutoRecall', { getWorker: () => available });
  const next = makeSession('next');
  await next.created();
  next.append('user/message', message('user', 'Continue inspecting the route'));
  next.append('turn/end', {});
  await tick();
  assert.equal(calls.filter(([method]) => method.endsWith('sync_snapshot')).length, 1);
  assert.equal(api.getDiagnostics(next.session.id).worker.fetch_enrichment.status, 'ready');
  assert.equal(api.getDiagnostics(next.session.id).worker.sync_snapshot.status, 'ready');
});

test('overflow waits for the hard worker and both hard barriers fail open on host abort', async (t) => {
  const calls = [];
  const { api, makeSession, setTokens, waterfall } = await fixture(t, {}, { worker: (method, params, timeout) => {
    if (!method.endsWith('pre_compact_flush')) return;
    const worker = Promise.withResolvers();
    calls.push({ worker, level: params.level, timeout });
    return worker.promise;
  } });
  for (const [id, hook, abort] of [
    ['overflow-success', 'agent/request-error', false],
    ['overflow-abort', 'agent/request-error', true],
    ['pressure-abort', 'agent/pre-step', true],
  ]) {
    const { agent, created } = makeSession(id);
    await created();
    setTokens(799_999);
    const ctrl = new AbortController();
    const before = calls.length;
    let entered = false;
    const pending = waterfall(hook, { agent, signal: ctrl.signal, failure: { code: 'CONTEXT_WINDOW_EXCEEDED' } }, () => {
      entered = true;
      return 'next';
    });
    await tick();
    assert.equal(entered, false);
    assert.equal(calls.length, before + 1);
    const { worker, level, timeout } = calls.at(-1);
    assert.equal(level, 'hard');
    assert.equal(timeout, 2000);
    assert.equal(api.getDiagnostics(id).checkpoint.reason, hook === 'agent/pre-step' ? 'hard_pressure' : 'context_overflow');
    const start = performance.now();
    if (abort) ctrl.abort();
    else worker.resolve();
    assert.equal(await pending, 'next');
    assert.ok(performance.now() - start < 500);
    worker.resolve();
  }
});
