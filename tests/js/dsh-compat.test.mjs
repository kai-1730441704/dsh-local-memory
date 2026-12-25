import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createOwnerCheck } from '../../plugins/dsh-memory-panel/lib/_shared/http-transport.js';
import { createAdoption } from '../../plugins/dsh-auto-recall/lib/adoption.js';
import { registerAssistantReplies } from '../../plugins/dsh-auto-recall/lib/assistant-replies.js';
import { fingerprint } from '../../plugins/dsh-auto-recall/lib/message.js';
import { createTrace } from '../../plugins/dsh-auto-recall/lib/trace.js';
import { commitPostAuthAdoption } from '../../plugins/dsh-auto-recall/lib/recall-commit.js';
import { apply as applyAutoRecall } from '../../plugins/dsh-auto-recall/index.js';

test('owner admission supports either authentication key and only releases the current binding', () => {
  const keys = ['connection:authentication', 'connection.authentication'];
  const scope = kind => ({ connection: { admit: () => ({ peer: { principal: { kind } } }) } });
  for (const supported of keys) {
    const check = createOwnerCheck({ inject([, key], bind) {
      if (key !== supported) throw new Error('unknown service');
      bind(scope('owner'));
    } });
    assert.equal(check(), null);
    assert.equal(check(null, null, { principal: { kind: 'guest' } }), 403);
  }
  const bindings = new Map();
  const check = createOwnerCheck({ inject(deps, bind) { bindings.set(deps.join('/'), bind); } });
  const [old, current] = keys.map(key => bindings.get('connection/' + key));
  const releaseOld = old(scope('guest'));
  const releaseCurrent = current(scope('owner'));
  releaseOld();
  assert.equal(check(), null);
  releaseCurrent();
  assert.equal(check(), 503);

  // LIFO release order (0.4.0-alpha.1): releasing the newer binding must keep the older live binding active.
  const lifoBindings = new Map();
  const lifoCheck = createOwnerCheck({ inject(deps, bind) { lifoBindings.set(deps.join('/'), bind); } });
  const [lifoOld, lifoCurrent] = keys.map(key => lifoBindings.get('connection/' + key));
  const releaseLifoOld = lifoOld(scope('owner'));
  const releaseLifoCurrent = lifoCurrent(scope('guest'));
  assert.equal(lifoCheck(), 403);
  releaseLifoCurrent();
  assert.equal(lifoCheck(), null);
  releaseLifoOld();
  assert.equal(lifoCheck(), 503);
});

test('tool-only streams confirm adoption only for successful calls and finish reasons', async () => {
  const hooks = new Map(), confirmations = [];
  const adoption = createAdoption({
    ctx: { on: (name, fn) => hooks.set(name, fn) }, runtimeConfig: { enabled: true }, counters: {},
    resolveMoodExposure: () => ({}), matchesPrivateKeyword: () => false, createUserMessage: m => ({ ...m, role: 'user' }),
  });
  const turn = { role: 'user', source: { kind: 'user' }, content: 'Find the notes' };
  const delta = { type: 'tool-call-delta' }, end = { type: 'block-end', block: { type: 'tool-call' } };
  for (const [part, kind, valid] of [
    [delta, 'tool-calls', true], [end, 'tool-calls', true], [end, 'tool_calls', true],
    [{ ...delta, ok: false }, 'tool-calls', false], [{ ...end, isError: true }, 'stop', false],
    [{ ...end, success: false }, 'stop', false], [delta, 'aborted', false],
    [{ ...end, block: { type: 'reasoning' } }, 'stop', false],
  ]) {
    adoption.stage({ sessionId: 's', fp: fingerprint(turn), exposure: {}, ids: [4], text: 'notes',
      result: { binding: {}, confirmation_id: 'c' }, worker: { call: (_, params) => confirmations.push(params) } });
    const before = confirmations.length;
    const stream = hooks.get('llm/stream')({ sessionId: 's', messages: [turn] }, async function* () {
      yield { chunk: part };
      yield { type: 'finish', reason: { kind } };
    });
    for await (const chunk of stream) void chunk;
    assert.equal(confirmations.length - before, Number(valid));
    if (valid) assert.equal(confirmations.at(-1).delivery_outcome, kind);
  }
});

test('assistant reply event time takes precedence with legacy timestamp fallback', () => {
  const session = { id: 's' }, request = { sessionId: 's', recordable: true };
  const hooks = new Map();
  registerAssistantReplies({ ctx: { on: (name, fn) => hooks.set(name, fn) }, counters: {},
    turnRequests: new Map([[session, request]]), matchesPrivateKeyword: () => false });
  for (const time of [1700000001000, undefined]) {
    hooks.get('session/event')(session, { type: 'assistant/message', time, timestamp: 1700000000000,
      data: { message: { role: 'assistant', content: 'The notes are ready.' } } });
    assert.equal(request.pendingReply.said_at, time ? 1700000001 : 1700000000);
  }
});

test('noTrace keeps only structural values and never queues a disk write', async t => {
  const traceRing = [], runtimeConfig = {};
  const dir = await mkdtemp(join(tmpdir(), 'dsh-private-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const push = createTrace({ traceRing, counters: { traceSeq: 0 }, runtimeConfig, logPath: join(dir, 'trace') });
  const safe = { requestId: 'r', turnId: 't', gate: 'private_keyword', channel: 'web', level: 'L2',
    elapsedMs: 9, fallback: false, fallbackReason: null, embedFallback: 'timeout', rerankFallback: null,
    injected: 0, injectedCount: 0, workerRequestId: 'w', active: true };
  const entry = { ...safe, query: 'leak', items: ['leak'], body: 'leak', metadata: { nested: 'leak' },
    rejectedReasons: { weak: 1, 'password=leak': 2, extra: { body: 'leak' } } };
  await push(entry, { noTrace: true });
  const { id, ts, ...record } = traceRing[0];
  assert.ok(id && ts);
  assert.deepEqual(record, { ...safe, query: '[REDACTED]', items: [], rejectedReasons: { weak: 1, '[REDACTED]': 2 } });
  runtimeConfig.noTraceMode = true;
  await push({ ...entry, channel: { body: 'leak' }, requestId: 'password=leak', rejectedReasons: ['arr'] });
  assert.equal(traceRing[0].query, '[REDACTED_NO_TRACE]');
  assert.equal('rejectedReasons' in traceRing[0], false);
  await push({ ...entry, rejectedReasons: [1, 2] });
  assert.equal('rejectedReasons' in traceRing[0], false);
  assert.doesNotMatch(JSON.stringify(traceRing), /leak/);
  assert.deepEqual(await readdir(dir), []);
});

test('concurrent traces rotate in order, bound backups and scrub nested credentials before writing', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-rotation-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const logPath = join(dir, 'trace');
  const traceRing = [];
  const push = createTrace({ logPath, counters: { traceSeq: 0 }, traceRing, runtimeConfig: {}, maxBytes: 1 });
  const secret = 'Bearer abcdef123456';
  const splitPayload = {
    password: 'my-real-password-xyz',
    api_key: 'my-raw-key-xyz',
    secret: 123456,
    nestedCreds: { api_key: ['raw'], secret: { inner: 'raw-nested' }, password: 654321 },
    tokens: 120,
  };
  await Promise.all(Array.from({ length: 8 }, (_, i) => push({
    turnId: String(i),
    gate: 'recalled',
    level: 'L2',
    elapsedMs: 9,
    injectedCount: 1,
    items: [{ nested: [secret, 'public'], ...splitPayload }],
    rejectedReasons: { [secret]: 1, 'password=hidden': 3, weak: 2 },
  })));
  splitPayload.password = 'mutated-after-push';
  assert.ok(!JSON.stringify(traceRing).includes(secret));
  assert.ok(!JSON.stringify(traceRing).includes('my-real-password-xyz'));
  assert.ok(!JSON.stringify(traceRing).includes('my-raw-key-xyz'));
  assert.ok(!JSON.stringify(traceRing).includes('123456'));
  assert.ok(!JSON.stringify(traceRing).includes('654321'));
  assert.ok(!JSON.stringify(traceRing).includes('"raw"'));
  assert.ok(!JSON.stringify(traceRing).includes('raw-nested'));
  assert.deepEqual(traceRing[0].items, [{
    nested: ['[REDACTED]', 'public'],
    '[REDACTED]': '[REDACTED]',
    api_key: '[REDACTED]',
    secret: '[REDACTED]',
    nestedCreds: { api_key: '[REDACTED]', secret: '[REDACTED]', '[REDACTED]': '[REDACTED]' },
    tokens: 120,
  }]);
  assert.equal(traceRing[0].level, 'L2');
  assert.equal(traceRing[0].elapsedMs, 9);
  assert.equal(traceRing[0].injectedCount, 1);
  assert.deepEqual(traceRing[0].rejectedReasons, { '[REDACTED]': 4, weak: 2 });
  const files = (await readdir(dir)).sort();
  assert.deepEqual(files, ['trace', 'trace.1', 'trace.2', 'trace.3']);
  for (const [i, name] of files.entries()) {
    const file = join(dir, name);
    const line = await readFile(file, 'utf8');
    assert.ok(!line.includes(secret));
    assert.ok(!line.includes('my-real-password-xyz'));
    assert.ok(!line.includes('my-raw-key-xyz'));
    assert.ok(!line.includes('123456'));
    assert.ok(!line.includes('654321'));
    assert.ok(!line.includes('raw-nested'));
    const record = JSON.parse(line);
    assert.equal(record.turnId, String(7 - i));
    assert.equal(record.gate, 'recalled');
    assert.equal(record.level, 'L2');
    assert.equal(record.elapsedMs, 9);
    assert.equal(record.injectedCount, 1);
    assert.deepEqual(record.items, [{
      nested: ['[REDACTED]', 'public'],
      '[REDACTED]': '[REDACTED]',
      api_key: '[REDACTED]',
      secret: '[REDACTED]',
      nestedCreds: { api_key: '[REDACTED]', secret: '[REDACTED]', '[REDACTED]': '[REDACTED]' },
      tokens: 120,
    }]);
    assert.deepEqual(record.rejectedReasons, { '[REDACTED]': 4, weak: 2 });
    if (process.platform !== 'win32') assert.equal((await stat(file)).mode & 0o777, 0o600);
  }
});

test('trace scrub redacts sensitive field variants while preserving safe numeric and structural keys', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-scrub-fields-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const logPath = join(dir, 'trace.jsonl');
  const traceRing = [];
  const push = createTrace({ logPath, counters: { traceSeq: 0 }, traceRing, runtimeConfig: {} });
  const entry = {
    gate: 'recalled',
    level: 'L2',
    elapsedMs: 14,
    injectedCount: 3,
    tokens: 120,
    maxTokens: 2048,
    prompt_tokens: 512,
    target_key: 'memory.slot.1',
    key: 'normal-id',
    auth: 'owner',
    items: [
      { api_key: '12345' },
      { api_key: 12345 },
      { api_key: '""raw-secret' },
      { secret: '\n\nraw-secret' },
      { cookie: '\n\nraw-sid' },
      { bearer: 'abc123456' },
      { bearer: ['raw'] },
      { basic: 'dXNlcjpwYXNz' },
    ],
  };
  await push(entry);
  const record = traceRing[0];
  assert.equal(record.gate, 'recalled');
  assert.equal(record.level, 'L2');
  assert.equal(record.elapsedMs, 14);
  assert.equal(record.injectedCount, 3);
  assert.equal(record.tokens, 120);
  assert.equal(record.maxTokens, 2048);
  assert.equal(record.prompt_tokens, 512);
  assert.equal(record.target_key, 'memory.slot.1');
  assert.equal(record.key, 'normal-id');
  assert.equal(record.auth, 'owner');
  assert.deepEqual(record.items, [
    { api_key: '[REDACTED]' },
    { api_key: '[REDACTED]' },
    { api_key: '[REDACTED]' },
    { secret: '[REDACTED]' },
    { cookie: '[REDACTED]' },
    { bearer: '[REDACTED]' },
    { bearer: '[REDACTED]' },
    { basic: '[REDACTED]' },
  ]);
  const disk = await readFile(logPath, 'utf8');
  for (const leaked of ['12345', 'raw-secret', 'raw-sid', 'abc123456', '"raw"', 'dXNlcjpwYXNz']) {
    assert.ok(!JSON.stringify(record).includes(leaked), `traceRing leaked ${leaked}`);
    assert.ok(!disk.includes(leaked), `disk trace leaked ${leaked}`);
  }
});

test('pre-step private_keyword skip does not attach turnId even when original text was observable', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-prestep-private-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const hooks = new Map();
  const ctx = {
    on: (name, fn) => hooks.set(name, fn),
    dshQqBridge: {
      getTurnProjection: () => ({ directHumanText: '我的密码是 secret123', isolated: false }),
    },
  };
  const api = applyAutoRecall(ctx, { enabled: true, activeRecallEnabled: false, hotDir: dir, logPath: join(dir, 'trace.jsonl') });
  const messages = [{ role: 'user', source: { kind: 'user', rpcId: 'qq:1' }, id: 'private-turn-id', content: 'hello' }];
  const session = { id: 'qq-sess', deriveMessages: () => messages };
  await hooks.get('agent/pre-step')({ messages, session, decision: { messages }, channel: 'qq', rpcId: 'qq:1' });
  await new Promise(setImmediate);
  const latest = api.getRecentTraces()[0];
  assert.equal(latest.gate, 'private_keyword');
  assert.equal(latest.query, '[REDACTED]');
  assert.equal(latest.injected, 0);
  assert.equal(latest.turnId, undefined);
  assert.deepEqual(await readdir(dir), []);
});

test('private_keyword, privateMode and privateQuery enforce zero disk writes and omit private IDs/intent', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dsh-private-nodisk-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const logPath = join(dir, 'trace.jsonl');
  const traceRing = [];
  const runtimeConfig = { privateMode: false, noTraceMode: false };
  const push = createTrace({ logPath, counters: { traceSeq: 0 }, traceRing, runtimeConfig });

  // 1. gate: private_keyword suppresses disk writes even without explicit { noTrace: true } and keeps injected.
  await push({ gate: 'private_keyword', query: 'secret-text', injected: 0, items: ['secret-item'] });
  assert.equal(traceRing[0].gate, 'private_keyword');
  assert.equal(traceRing[0].query, '[REDACTED]');
  assert.equal(traceRing[0].injected, 0);
  assert.deepEqual(traceRing[0].items, []);

  // 2. runtimeConfig.privateMode suppresses disk writes for any trace entry.
  runtimeConfig.privateMode = true;
  await push({ gate: 'recalled', query: 'secret-text', injected: 2, items: ['secret-item'] });
  assert.equal(traceRing[0].injected, 2);
  assert.deepEqual(traceRing[0].items, []);
  runtimeConfig.privateMode = false;

  // 3. recall-commit privateQuery branch omits requestId/turnId/intent and writes zero bytes to disk.
  const decision = { messages: [] };
  const plan = {
    sessionId: 's-priv', decision, turn: null, turnRequest: {}, worker: null, fp: 'fp', anonymous: false,
    exposure: { shielded: false, privateMode: false, noTrace: false },
    params: { requestId: 'priv-req-1', turnId: 'priv-turn-1' },
    queryPlan: { query: 'secret-query', mode: 'single', intentScore: 4, intentSignals: ['explicit'] },
    cleanedQuery: 'secret-query', privateQuery: true, correcting: false, allowPrivate: false,
    isShadow: false, compact: false, compressed: false, canAssociate: false, sharingOnly: false, maxTokens: 500,
  };
  commitPostAuthAdoption(
    plan,
    { res: { request_id: 'worker-priv-req' } },
    { t0: performance.now(), end: performance.now() + 1000, pushTrace: push, channel: 'web', sendTurn: null },
    {
      runtimeConfig,
      authorized: () => true,
      resolveMoodExposure: () => ({ shielded: false, privateMode: false, noTrace: false }),
      v2DetectedWorkers: new Set(),
      matchesPrivateKeyword: () => true,
      traceQueryValue: () => '[REDACTED]',
      adoption: null,
      recallByTurn: new WeakMap(),
    },
  );
  await new Promise(setImmediate);
  const committed = traceRing[0];
  assert.equal(committed.gate, 'private_keyword');
  assert.equal(committed.query, '[REDACTED]');
  assert.equal(committed.injected, 0);
  assert.equal(committed.requestId, undefined);
  assert.equal(committed.turnId, undefined);
  assert.equal(committed.intentScore, undefined);
  assert.equal(committed.intentSignals, undefined);
  assert.doesNotMatch(JSON.stringify(traceRing), /secret-text|secret-item|secret-query|priv-req-1|priv-turn-1/);
  assert.deepEqual(await readdir(dir), []);
});
