import assert from 'node:assert/strict';
import test from 'node:test';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { apply } from '../src/index.js';
import { COMPACTION_INSTRUCTION } from '../src/continuity/journal.js';
import { publicSlice } from '../src/continuity/privacy.js';
import { fixture, message, mockHost, temporaryDirectory } from './fixtures.mjs';

const changes = store => store.db.prepare('SELECT total_changes() AS n').get().n;
const human = (id, text = id) => ({ ...message('user', text), id });
const recallContext = text => message('user', text, { kind: 'auto-recall' });

test('a private cold boot creates no database and nested no-trace events do not open a write boundary', async t => {
  const policy = { noTrace: true }, h = mockHost();
  const dataDir = temporaryDirectory(t, () => plugin.close());
  const plugin = apply(h.ctx, { mode: 'enabled', dataDir }, {
    exposureProvider: () => policy,
    defineTool: x => x, createUserMessage: x => x, isAgentLoopRequest: o => o.loop,
  });
  await plugin.ready;
  const s = h.makeSession();
  await s.created();
  s.append('user/message', human('private'));
  s.append('turn/end', {});
  plugin.forgetMaterial(['one']);
  delete policy.noTrace;
  s.append('user/message', { message: { role: 'user', content: [{ type: 'text', text: 'secret', meta: { noTrace: true } }] } });
  s.append('turn/end', {}, { source: { noTrace: true } });
  assert.equal(changes(plugin.store), 0);
  assert.equal(existsSync(join(dataDir, 'continuity_state.sqlite')), false);
  s.append('user/message', human('open'));
  s.append('turn/end', {});
  assert.equal(plugin.store.localForgetRevision(), 1);
  assert.equal(plugin.store.read('one').state.lastUser, 'open');
  s.session.surface.nodes = [0, 2, 4];
  const region = [s.session.events[0].data, s.session.events[2].data.message, s.session.events[4].data];
  assert.deepEqual(publicSlice(plugin, s.session, region, null, false, plugin.exposure('one')).kept, [region[2]]);
});

test('a failed purge survives a private restart and forgetFloors remain scoped after a public restart', async t => {
  const plugins = [], policy = { binding_epoch: 'owner' }, warnings = [];
  const dir = temporaryDirectory(t, () => Promise.all(plugins.map(p => p.close())));
  async function boot(profileId = 'p') {
    const h = mockHost();
    h.ctx.logger = { warn: code => warnings.push(code) };
    const plugin = apply(h.ctx, { mode: 'enabled', dataDir: dir, profileId }, {
      exposureProvider: () => policy,
      defineTool: x => x, createUserMessage: x => x, isAgentLoopRequest: o => o.loop,
    });
    await plugin.ready;
    plugins.push(plugin);
    return { ...h, plugin, store: plugin.store, api: h.ctx.get('dshContinuity') };
  }
  const first = await boot(), s = first.makeSession();
  await s.created();
  s.append('user/message', human('old'));
  s.append('turn/end', {});
  first.store.db.exec("CREATE TEMP TRIGGER stop BEFORE DELETE ON session_continuity_state BEGIN SELECT RAISE(ABORT, 'busy'); END");
  first.api.forgetMaterial(['one']);
  assert.ok(first.store.meta('pendingForgets'));
  assert.equal(first.store.localForgetRevision(), 0);
  assert.equal(first.api.getState('one'), null);
  await first.plugin.close();
  assert.ok(warnings.some(x => x.includes('pending_forgets_unsealed')));

  policy.noTrace = true;
  const second = await boot(), resumed = second.makeSession('one', {}, s.session.events);
  await resumed.created('resume');
  assert.equal(changes(second.store), 0);
  assert.equal(second.api.getState('one'), null);
  delete policy.noTrace;
  resumed.append('user/message', human('fresh'));
  assert.equal(second.store.meta('pendingForgets'), undefined);
  assert.equal(second.store.localForgetRevision(), 1);
  assert.equal(second.store.read('one'), undefined);
  await second.plugin.close();
  const third = await boot(), restored = third.makeSession('one', {}, resumed.session.events);
  restored.session.surface.nodes = [0, 2];
  const region = [restored.session.events[0].data, restored.session.events[2].data];
  assert.deepEqual(publicSlice(third.plugin, restored.session, region, null, false, third.plugin.exposure('one')).kept, [region[1]]);
  assert.equal((await boot('other')).plugin.forgetFloors.size, 0);
});

test('reconciliation finds stale sessions without IDs and defers all writes under no-trace', async t => {
  const policy = { forgetEpoch: 1 };
  const { api, plugin, makeSession } = await fixture(t, {}, { exposureProvider: () => policy });
  const old = makeSession('old');
  await old.created();
  policy.forgetEpoch = 2;
  const fresh = makeSession('fresh');
  await fresh.created();
  const before = changes(plugin.store);
  policy.noTrace = true;
  api.forgetMaterial([], { reconciled: true, forgetEpoch: 2 });
  assert.equal(changes(plugin.store), before);
  assert.equal(api.getState('old'), null);
  delete policy.noTrace;
  fresh.append('step/start', {});
  assert.equal(plugin.store.read('old'), undefined);
  assert.ok(plugin.store.read('fresh'));
});

test('a failed dual-write rolls back both tables and retries the turn start with its original kind', async t => {
  const policy = {};
  const { plugin, makeSession, api } = await fixture(t, {}, { exposureProvider: () => policy });
  const s = makeSession(), { store } = plugin;
  await s.created();
  s.append('turn/start', { turn: 4 });
  store.db.exec("CREATE TEMP TRIGGER fail BEFORE INSERT ON continuity_excluded_event BEGIN SELECT RAISE(ABORT, 'busy'); END");
  s.append('user/message', human('secret'), { meta: { restricted: true } });
  assert.equal(store.redacted('one').size, 0);
  assert.equal(store.excluded('one').size, 0);
  assert.ok(api.isProtectedEvent('one', 0) && api.isProtectedEvent('one', 1));
  store.db.exec('DROP TRIGGER fail');
  policy.noTrace = true;
  const before = changes(store);
  s.append('assistant/message', message('assistant', 'private'));
  assert.equal(changes(store), before);
  delete policy.noTrace;
  s.append('turn/end', { turn: 4 });
  s.append('step/start', {});
  assert.deepEqual([...store.redacted('one').values()], ['restricted', 'restricted', 'private', 'restricted']);
  assert.deepEqual(store.excluded('one'), new Set([0, 1, 2, 3]));
  assert.equal(plugin.pendingPrivacy.size, 0);
});

test('replay refuses policy, metadata and text restrictions before folding any content', async t => {
  const { plugin, makeSession } = await fixture(t);
  const record = plugin.record(makeSession().session);
  for (const [policy, meta, text] of [[{ restricted: true }], [{ bystanderFrozen: true }],
    [{}, { privacy: 'restricted' }], [{}, {}, '别记这段']]) {
    plugin.foldEvent(record, { type: 'user/message', seq: 0, data: human('hidden', text), meta }, Date.now(), policy);
    assert.equal(record.state.lastUser, '');
  }
});

test('queued restrictions promote by identity, preserve the group key and close only on the matching end', async t => {
  const { api, plugin, makeSession } = await fixture(t);
  const s = makeSession();
  await s.created();
  s.append('user/message', human('human'), { restricted: true });
  const start = s.append('turn/start', { turn: 2, humanMessageId: 'human' });
  assert.ok(api.isGroupRestrictedTurn('one', { startSeq: start.seq, humanMessageId: 'human' }));
  const key = { sessionId: 'one', turn: 2, startSeq: start.seq, generation: 0, humanMessageId: 'human', rpcId: 'rpc' };
  assert.ok(api.restrictGroupTurn(key));
  const record = plugin.live.get('one'), marker = record.restrictedTurn;
  assert.ok(record.window.scope);
  plugin.onEvent(s.session, start);
  s.append('turn/end', { turn: 1 });
  assert.equal(record.restrictedTurn, marker);
  assert.equal(plugin.forceCheckpoint(s.session), false);
  s.append('assistant/message', message('assistant', 'hidden'));
  s.append('turn/end', { turn: 2 });
  assert.equal(api.isGroupRestrictedTurn('one'), false);
  assert.equal(api.isProtectedEvent('one', 4), true);
  s.append('turn/start', { turn: 3 });
  s.append('user/message', human('public'));
  s.append('turn/end', { turn: 3 });
  assert.equal(api.getState('one').lastUser, 'public');
});

test('off-surface queued events protect only their own reply in compaction', async t => {
  const { makeSession, plugin } = await fixture(t, {}, {
    exposureProvider: () => ({ binding_epoch: 'owner' }),
  });
  const s = makeSession(), { session } = s;
  await s.created();
  const queued = s.append('user/message', human('q'));
  s.append('turn/start', { turn: 1, humanMessageId: 'q' });
  s.append('assistant/message', message('assistant', 'hidden'));
  s.append('turn/end', { turn: 1 });
  s.append('user/message', human('other'), { restricted: true });
  s.append('turn/start', { turn: 2, humanMessageId: 'public' });
  const visible = message('assistant', 'public reply');
  s.append('assistant/message', visible);
  s.append('turn/end', { turn: 2 });
  // Simulate metadata discovered after ingestion, without any persisted position for the first turn.
  queued.meta = { bystanderFrozen: true };
  session.surface.nodes = [2, 6];
  const region = session.surface.nodes.map(seq => session.events[seq].data);
  assert.deepEqual(publicSlice(plugin, session, region, null, false, plugin.exposure('one')).kept, [visible]);
});

test('late group admission removes a checkpoint that already included the queued human', async t => {
  const { plugin, api, makeSession } = await fixture(t);
  const s = makeSession();
  await s.created();
  s.append('user/message', human('late-private'));
  s.append('turn/start', { turn: 1 });
  assert.ok(plugin.forceCheckpoint(s.session));
  assert.equal(api.getState('one').lastUser, 'late-private');
  assert.ok(api.restrictGroupTurn({ sessionId: 'one', startSeq: 1, turn: 1, humanMessageId: 'late-private' }));
  s.append('turn/end', { turn: 1 });
  assert.equal(plugin.store.window('one'), undefined);
  assert.doesNotMatch(JSON.stringify(api.getState('one')), /late-private/);
  s.append('turn/start', { turn: 2, restricted: true });
  s.append('turn/start', { turn: 3 });
  assert.equal(api.isGroupRestrictedTurn('one'), false);
});

test('compaction filters event metadata and checks admission and completion on both native paths and the journal', async t => {
  const policy = {}, calls = [];
  const { ctx, makeSession, plugin } = await fixture(t, {}, { exposureProvider: () => policy });
  const s = makeSession(), { session } = s;
  await s.created();
  const visible = human('public', 'public '.repeat(200)), instruction = message('user', COMPACTION_INSTRUCTION);
  s.append('user/message', visible);
  s.append('turn/end', {});
  let hidden;
  let flip;
  ctx.on('llm/stream', function* (options) {
    calls.push(options.messages);
    yield { type: 'text-delta', text: 'provider-private' };
    if (typeof flip === 'function') flip();
    else if (flip) policy[flip] = true;
    yield { type: 'finish', reason: { kind: 'stop' } };
  });
  const run = async (items, change) => {
    flip = change;
    const options = s.options([...items, instruction], { purpose: 'compaction' });
    const chunks = await Array.fromAsync(ctx.get('llm').stream(options));
    if (typeof change === 'string') delete policy[change];
    return JSON.stringify(chunks);
  };
  for (const meta of [{ restricted: true }, { bystanderFrozen: true }, { privacy: 'restricted' }]) {
    hidden = s.append('user/message', human('hidden'));
    s.append('turn/end', {});
    session.surface.nodes = [0, hidden.seq];
    hidden.meta = meta;
    await run([visible, hidden.data]);
    assert.doesNotMatch(JSON.stringify(calls.at(-1)), /hidden/);
  }
  for (const admission of [{ restricted: true }, { allowPrivateRecall: false }]) {
    Object.assign(policy, admission);
    await run([visible]);
    assert.equal(calls.at(-1).at(-1), instruction);
    for (const key of Object.keys(admission)) delete policy[key];
  }
  for (const flag of ['restricted', 'bystanderFrozen', 'noTrace', 'excluded']) {
    for (const native of [false, true]) {
      policy.workLocked = native;
      for (const items of [[visible], [visible, hidden.data]]) {
        const before = changes(plugin.store);
        const result = await run(items, flag);
        assert.doesNotMatch(result, /provider-private/);
        assert.match(result, /隐私保护区间/);
        assert.equal(changes(plugin.store), before);
      }
    }
  }
  const start = s.append('turn/start', { turn: 4 });
  const before = calls.length;
  const result = await run([visible], () => assert.ok(plugin.restrictGroupTurn({ sessionId: 'one', startSeq: start.seq, turn: 4 })));
  assert.equal(calls.length, before + 1);
  assert.match(result, /隐私保护区间/);
});

test('clone trust validates replaced user content, text and source kind, allowing only historical cleanup', async t => {
  const roots = new WeakSet();
  const { api, ctx, makeSession } = await fixture(t, {}, { isAgentLoopRequest: o => roots.has(o) });
  const s = makeSession(), user = { ...human('u'), text: 'u' }, oldRecall = recallContext('historical recall');
  await s.created();
  s.append('turn/start', { turn: 1 });
  assert.ok(api.restrictGroupTurn({ sessionId: 'one', startSeq: 0, turn: 1, generation: 0, humanMessageId: 'u' }));
  s.append('user/message', user);
  const stream = ctx.get('llm');
  const seen = [];
  ctx.on('llm/stream', options => { seen.push(options); return []; });
  for (const patch of [{}, { text: 'changed' }, { content: [{ type: 'text', text: 'changed' }] },
    { source: { kind: 'user-question-reply' } }]) {
    const root = s.options([oldRecall, user]);
    roots.add(root);
    stream.stream(root);
    const parent = seen.at(-1);
    const clone = { ...parent, messages: [{ ...structuredClone(user), ...patch }] };
    api.registerTrustedStreamClone(parent, clone);
    assert.equal(api.isTrustedStreamRequest(clone), !Object.keys(patch).length);
  }
  const mutable = structuredClone(user), original = s.options([mutable]);
  roots.add(original);
  stream.stream(original);
  mutable.content[0].text = 'mutated';
  assert.equal(api.isTrustedStreamRequest(original), false);
});

test('visibility precedes the 20-window cap, including tied timestamps and restricted sources', async t => {
  let restrictHigh = false;
  const { plugin, makeSession } = await fixture(t, {}, {
    exposureProvider: id => (!restrictHigh || id === 'one') ? {} : { restricted: Number(id.slice(1)) >= 23 },
  });
  const now = Date.now(), scope = plugin.exposure('one').scope;
  for (let n = 0; n < 60; ++n) {
    const id = 's' + n;
    plugin.store.write(id, { source_seq: 0, revision: 0, updated_at: now, boot_id: 'boot',
      state: { scope, lastUser: 'scene-' + n } }, { updatedAt: now, scope, commitments: [] });
  }
  const windows = plugin.store.windows(0, now, id => Number(id.slice(1)) < 23);
  assert.equal(windows.length, 20);
  assert.equal(windows[0].scene.lastUser, 'scene-22');
  assert.equal(windows.at(-1).session_id, 's3');
  assert.ok(windows.slice(1).every(w => !w.scene));
  restrictHigh = true;
  const s = makeSession();
  await s.created();
  assert.match(plugin.renderCapsule({ session: s.session }), /scene-22/);
});

test('denied recall keeps local checkpoints while suppressing state disclosure and worker traffic', async t => {
  const calls = [];
  const policy = { allowPrivateRecall: false };
  const { api, plugin, makeSession } = await fixture(t, {}, {
    exposureProvider: () => policy,
    worker: async (...args) => calls.push(args),
  });
  const s = makeSession();
  await s.created();
  s.append('user/message', human('local'));
  s.append('turn/end', {});
  await plugin.flush(plugin.live.get('one'), 'hard', 'test');
  assert.equal(plugin.store.read('one').state.lastUser, 'local');
  assert.equal(api.getState('one').lastUser, undefined);
  delete policy.allowPrivateRecall;
  policy.restricted = true;
  assert.equal(api.getState('one').lastUser, undefined);
  assert.deepEqual(calls, []);
});

test('rejected public_slice replacement persists private_short_circuit and stays excluded on cold resume', async t => {
  const policy = {};
  const { ctx, makeSession, plugin } = await fixture(t, {}, { exposureProvider: () => policy });
  const s = makeSession(), { session } = s;
  await s.created();
  const fakeSecret = 'token=' + ['sk', 'live', 'secret', '1234567890'].join('-');
  const visible = human('public', 'public '.repeat(200)), hidden = human('hidden', fakeSecret);
  const pubEv = s.append('user/message', visible);
  const secEv = s.append('user/message', hidden);
  s.append('turn/end', {});
  session.surface.nodes = [pubEv.seq, secEv.seq];
  ctx.on('llm/stream', function* () {
    yield { type: 'text-delta', text: '【此刻】安全摘要。\n§ops:\nadd u1: public' };
    yield { type: 'finish', reason: { kind: 'stop' } };
  });
  const options = s.options([visible, hidden, message('user', COMPACTION_INSTRUCTION)], { purpose: 'compaction' });
  await Array.fromAsync(ctx.get('llm').stream(options));
  const record = plugin.live.get('one');
  record.scopeChanged = true;
  // Tamper the replacement checkpoint body so summaryTag verification fails.
  const tampered = s.append('user/message', message('user', '<compacted-summary>\n【此刻】篡改内容\n</compacted-summary>', { kind: 'compact-checkpoint' }), { surfaceOp: { op: 'replace' } });
  const meta = plugin.store.checkpointMeta('one');
  assert.equal(meta.replace_seq, tampered.seq);
  assert.equal(meta.mode, 'private_short_circuit');
  assert.equal(meta.evidence_meta_json, null);
  assert.equal(record.scopeChanged, true);
  assert.equal(plugin.attestedReplacement(record, tampered, new Map(), plugin.exposure('one')), false);
});
