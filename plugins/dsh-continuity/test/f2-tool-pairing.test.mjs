import assert from 'node:assert/strict';
import test from 'node:test';
import { COMPACTION_INSTRUCTION } from '../src/continuity/journal.js';
import { groupTurns, protectedSeqs, publicSlice } from '../src/continuity/privacy.js';
import { fixture, message, mockHost } from './fixtures.mjs';

const text = value => ({ type: 'text', text: value });
const call = id => ({ type: 'tool-call', id, name: 'read', arguments: '{}' });
const assistant = (...content) => ({ role: 'assistant', source: { kind: 'model' }, content });
const result = (toolCallId, value) => ({ role: 'tool', toolCallId, content: [text(value)],
  source: { kind: 'tool-result', callId: toolCallId } });
const projected = e => e.data.message ?? e.data;

// A contiguous run of role=tool messages becomes one wire user turn.
function assertPairs(messages) {
  const pending = new Set();
  for (const m of messages) {
    if (m.role === 'tool') {
      assert.ok(pending.delete(m.toolCallId), 'unmatched result');
      continue;
    }
    assert.equal(pending.size, 0, 'missing immediate results');
    for (const part of m.content) {
      assert.notEqual(part.type, 'tool-result', 'the adapter requires role=tool');
      if (part.type === 'tool-call') {
        assert.equal(m.role, 'assistant');
        assert.ok(typeof part.id === 'string' && part.id.trim() && !pending.has(part.id));
        pending.add(part.id);
      }
    }
  }
  assert.equal(pending.size, 0, 'unresolved calls');
}

function slice(plugin, { session }, events) {
  session.surface.nodes = events.map(e => e.seq);
  const region = events.map(projected);
  const view = publicSlice(plugin, session, region, null, false, plugin.exposure(session.id));
  assert.ok(view.kept, 'public conversation must survive');
  assertPairs(view.kept);
  return view.kept;
}

function history(s, turn, label) {
  const id = `read-${turn}`;
  s.append('turn/start', { turn });
  const request = s.append('user/message', message('user', `request ${turn}`));
  const reply = s.append('assistant/message', { message: assistant(...(label ? [text(label)] : []), call(id)) });
  const original = s.append('tool/result', { message: result(id, 'original') });
  s.append('turn/end', { turn });
  return { request, reply, original };
}

function prune(s, { original }, value = 'shortened') {
  const { seq, data } = original;
  const audit = s.append('compaction/prune', { shadowedRange: { start: seq, end: seq }, shadowedSeqs: [seq] });
  const replacement = s.append('tool/result', { message: result(data.message.toolCallId, value) }, {
    surfaceOp: { op: 'replace', startSeq: seq, endSeq: seq }, sourceEventSeqs: [seq],
  });
  return { audit, replacement };
}

for (const mode of ['restricted', 'late', 'noTrace', 'protectedTurn']) {
  test(`historical pruning during ${mode} stays public while the current turn is hidden`, async t => {
    const policy = {};
    const { plugin, makeSession } = await fixture(t, {}, { exposureProvider: () => policy });
    const s = makeSession(), { session } = s, { id } = session, { store } = plugin;
    await s.created();
    const old = history(s, 1);
    const changes = () => store.db.prepare('SELECT total_changes() AS n').get().n;
    const before = changes();
    policy.restricted = mode === 'restricted';
    policy.noTrace = mode === 'noTrace' || mode === 'protectedTurn';
    const start = s.append('turn/start', { turn: 1001 });
    if (mode === 'protectedTurn') policy.noTrace = false;
    const { audit, replacement } = prune(s, old);
    assert.ok(!protectedSeqs(plugin, session).has(replacement.seq));
    const hidden = s.append('user/message', message('user', 'hidden request'), { restricted: mode === 'late' });
    const reply = s.append('assistant/message', message('assistant', 'hidden reply'));
    s.append('turn/end', { turn: 1001 });
    const pending = plugin.pendingPrivacy.get(id)?.seqs;
    if (mode === 'noTrace') {
      assert.equal(changes(), before);
      assert.ok(pending?.has(hidden.seq));
      assert.equal(store.redacted(id).size + store.excluded(id).size, 0);
    }
    for (const e of [audit, replacement]) assert.ok(!pending?.has(e.seq));
    policy.noTrace = policy.restricted = false;
    s.append('step/start', {});
    const excluded = store.excluded(id), redacted = store.redacted(id);
    for (const e of [audit, replacement, start, hidden, reply]) {
      const privatePosition = [start, hidden, reply].includes(e);
      assert.equal(excluded.has(e.seq), privatePosition, e.type);
      assert.equal(redacted.has(e.seq), privatePosition, e.type);
    }
    const events = [old.request, old.reply, replacement, hidden, reply];
    const rows = events.map(event => ({ seq: event.seq, event, message: projected(event) }));
    groupTurns(plugin, session, rows, excluded);
    assert.equal(rows[2].group, rows[1].group);
    assert.notEqual(rows[2].group, rows[3].group);
    const expected = events.slice(0, 3).map(projected);
    assert.deepEqual(slice(plugin, s, events), expected);
    const restored = makeSession(id, {}, session.events);
    await restored.created('resume');
    assert.deepEqual(slice(plugin, restored, events), expected);
  });
}

test('resume with five legacy redactions strips only orphan calls and leaves the database intact', async t => {
  const { plugin, makeSession } = await fixture(t);
  const log = mockHost().makeSession(), { store } = plugin;
  const past = Array.from({ length: 5 }, (_, i) => history(log, i + 1, i % 2 ? `answer ${i}` : null));
  log.append('turn/start', { turn: 1001 });
  const replacements = past.map(pair => prune(log, pair).replacement);
  const current = log.append('user/message', message('user', 'unrelated public turn'));
  log.append('turn/end', { turn: 1001 });
  const s = makeSession('one', {}, log.session.events);
  const legacy = new Map(replacements.map(e => [e.seq, 'restricted']));
  for (const [seq, kind] of legacy) store.redact(s.session.id, seq, kind);
  await s.created('resume');
  const events = past.flatMap(({ request, reply }, i) => [request, reply, replacements[i]]);
  const expected = past.flatMap(({ request }, i) => i % 2
    ? [request.data, assistant(text(`answer ${i}`))] : [request.data]);
  assert.deepEqual(slice(plugin, s, [...events, current]), [...expected, current.data]);
  assert.deepEqual(store.redacted(s.session.id), legacy);
  assert.equal(store.excluded(s.session.id).size, 0);
});

test('forget floor between a call and its result drops the orphan but keeps the next pair', async t => {
  const { plugin, makeSession } = await fixture(t);
  const s = makeSession();
  await s.created();
  const user = s.append('user/message', message('user', 'old question'));
  const reply = s.append('assistant/message', assistant(call('old')));
  const orphan = s.append('tool/result', result('old', 'discard'));
  const { request, reply: next, original } = history(s, 2);
  plugin.forgetFloors.set(s.session.id, orphan.seq);
  assert.deepEqual(slice(plugin, s, [user, reply, orphan, request, next, original]),
    [request, next, original].map(projected));
});

test('an unavailable origin falls back only to a matching surface call', async t => {
  const { plugin, makeSession } = await fixture(t);
  const s = makeSession();
  await s.created();
  const old = history(s, 1);
  const reply = s.append('assistant/message', assistant(call('read-1')), { restricted: true });
  const { replacement } = prune(s, old);
  const unrelated = s.append('tool/result', result('different', 'orphan'), { surfaceOp: 'replace' });
  const rows = [reply, replacement, unrelated].map(event => ({ seq: event.seq, event, message: projected(event) }));
  groupTurns(plugin, s.session, rows, plugin.store.excluded(s.session.id));
  assert.ok(rows[0].group.blocked);
  assert.equal(rows[1].group, rows[0].group);
  assert.ok(rows[2].group && !rows[2].group.blocked);
});

for (const reason of ['excluded origin', 'credential']) {
  test(`pruned result with ${reason} stays hidden without blocking the pruning turn`, async t => {
    const { plugin, makeSession } = await fixture(t);
    const s = makeSession(), { id } = s.session;
    await s.created();
    const old = history(s, 1);
    if (reason === 'excluded origin') plugin.saveRestricted(plugin.live.get(id), [old.original.seq]);
    const start = s.append('turn/start', { turn: 2 });
    const { replacement } = prune(s, old, reason === 'credential' ? 'password=fake-canary' : 'sensitive');
    const current = s.append('user/message', message('user', 'unrelated question'));
    s.append('turn/end', { turn: 2 });
    for (const positions of [plugin.store.redacted(id), plugin.store.excluded(id)]) {
      assert.ok(positions.has(replacement.seq));
      assert.ok(!positions.has(start.seq) && !positions.has(current.seq));
    }
    assert.deepEqual(slice(plugin, s, [old.reply, replacement, current]), [current.data]);
  });
}

test('multi-call repair sends matching flat and block results with prose and leaves input untouched', async t => {
  const { plugin, makeSession, ctx } = await fixture(t);
  const s = makeSession();
  await s.created();
  const block = toolCallId => ({ type: 'tool-result', toolCallId, result: 'ok' });
  const events = [
    s.append('assistant/message', assistant(text('intro'), call('a'), call('missing'), call('b'), call('b'), call(''))),
    s.append('tool/result', result('b', 'done')),
    s.append('user/message', { role: 'user', content: [block('a'), block('extra'), block(''), text('follow-up')] }),
    s.append('tool/result', result('missing', 'too late')),
    s.append('assistant/message', assistant(text('next reply'))),
    s.append('assistant/message', assistant(call('unresolved'))),
  ];
  const before = structuredClone(events);
  const kept = slice(plugin, s, events);
  assert.deepEqual(kept, [assistant(text('intro'), call('a'), call('b')), result('b', 'done'),
    result('a', 'ok'), { role: 'user', content: [text('follow-up')] }, assistant(text('next reply'))]);
  let sent;
  ctx.on('llm/stream', options => { sent = options.messages; return []; });
  const instruction = message('user', COMPACTION_INSTRUCTION);
  await Array.fromAsync(ctx.get('llm').stream(s.options([...events.map(projected), instruction], { purpose: 'compaction' })));
  assert.deepEqual(sent.slice(0, -1), kept);
  assertPairs(sent);
  assert.deepEqual(events, before);
});

test('repair uses the edited assistant, resolves ID aliases and is idempotent', async t => {
  const { plugin, makeSession } = await fixture(t);
  const { session } = makeSession();
  const policy = plugin.exposure(session.id);
  const region = [
    assistant(text('keep'), { ...call('stale'), name: 'dsh_memory_search' },
      { type: 'tool-call', toolCallId: 'ok' }, { ...call('wire'), toolCallId: 'other' }),
    result('stale', 'revoked'), { type: 'tool-result', tool_call_id: 'ok', result: 'visible' },
    result('other', 'wrong id'), assistant(text('  '), call('missing')),
    assistant(text(''), { ...call('expired'), name: 'dsh_memory_search' }),
  ];
  const view = publicSlice(plugin, session, region, null, true, policy);
  assert.ok(view.changed && view.touched);
  assert.deepEqual(view.kept, [assistant(text('keep'), { type: 'tool-call', toolCallId: 'ok', id: 'ok' }),
    result('ok', 'visible')]);
  assertPairs(view.kept);
  const again = publicSlice(plugin, session, view.kept, null, true, policy);
  assert.deepEqual(again.kept, view.kept);
  assert.ok(!again.changed && !again.touched);
  assert.deepEqual(publicSlice(plugin, session, [assistant(call('alone'))], null, false, policy), { neutral: true });
});
