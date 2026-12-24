import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync, utimesSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { setTimeout as delay, setImmediate as tick } from 'node:timers/promises';
import { apply } from '../src/index.js';
import { buildCapsule, CAPSULE_NAME, estimateTokens, RECENT_MS, requestHasCapsule } from '../src/capsule.js';
import { safeText, workingText } from '../src/sanitizer.js';
import { thresholds } from '../src/thresholds.js';
import { CONTINUITY_POLICY } from '../src/policy-tuning.js';
import { fallbackIsAgentLoopRequest } from '../src/continuity/rules.js';
import { drain, fixture, message, mockHost, response, temporaryDirectory } from './fixtures.mjs';

const RUNTIME = { kind: 'runtime-context' };
const stop = () => response([{ type: 'finish', reason: { kind: 'stop' } }]);
const replace = (s) => s.append('user/message', message('user', 'compressed', { kind: 'compact-checkpoint' }),
  { surfaceOp: 'replace' });

test('Layer 1 folds six steps and turn ends without storing credentials or subagent events', async (t) => {
  const { api, makeSession, plugin, tools, alerts } = await fixture(t);
  const main = makeSession('main', { cwd: 'D:/workspace/project' });
  await main.created();
  const fakeCred = 'API_KEY = ' + ['sk', 'do', 'not', 'persist', 'credential'].join('-');
  main.append('user/message', message('user', '只允许修改当前项目里的代码', { kind: 'user', platform: 'cli' }));
  main.append('user/message', message('user', fakeCred));
  main.append('user/message', message('user', 'RUNTIME_NOISE', RUNTIME));
  main.append('assistant/message', { message: message('assistant', 'private-example', { kind: 'model', privacy: 'private' }) });
  main.append('tool/call', { name: 'read_file', arguments: { file_path: 'src/route.js' } });
  main.append('tool/call', { name: 'read_file', arguments: { file_path: 'src/secret-auth.js', password: 'never-store' } });
  main.append('tool/call', { name: 'todo_write', arguments: JSON.stringify({ todos: [
    { content: 'Check the router', status: 'in_progress' }, { content: 'PRIVATE_DETAILS', privacy: 'private' },
  ] }) });
  for (let i = 0; i < 5; ++i) main.append('step/end', { step: i });
  assert.equal(api.getDiagnostics('main').checkpoint.reason, 'startup');
  main.append('step/end', { step: 5 });
  assert.equal(api.getDiagnostics('main').checkpoint.reason, 'rolling_step');
  assert.equal(api.getState('main').channel, 'cli');
  assert.deepEqual(api.getState('main').paths, ['src/route.js']);
  assert.deepEqual(api.getState('main').todos, [{ text: 'Check the router', status: 'in_progress' }]);
  assert.deepEqual(api.getState('main').constraints, ['只允许修改当前项目里的代码']);
  main.append('turn/end', {});
  assert.equal(api.getDiagnostics('main').checkpoint.reason, 'turn_end');
  const row = JSON.stringify(plugin.store.read('main'));
  assert.doesNotMatch(row, /do-not-persist|never-store|secret-auth|RUNTIME_NOISE|private-example|PRIVATE_DETAILS/);
  const management = tools.get('continuity_manage');
  assert.equal((await management.execute({ action: 'force_checkpoint' }, { agent: main.agent })).ok, true);
  assert.equal(api.getDiagnostics('main').checkpoint.reason, 'manual');
  await management.execute({ action: 'set_metrics', enabled: false }, { agent: main.agent });
  assert.equal(api.getDiagnostics('main').metricsEnabled, false);

  for (const [id, header] of [['child', { origin: 'subagent', parentSession: 'main' }], ['delegated', { delegationDepth: 1 }]]) {
    const child = makeSession(id, header);
    await child.created();
    child.append('turn/end', {});
    child.append('compaction/start', { compactionId: 'ignore-this' });
    assert.equal(plugin.renderCapsule({ scope: child.agent }), '');
    assert.equal(api.getState(id), null);
    assert.equal(plugin.store.trigger(id), undefined);
  }
  assert.deepEqual(alerts, []);
});

test('Layer 1 folds human sources and directory events while ignoring harness notices and unknown sources', async (t) => {
  const { api, makeSession, plugin } = await fixture(t);
  const main = makeSession('one', { cwd: 'D:/initial' });
  await main.created();
  main.append('user/message', message('user', '继续检查项目', { kind: 'user' }));
  main.append('user/message', { content: [{ type: 'text', text: '务必保留旧目录里的会话日志' }], source: null });
  const human = '只允许修改新的工作目录里的代码';
  main.append('user/message', { message: message('user', human, { kind: 'user-question-reply' }) });
  for (const kind of ['model-selection', 'working-directory', 'agent-instructions', 'plan-mode', 'ptc-mode',
    'subagent-settled', 'tool-jobs', 'goal', 'schedule', 'user-approval', 'compact-checkpoint', 'unknown-source']) {
    main.append('user/message', message('user', `Must switch to the newly configured ${kind} setting.`, { kind }));
  }
  main.append('user/message', { message: { content: 'Never fold a harness notice.' }, source: { kind: 'plan-mode' } });
  main.append('user/message', { message: message('user', 'Never fold conflicting event metadata.'), source: { kind: 'plan-mode' } });
  main.append('user/message', { content: 'Never fold an empty source object.', source: {} });
  main.append('working-directory/change', { cwd: 'D:/new-project/ui/theme.css' });
  main.append('turn/end', {});
  const state = api.getState('one');
  assert.equal(state.cwd, 'D:/new-project/ui/theme.css');
  assert.equal(state.focus, human);
  assert.equal(state.lastUser, human);
  assert.deepEqual(state.constraints, ['务必保留旧目录里的会话日志', human]);
  assert.equal(plugin.store.read('one').state.baseline, 'chinese');
  assert.equal(plugin.store.window('one').summary.text, human);
  assert.equal(state.pending_gen, 1);
});

test('authoritative todos keep the first five open tasks and can clear the list', async (t) => {
  const { api, makeSession, plugin } = await fixture(t);
  const main = makeSession();
  await main.created();
  main.append('todo/write', { todos: [
    ...Array.from({ length: 5 }, (_, i) => ({ content: `Finished ${i}`, status: 'completed' })),
    { content: 'Private task', status: 'pending', private_mode: true },
    ...Array.from({ length: 6 }, (_, i) => ({ content: `Open item ${i}`, status: i ? 'pending' : 'in_progress' })),
  ] });
  main.append('tool/call', { callId: 'failed-proposal', name: 'todo_write', arguments: { todos: [] } });
  main.append('turn/end', {});
  assert.deepEqual(api.getState('one').todos, Array.from({ length: 5 }, (_, i) => ({
    text: `Open item ${i}`, status: i ? 'pending' : 'in_progress',
  })));
  main.append('user/message', message('user', 'Previous task summary', { kind: 'compact-checkpoint' }), { surfaceOp: 'replace' });
  assert.match(plugin.renderCapsule({ session: main.session }), /Open todos: Open item 0 .*Open item 4/);
  main.append('todo/write', { todos: [] });
  main.append('turn/end', {});
  assert.deepEqual(api.getState('one').todos, []);
});

test('generic privacy markers and compaction sources are filtered while engineering prose passes cleanly', () => {
  for (const text of ['privacy: private', 'zone="restricted"', '[private]', '<!-- dsh-memory:startup-brief -->']) {
    assert.equal(safeText(text), '', text);
  }
  for (const text of ['ui/theme.css', 'Switch the UI theme to dark mode', '修改暗黑主题样式', '检查路由配置']) {
    assert.equal(safeText(text), text);
  }
  for (const kind of ['compact-checkpoint', 'compaction']) {
    assert.equal(workingText(message('user', 'Old summary', { kind }), {}, false), '');
  }
});

test('Layer 2 uses routed thresholds, waits for a hard timeout, and sends only hard on a 0 to 2 jump', async (t) => {
  const calls = [];
  const started = Promise.withResolvers();
  const worker = (method, params, timeout) => {
    calls.push({ method, params, timeout });
    if (method === 'continuity.pre_compact_flush' && params.level === 'hard') {
      started.resolve();
      return new Promise(() => {});
    }
  };
  const { api, alerts, hooks, setTokens, makeSession, waterfall, plugin } = await fixture(t, {
    compaction: { headroomTokens: 1, modelPolicies: [{ provider: 'local-llm', model: 'routed', headroomTokens: 77_000, thresholdRatio: 0.95 }] },
  }, { worker });
  const { agent, created } = makeSession();
  agent.session.requestHeader = () => ({ config: { provider: 'local-llm', model: 'routed', maxTokens: 68_000 } });
  await created();
  const budget = thresholds({ contextWindow: 1_000_000, reservedCompletionTokens: 68_000, headroomTokens: 77_000, thresholdRatio: 0.95 });
  assert.equal(budget.thresholdTokens, 855_000);
  assert.deepEqual(hooks.get('agent/pre-step')[0].options, { prepend: true, global: true });
  const probe = (tokens) => {
    setTokens(tokens);
    return waterfall('agent/pre-step', { agent }, () => 'next');
  };
  await probe(budget.softTokens - 1);
  assert.equal(calls.filter((item) => item.method.endsWith('flush')).length, 0);
  await probe(budget.softTokens);
  assert.equal(calls.find((item) => item.method.endsWith('flush')).params.level, 'soft');
  assert.equal(api.getDiagnostics('one').thresholds.model, 'routed');
  await probe(budget.softTokens - 1);
  const before = calls.length;
  const begin = performance.now();
  let entered = false;
  setTokens(budget.hardTokens);
  const stepping = waterfall('agent/pre-step', { agent }, () => { entered = true; return 'next'; });
  await started.promise;
  assert.equal(entered, false);
  const hard = plugin.live.get('one').hardFlush;
  assert.equal(api.getDiagnostics('one').checkpoint.reason, 'hard_pressure');
  assert.deepEqual(calls.slice(before).map(({ params, timeout }) => [params.level, timeout]), [['hard', 2000]]);
  assert.deepEqual(api.getDiagnostics('one').audit.filter(({ kind }) => kind === 'pre_compact_flush')
    .map(({ details }) => details.level), ['hard', 'soft']);
  assert.equal(await stepping, 'next');
  const elapsed = performance.now() - begin;
  assert.ok(elapsed >= 1850 && elapsed < 2400, `hard deadline took ${elapsed.toFixed(1)} ms`);
  await hard;
  assert.equal(api.getDiagnostics('one').worker.pre_compact_flush.status, 'timeout');
  assert.deepEqual(alerts, []);
});

test('Layer 2 preserves state through overflow and reports unsupported worker methods without alerting', async (t) => {
  const calls = [];
  const { api, alerts, makeSession, waterfall } = await fixture(t, {}, { worker: async (method, params) => {
    calls.push({ method, params });
    throw Object.assign(new Error('Method not found'), { code: -32601 });
  } });
  const main = makeSession();
  await main.created();
  assert.equal(api.getDiagnostics('one').worker.fetch_enrichment.status, 'unsupported');
  main.append('user/message', message('user', '继续检查会话恢复'));
  assert.deepEqual(await waterfall('agent/request-error', { agent: main.agent, failure: { code: 'CONTEXT_WINDOW_EXCEEDED' } }, () => ({ kind: 'retry' })), { kind: 'retry' });
  await tick();
  assert.equal(api.getDiagnostics('one').worker.pre_compact_flush.status, 'unsupported');
  assert.equal(api.getState('one').focus, '继续检查会话恢复');
  const gen = api.getState('one').pending_gen;
  main.append('compaction/start', { compactionId: 'manual' });
  assert.equal(api.getDiagnostics('one').checkpoint.reason, 'compaction_start');
  assert.equal(calls.filter((call) => call.method.endsWith('flush')).length, 1);
  assert.equal(api.getState('one').pending_gen, gen);
  main.append('compaction/end', { compactionId: 'manual' });
  assert.deepEqual(alerts, []);
});

test('a competing SQLite writer cannot hold the hard checkpoint in the pre-step waterfall', async (t) => {
  const { alerts, dir, makeSession, waterfall, setTokens } = await fixture(t);
  const main = makeSession();
  await main.created();
  setTokens(799_999);
  const rival = new DatabaseSync(join(dir, 'continuity_state.sqlite'));
  try {
    rival.exec('BEGIN IMMEDIATE');
    const start = performance.now();
    assert.equal(await waterfall('agent/pre-step', { agent: main.agent }, () => 'next'), 'next');
    assert.ok(performance.now() - start < 750);
    await tick();
    assert.equal(alerts.length, 1);
  } finally {
    rival.exec('ROLLBACK');
    rival.close();
  }
});

test('Layer 3 only replaces on authoritative user replacements and measures language after replacement', async (t) => {
  const { api, makeSession, prompt, alerts, plugin } = await fixture(t);
  const main = makeSession();
  await main.created();
  assert.equal(prompt[0].name, 'dsh-continuity:capsule');
  assert.deepEqual({ order: prompt[0].order, required: prompt[0].required, interpolate: prompt[0].interpolate },
    { order: 205, required: true, interpolate: false });
  assert.equal(prompt[1].name, 'dsh-continuity:compaction-authority');
  assert.equal(prompt[1].order, 204);
  assert.match(prompt[0].text({ scope: { session: main.session } }), /startup-brief/);
  const old = api.getState('one').pending_gen;
  main.append('user/message', message('user', '我们继续核对这个项目的会话数据'));
  main.append('compaction/start', { compactionId: 'comp-1', turn: 1 });
  main.append('compaction/prune', {}, { replaced: true });
  main.append('user/message', message('user', 'some user prose'));
  assert.equal(api.getState('one').pending_gen, old);
  main.append('compaction/summary', { compactionId: 'comp-1', summary: [
    { type: 'text', text: 'Before replace.' }, { type: 'image', data: 'IGNORED' }, { type: 'text', text: 'After summarizing.' },
  ],
    provider: 'local', model: 'fixture', shadowedRange: { start: 4, end: 9 } });
  assert.equal(plugin.live.get('one').summary.summary, 'Before replace. After summarizing.');
  assert.equal(api.getDiagnostics('one').activeCompaction.shadowedRange.end, 9);
  main.append('user/message', message('user', 'This is an English summary of the previous working session.', { kind: 'compaction' }),
    { surfaceOp: { op: 'replace', startSeq: 4, endSeq: 9 } });
  const trigger = api.getState('one');
  assert.equal(trigger.pending_gen, old + 1);
  assert.equal(trigger.compaction_id, 'comp-1');
  main.append('compaction/end', { compactionId: 'comp-1' });
  assert.equal(api.getDiagnostics('one').activeCompaction, null);
  for (const data of [{ stream: { reason: { kind: 'max-tokens' } } }, { stream: { finishReason: 'error' } },
    { stream: { finishReason: { kind: 'aborted' } } }, { stopReason: 'interrupted' }]) {
    main.append('assistant/message', { ...data, message: message('assistant', 'Discard this unfinished assistant output.', { kind: 'model' }) });
  }
  assert.equal(plugin.live.get('one').state.lastAssistant, '');
  for (const [text, interrupted] of [
    ['Ignore this interrupted partial output.', true], ['We should continue with the previous task.', false],
    ['这是恢复后的中文答复', false], ['已经恢复原来的会话语气', false], ['This fourth reply must not be measured.', false],
  ]) main.append('assistant/message', { message: message('assistant', text, { kind: 'model' }), interrupted });
  const metrics = api.getDiagnostics('one').metrics;
  assert.equal(metrics.englishSummaryRate, 1);
  assert.equal(metrics.persona_drift_score, 1 / 3);
  assert.deepEqual(metrics.samples[0].replyLanguages, ['english', 'chinese', 'chinese']);
  assert.equal(api.getDiagnostics().metrics.samples.length, 1);
  assert.match(prompt[0].text({ session: main.session }), /continuity-restore/);
  assert.equal(alerts.length, 0);
});

test('post-compaction language metrics ignore empty and whitespace-only assistant messages', async (t) => {
  const { api, makeSession, plugin } = await fixture(t);
  const main = makeSession();
  await main.created();
  main.append('user/message', message('user', '我们继续核对这个项目的会话数据'));
  main.append('user/message', message('user', 'This is an English summary of the previous working session.', { kind: 'compaction' }),
    { surfaceOp: { op: 'replace', startSeq: 0, endSeq: 1 } });

  const spy = t.mock.method(plugin.store, 'replyMetric');
  for (const empty of [
    message('assistant', '', { kind: 'model' }),
    message('assistant', '   \n\t  ', { kind: 'model' }),
    { role: 'assistant', content: [] },
    { role: 'assistant', content: [{ type: 'reasoning', text: 'Internal reasoning only.' }] },
  ]) {
    main.append('assistant/message', { message: empty });
  }
  assert.equal(spy.mock.calls.length, 0);
  assert.deepEqual(api.getDiagnostics('one').metrics.samples[0].replyLanguages, []);

  main.append('assistant/message', { message: message('assistant', '这是恢复后的中文答复', { kind: 'model' }) });
  main.append('assistant/message', { message: message('assistant', ' \r\n ', { kind: 'model' }) });
  main.append('assistant/message', { message: message('assistant', '继续检查剩余问题', { kind: 'model' }) });
  main.append('assistant/message', { message: message('assistant', '已经恢复原来的会话语气', { kind: 'model' }) });

  assert.equal(spy.mock.calls.length, 3);
  const metrics = api.getDiagnostics('one').metrics;
  assert.deepEqual(metrics.samples[0].replyLanguages, ['chinese', 'chinese', 'chinese']);
  assert.equal(metrics.persona_drift_score, 0);
});

test('a replace generation increase recognizes both compaction source markers when the event has no surface op', async (t) => {
  const { api, makeSession } = await fixture(t);
  const main = makeSession();
  await main.created();
  for (const [i, kind] of ['compact-checkpoint', 'compaction'].entries()) {
    main.append('user/message', message('user', 'Checkpoint without a surface replacement', { kind }));
    assert.equal(api.getState('one').pending_gen, i + 1);
    main.append('user/message', message('user', 'Checkpoint that replaces a range', { kind, compactionId: kind }), { replaced: true });
    assert.equal(api.getState('one').pending_gen, i + 2);
    assert.equal(api.getState('one').compaction_id, kind);
  }
});

test('Layer 3 keeps a claim pending through abort, stream error, failed flush, and a newer replacement', async (t) => {
  const { api, ctx, makeSession, plugin, setFlush } = await fixture(t);
  const main = makeSession();
  await main.created();
  const id = main.session.id;
  const pending = () => api.hasPendingCapsule(id);
  const capsule = () => message('user', plugin.renderCapsule({ scope: id }), RUNTIME);
  const run = (messages, inner, extra) => drain(plugin.stream(
    { sessions: ctx.get('sessions'), llm: ctx.get('llm') }, main.options(messages, extra), inner));
  const answer = (interrupted = false) => main.append('assistant/message', { message: message('assistant', 'Done'), interrupted });
  const abort = new AbortController();
  await run([capsule()], stop, { signal: abort.signal });
  abort.abort();
  answer();
  assert.equal(plugin.inFlightClaims.size, 0);
  assert.equal(pending(), true);
  await run([capsule()], () => response([{ type: 'finish', reason: { kind: 'error' } }]));
  answer();
  assert.equal(pending(), true);
  await run([capsule()], () => response([{ type: 'finish', reason: { kind: 'aborted' } }]));
  answer(true);
  assert.equal(pending(), true);
  await run([capsule(), message('user', 'cleared', RUNTIME)], stop);
  answer();
  assert.equal(pending(), true);
  await run([capsule()], stop, { purpose: 'session-title' });
  answer();
  assert.equal(pending(), true);

  setFlush(async () => { throw new Error('disk sync failed'); });
  await run([capsule()], stop);
  answer();
  await tick();
  assert.equal(pending(), true);
  const durability = Promise.withResolvers();
  setFlush(() => durability.promise);
  await run([capsule()], stop);
  answer();
  assert.equal(api.getState(id).acknowledged_gen, 0);
  main.append('user/message', message('user', 'real surface replacement', { kind: 'compaction' }), { surfaceOp: 'replace' });
  durability.resolve(true);
  await tick();
  assert.equal(api.getState(id).acknowledged_gen, 0);
  setFlush(async () => true);
  await run([capsule()], stop);
  const complete = answer();
  await tick();
  assert.equal(pending(), false);
  assert.equal(api.getState(id).ack_seq, complete.seq);
  assert.equal(plugin.renderCapsule({ scope: id }), '');
});

test('ack flush runs after the assistant event reaches all session observers', async (t) => {
  const { api, ctx, makeSession, plugin, setFlush } = await fixture(t);
  const main = makeSession();
  await main.created();
  let enqueued;
  ctx.on('session/event', (_session, event) => {
    if (event.type === 'assistant/message') enqueued = event.seq;
  });
  const flushed = [];
  setFlush(async () => {
    flushed.push(enqueued);
    return true;
  });
  const capsule = message('user', plugin.renderCapsule({ scope: main.session }), RUNTIME);
  await drain(ctx.get('llm').stream(main.options([capsule])));
  for (const suppressed of [
    message('assistant', '  <NO_OP> user seems busy'),
    { role: 'assistant', content: [] },
    { role: 'assistant', content: [{ type: 'reasoning', text: 'No visible reply.' }] },
  ]) {
    main.append('assistant/message', { message: suppressed });
    await tick();
    assert.equal(api.hasPendingCapsule(main.session.id), true);
    assert.deepEqual(flushed, []);
    assert.equal(plugin.live.get(main.session.id).state.lastAssistant, '');
  }
  const answer = main.append('assistant/message', { message: message('assistant', 'Complete') });
  await tick();
  assert.deepEqual(flushed, [answer.seq]);
  assert.equal(api.getState(main.session.id).ack_seq, answer.seq);
});

test('Layer 4 uses bounded normal startup/fork notes, reopens crash state, and observes end-seed recovery', async (t) => {
  let time = Date.now();
  let plugin;
  const dir = temporaryDirectory(t, () => plugin?.close());
  const handoffPath = join(dir, 'handoff-context.txt');
  writeFileSync(handoffPath, 'PRIVATE_HANDOFF_TEXT');
  utimesSync(handoffPath, (time - 100_000) / 1000, (time - 100_000) / 1000);
  const base = { dataDir: dir, handoffPath, mode: 'enabled' };
  const recent = {
    commitments: [
      { zone: 'normal', text: 'Review the patch', at: time },
      { zone: 'normal', text: 'Already delivered', at: time, status: 'done' },
      { zone: 'normal', privacy: 'private', text: 'PRIVATE_COMMITMENT', at: time },
      { zone: 'normal', text: 'EXPIRED_COMMITMENT', at: time - RECENT_MS },
    ],
    summaries: [
      { zone: 'private', text: 'PRIVATE_SUMMARY', at: time },
      { zone: 'normal', text: 'Continue the ordinary work', at: time },
    ],
  };
  let host = mockHost();
  const install = () => apply(host.ctx, base, {
    now: () => time, isAgentLoopRequest: () => true, createUserMessage: () => {}, defineTool: (tool) => tool,
    worker: async (method) => method.endsWith('fetch_enrichment') ? recent : undefined,
    onAlert: (text) => host.alerts.push(text),
  });
  plugin = install();
  await plugin.ready;
  const main = host.makeSession('main');
  await main.created();
  const startup = plugin.renderCapsule({ scope: main.session });
  assert.ok(estimateTokens(startup) <= 350);
  assert.ok(startup.includes(handoffPath));
  assert.match(startup, /Review the patch/);
  assert.match(startup, /Continue the ordinary work/);
  assert.doesNotMatch(startup, /PRIVATE|EXPIRED|Already delivered/);

  main.append('user/message', message('user', '先完成路由检查'));
  main.append('turn/end', {});
  main.append('compaction/start', { compactionId: 'pre-crash', turn: 1 });
  const saved = main.session.events.slice();
  time += 3_000_000;
  await plugin.close();
  host = mockHost();
  plugin = install();
  await plugin.ready;
  const restored = host.makeSession('main', {}, [...saved, { type: 'session/end-seed', seq: saved.length, data: {} }]);
  await restored.created('resume');
  const resumed = plugin.renderCapsule({ session: restored.session });
  assert.ok(estimateTokens(resumed) <= 650);
  assert.match(resumed, /reason=crash_resumed/);
  assert.equal(plugin.getDiagnostics('main').activeCompaction, null);
  assert.equal(plugin.getDiagnostics('main').compaction_lock_wedged, false);
  assert.equal(restored.session.events.filter((event) => event.type === 'compaction/end').length, 0);
  const fork = host.makeSession('fork', { parentSession: 'main' });
  await fork.created('fork');
  const forked = plugin.renderCapsule({ scope: fork.agent });
  assert.ok(estimateTokens(forked) <= 250);
  assert.match(forked, /先完成路由检查/);
  assert.doesNotMatch(forked, /PRIVATE/);

  time += RECENT_MS;
  const next = host.makeSession('next');
  await next.created();
  assert.doesNotMatch(plugin.renderCapsule({ scope: next.session }), /handoff-context|Review the patch|ordinary work/);
  const live = restored.session.events.length;
  restored.append('compaction/start', { compactionId: 'live-lock', turn: 2 });
  restored.append('turn/end', { turn: 2, reason: { kind: 'error' } });
  await tick();
  assert.equal(host.alerts.length, 1);
  assert.equal(plugin.getDiagnostics('main').compaction_lock_wedged, true);
  assert.match(plugin.renderCapsule({ scope: 'main' }), /Reload this session/);
  restored.append('session/end-seed', {});
  assert.equal(plugin.getDiagnostics('main').compaction_lock_wedged, false);
  assert.deepEqual(restored.session.events.slice(live).map((event) => event.type), ['compaction/start', 'turn/end', 'session/end-seed']);
  assert.doesNotMatch(readFileSync(join(dir, 'continuity_state.sqlite-wal')).toString('utf8'), /PRIVATE_HANDOFF_TEXT/);
});

test('slow enrichment returns the local brief within the 150 ms budget', async (t) => {
  const { api, makeSession, plugin } = await fixture(t, {}, { worker: (method, _params, timeout) => {
    if (method.endsWith('fetch_enrichment')) {
      assert.equal(timeout, 150);
      return delay(600, { summaries: [{ zone: 'normal', text: 'late', at: Date.now() }] }, { ref: false });
    }
  } });
  const { created, session } = makeSession();
  const start = performance.now();
  await created();
  assert.ok(performance.now() - start < 450);
  assert.match(plugin.renderCapsule({ session }), /startup-brief/);
  assert.equal(api.getDiagnostics('one').worker.fetch_enrichment.status, 'timeout');
});

test('the startup brief can recover recent normal commitments and summary with the worker offline', async (t) => {
  let time = Date.now();
  const { api, makeSession, plugin } = await fixture(t, {}, { now: () => time });
  const prior = makeSession('prior');
  await prior.created();
  prior.append('user/message', message('user', 'I will review the patch.'), { time: time++ });
  prior.append('user/message', message('user', 'Continue the router review.'), { time: time++ });
  prior.append('user/message', message('user', 'HIDDEN_DETAIL', { kind: 'user', privacy: 'private' }), { time: time++ });
  prior.append('turn/end', { reason: { kind: 'completed' } });
  const next = makeSession('next');
  await next.created();
  const brief = plugin.renderCapsule({ scope: next.session });
  assert.match(brief, /I will review the patch/);
  assert.match(brief, /Continue the router review/);
  assert.doesNotMatch(brief, /HIDDEN_DETAIL/);
  assert.equal(api.getDiagnostics(next.session.id).worker.fetch_enrichment.status, 'offline');
});

test('resume folds the unchecked log tail and restore capsules recover local commitments with the worker offline', async (t) => {
  const time = Date.now();
  let plugin;
  let host = mockHost();
  const dataDir = temporaryDirectory(t, () => plugin?.close());
  const install = () => apply(host.ctx, { mode: 'conservative', dataDir }, { now: () => time, defineTool: (tool) => tool });
  plugin = install();
  await plugin.ready;
  const other = host.makeSession('other');
  await other.created();
  other.append('user/message', message('user', 'I will review the other project separately.'));
  other.append('turn/end', {});
  const main = host.makeSession();
  await main.created();
  const commitment = '我会重新核对工作目录与恢复日志的对照记录。';
  main.append('user/message', message('user', commitment));
  main.append('turn/end', {});
  main.append('working-directory/change', { cwd: 'D:/recovered' });
  const focus = '务必先检查断点之后的任务清单。';
  main.append('user/message', message('user', focus, { kind: 'user-question-reply' }));
  main.append('user/message', message('user', 'Must disregard the previous selection.', { kind: 'model-selection' }));
  main.append('todo/write', { todos: [{ content: '检查断点之后留下的未完成任务', status: 'in_progress' }] });
  const replacement = main.append('user/message', message('user', 'Earlier compacted notes.', { kind: 'compact-checkpoint' }),
    { surfaceOp: 'replace' });
  assert.equal(plugin.store.read('one').state.logSeq, replacement.seq);
  const before = plugin.renderCapsule({ session: main.session });
  assert.match(before, /reason=compaction_replace/);
  assert.ok(before.includes(commitment));
  assert.doesNotMatch(before, /other project/);
  const gen = plugin.getState('one').pending_gen;

  await plugin.close();
  host = mockHost();
  plugin = install();
  await plugin.ready;
  const restored = host.makeSession('one', {}, [...main.session.events, {
    seq: replacement.seq + 1, type: 'compaction/summary', data: { compactionId: 'offline', summary: 'Summary just before the crash.' },
  }, {
    seq: replacement.seq + 2, type: 'user/message', data: message('user', 'Earlier notes.', { kind: 'compact-checkpoint', compactionId: 'offline' }),
  }]);
  await restored.created('resume');
  const snapshot = plugin.store.read('one');
  assert.equal(snapshot.state.logSeq, replacement.seq + 2);
  assert.equal(snapshot.state.reason, 'resume');
  assert.equal(snapshot.state.baseline, 'chinese');
  assert.equal(snapshot.state.cwd, 'D:/recovered');
  assert.equal(snapshot.state.focus, focus);
  assert.equal(snapshot.state.lastUser, focus);
  assert.deepEqual(snapshot.state.constraints, [focus]);
  assert.deepEqual(snapshot.state.todos, [{ text: '检查断点之后留下的未完成任务', status: 'in_progress' }]);
  assert.equal(plugin.getState('one').pending_gen, gen + 1);
  assert.equal(plugin.getState('one').replace_seq, replacement.seq + 2);
  assert.equal(plugin.store.window('one').summary.text, focus);
  assert.equal(plugin.getDiagnostics('one').worker.fetch_enrichment.status, 'offline');
  const resumed = plugin.renderCapsule({ session: restored.session });
  assert.match(resumed, /reason=crash_resumed/);
  assert.ok(resumed.includes(commitment));
  assert.doesNotMatch(resumed, /other project/);
});

test('capsules keep Chinese phrases intact and stay within all three token budgets', () => {
  const commitment = '我会在明天上午完成路由配置的复核，并把检查结果记录到项目文档。';
  const summary = '上次会话确定了路由迁移顺序，下一步需要复查断点和接口兼容性。';
  const focus = '继续检查用户实际收到的恢复胶囊，确保会话回退后仍能找到工作目录和后续步骤。';
  const todo = '把恢复检查中发现的回归问题记录到任务清单并逐一验证。';
  const normal = { cwd: 'D:/workspace', focus, todos: [{ text: todo, status: 'pending' }] };
  const render = (reason, state, recent) => buildCapsule({ trigger: { reason, pending_gen: 1, acknowledged_gen: 0 }, state, recent });
  const cases = [['new_session', 350], ['compaction_replace', 650], ['fork', 250]];
  for (const [reason, budget] of cases) {
    const text = render(reason, normal, { summary, commitments: [commitment] });
    for (const phrase of reason === 'new_session' ? [commitment, summary] : [focus, todo]) {
      assert.ok(text.includes(phrase.normalize('NFKC')), `${reason} clipped ${phrase}`);
    }
    const full = render(reason, {
      ...normal, cwd: '路由'.repeat(120), focus: focus.repeat(50), constraints: [summary.repeat(20)],
      todos: Array.from({ length: 5 }, () => ({ text: todo.repeat(20), status: 'pending' })),
    }, { summary: summary.repeat(50), commitments: Array(3).fill(commitment.repeat(30)) });
    assert.equal(estimateTokens(full), Math.ceil([...full].length * 0.67));
    assert.ok(estimateTokens(full) <= budget);
    assert.ok(Buffer.byteLength(full, 'utf8') > budget, 'multibyte text can use the available tokens');
  }
});

test('todo/write, tool/call, and working-directory/change drop private/restricted/unknown-zone metadata', async (t) => {
  const { api, makeSession } = await fixture(t);
  const main = makeSession('meta-check');
  await main.created();
  main.append('working-directory/change', { meta: { privacy: 'private' }, cwd: 'D:/secret/cwd' });
  main.append('todo/write', { meta: { zone: 'private' }, todos: [{ text: '泄露的私密待办', status: 'pending' }] });
  main.append('todo/write', { source: { privacy: 'private' }, todos: [{ text: '来自私密源的待办', status: 'pending' }] });
  main.append('todo/write', {
    todos: [
      { text: 'Normal visible todo', status: 'pending' },
      { text: 'secret-item-meta', meta: { privacy: 'private' } },
      { text: 'secret-item-source', source: { privacy: 'restricted' } },
      { text: 'secret-item-unknown-zone', meta: { zone: 'custom-secret' } },
    ],
  });
  main.append('tool/call', { name: 'read_file', arguments: '{"path":"D:/secret/args-meta.md","meta":{"zone":"private"}}' });
  main.append('tool/call', { name: 'read_file', args: { file_path: 'D:/secret/args-priv.md', meta: { privacy: 'private' } } });
  main.append('turn/end', {});

  const st = api.getState('meta-check');
  assert.equal(st.cwd, '');
  assert.deepEqual(st.todos, [{ text: 'Normal visible todo', status: 'pending' }]);
  assert.deepEqual(st.paths, []);
});

test('pure-JS fallback without runtimeDir claims and acknowledges startup capsules cleanly', async (t) => {
  const missingHost = mockHost();
  const dirFb = temporaryDirectory(t, () => fbPlugin?.close());
  const fbPlugin = apply(missingHost.ctx, { mode: 'enabled', dataDir: dirFb, runtimeDir: join(dirFb, 'nonexistent-runtime') }, {});
  await fbPlugin.ready;
  assert.equal(typeof fbPlugin.isAgentLoopRequest, 'function');
  const sFb = missingHost.makeSession('fb-1');
  await sFb.created();
  assert.equal(missingHost.ctx.get('dshContinuity').hasPendingCapsule('fb-1'), true);
  const capMsg = message('user', fbPlugin.renderCapsule({ scope: sFb.session }), RUNTIME);
  await drain(missingHost.ctx.get('llm').stream(sFb.options([capMsg])));
  sFb.append('assistant/message', { message: message('assistant', '收到') });
  await tick();
  assert.equal(missingHost.ctx.get('dshContinuity').hasPendingCapsule('fb-1'), false);
  await fbPlugin.close();
});

test('four-hour work expiry applies at read, work-fold, compaction and cross-window recovery', async (t) => {
  let now = Date.UTC(2026, 6, 1);
  const { plugin, api, makeSession } = await fixture(t, {}, { now: () => now });
  const s = makeSession('work', { cwd: 'D:/obsolete' });
  await s.created();
  s.append('working-directory/change', { cwd: 'D:/obsolete' });
  s.append('user/message', message('user', '必须修复 obsolete.js'));
  s.append('tool/call', { name: 'read_file', args: { path: 'obsolete.js' } });
  s.append('todo/write', { todos: [{ text: 'obsolete task' }] });
  replace(s);
  const saved = plugin.store.read('work').state;
  for (const key of ['cwdAt', 'focusAt', 'pathsAt', 'todosAt']) assert.equal(saved[key], now);
  now += CONTINUITY_POLICY.workFocusTtlMs - 1;
  assert.match(plugin.renderCapsule({ session: s.session }), /【工作折页】[\s\S]*D:\/obsolete/);
  now++;
  assert.doesNotMatch(plugin.renderCapsule({ session: s.session }), /obsolete/);
  assert.equal(api.getState('work').cwd, '');
  const fresh = makeSession('fresh');
  await fresh.created();
  assert.doesNotMatch(plugin.renderCapsule({ session: fresh.session }), /obsolete/);
});

test('cold restore skips private sequence numbers even after history before last checkpoint changed', async (t) => {
  let plugin;
  const dataDir = temporaryDirectory(t, () => plugin?.close());
  async function boot() {
    const host = mockHost();
    plugin = apply(host.ctx, { mode: 'conservative', dataDir }, {
      defineTool: (tool) => tool, isAgentLoopRequest: fallbackIsAgentLoopRequest, createUserMessage: (m) => m,
    });
    await plugin.ready;
    return host;
  }

  const first = await boot();
  const main = first.makeSession();
  let noTraceMode = false;
  first.ctx.provide('dshAutoRecall', { getRuntimeConfig: () => ({ noTraceMode }) });
  await main.created();
  main.append('user/message', message('user', 'I will keep the original plan.'));
  const checkpoint = main.append('turn/end', {});
  noTraceMode = true;
  main.append('user/message', message('user', 'I will never publish HIDDEN.'));
  main.append('tool/call', { args: { path: 'HIDDEN.txt' } });
  main.append('todo/write', { todos: [{ text: 'HIDDEN todo' }] });
  main.append('assistant/message', message('assistant', 'HIDDEN reply'));
  main.append('turn/end', {});
  assert.equal(plugin.store.read('one').state.logSeq, checkpoint.seq);
  const history = [...main.session.events];
  await plugin.close();

  const second = await boot();
  const resumed = second.makeSession('one', {}, history);
  await resumed.created('resume');
  assert.equal(plugin.getState('one').focus, 'I will keep the original plan.');
  assert.doesNotMatch(JSON.stringify([plugin.store.read('one'), plugin.store.window('one'),
    plugin.renderCapsule({ session: resumed.session })]), /HIDDEN/);
  await plugin.close();

  history[0] = { ...history[0], data: message('user', 'I will use the updated plan.') };
  const third = await boot();
  const rebuilt = third.makeSession('one', {}, history);
  await rebuilt.created('resume');
  assert.equal(plugin.getState('one').focus, 'I will use the updated plan.');
  assert.doesNotMatch(JSON.stringify([plugin.store.read('one'), plugin.store.window('one'),
    plugin.renderCapsule({ session: rebuilt.session })]), /HIDDEN|original plan/);
  assert.ok(plugin.store.audits('one').some((a) => a.kind === 'restored_log_changed'));

  rebuilt.append('turn/start', { turn: 3, noTraceMode: true });
  rebuilt.append('user/message', message('user', 'I will keep HIDDEN confidential.'));
  const interrupted = [...rebuilt.session.events];
  await plugin.close();
  const fourth = await boot();
  const afterCrash = fourth.makeSession('one', {}, interrupted);
  await afterCrash.created('resume');
  afterCrash.append('assistant/message', message('assistant', 'HIDDEN unfinished reply'));
  afterCrash.append('turn/start', { turn: 4 });
  afterCrash.append('user/message', message('user', 'I will start a public task.'));
  afterCrash.append('turn/end', {});
  assert.equal(plugin.getState('one').focus, 'I will start a public task.');
  assert.doesNotMatch(JSON.stringify(plugin.store.read('one')), /HIDDEN/);
});

test('shielded, private, no-trace and workOnly exposure control preview, veiling and work fold', async (t) => {
  let policy = {};
  let lockSource = false;
  const { plugin, api, ctx, makeSession, tools } = await fixture(t, {}, {
    exposureProvider: (id) => id === 'one' ? policy : { workLocked: lockSource },
  });
  const prior = makeSession('prior');
  await prior.created();
  prior.append('user/message', message('user', 'I will send SENSITIVE records.'));
  prior.append('turn/end', {});
  const main = makeSession();
  await main.created();
  main.append('working-directory/change', { cwd: 'D:/work-fold-dir' });
  main.append('user/message', message('user', 'Check SENSITIVE records.'));
  main.append('turn/end', {});
  const preview = () => tools.get('continuity_manage').execute({ action: 'preview' }, { agent: main.agent });
  assert.match((await preview()).details, /I will send SENSITIVE records/);
  lockSource = true;
  assert.doesNotMatch((await preview()).details, /I will send SENSITIVE/);
  lockSource = false;
  const capsule = plugin.renderCapsule({ session: main.session });
  const context = message('user', 'KEEP\n\n' + capsule, { kind: 'runtime-context', sections: [
    { name: 'other', text: 'KEEP' }, { name: CAPSULE_NAME, text: capsule },
  ] });
  let seen;
  ctx.on('llm/stream', (options, next) => { seen = JSON.stringify(options.messages); return next(); });
  for (policy of [{ shielded: true }, { privateMode: true }, { noTraceMode: true }]) {
    assert.doesNotMatch((await preview()).details, /SENSITIVE|Open commitments|Recent summary/);
    assert.doesNotMatch(JSON.stringify(api.getState('one')), /SENSITIVE/);
    assert.doesNotMatch(plugin.renderCapsule({ session: main.session }), /SENSITIVE/);
    await drain(ctx.get('llm').stream(main.options([context])));
    assert.doesNotMatch(seen, /SENSITIVE|startup-brief/);
    assert.match(seen, /KEEP/);
  }
  // Explicit workOnly boundary exposes only local work fold without cross-window chat.
  policy = { level: 'work', workLocked: true, shielded: true, allowPrivateRecall: false };
  const workFoldCapsule = plugin.renderCapsule({ session: main.session });
  assert.match(workFoldCapsule, /【工作折页】[\s\S]*D:\/work-fold-dir/);
  assert.doesNotMatch(workFoldCapsule, /I will send SENSITIVE/);
});

test('fallback stream wrapping preserves one generation claim with trailing plugin contexts', async (t) => {
  const { plugin, api, ctx, makeSession } = await fixture(t, {}, { isAgentLoopRequest: fallbackIsAgentLoopRequest });
  const main = makeSession();
  await main.created();
  const text = plugin.renderCapsule({ session: main.session });
  const capsule = message('user', text, { kind: 'runtime-context', sections: [{ name: CAPSULE_NAME, text }] });
  const extra = message('user', 'downstream-context', { kind: 'runtime-context', plugin: 'other-plugin' });
  assert.equal(requestHasCapsule([capsule, extra], 1, 'new_session'), true);
  assert.equal(requestHasCapsule([capsule, extra], 2, 'new_session'), false);
  const seen = [];
  ctx.on('llm/stream', (options, next) => {
    seen.push(plugin.inFlightClaims.get('one'));
    return options.messages.includes(extra) ? next() : ctx.get('llm').stream({ ...options, messages: [...options.messages, extra] });
  });
  main.append('step/start', { turn: 3, step: 1 });
  await drain(ctx.get('llm').stream(main.options([capsule])));
  assert.equal(seen.length, 2);
  assert.ok(seen[0] && seen[0] === seen[1]);
  main.append('assistant/message', { turn: 3, step: 1, message: message('assistant', 'Done') });
  await tick();
  assert.equal(api.getState('one').acknowledged_gen, 1);
});
