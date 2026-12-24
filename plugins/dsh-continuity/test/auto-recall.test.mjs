import assert from 'node:assert/strict';
import { test } from 'node:test';
import { join } from 'node:path';
import { fixture, message } from './fixtures.mjs';
import { COMPACTION_INSTRUCTION } from '../src/continuity/journal.js';
import { apply as applyAutoRecall } from '../../dsh-auto-recall/index.js';
import { planRecallQuery, recentMessages } from '../../dsh-auto-recall/conversation.js';

test('auto-recall interoperates with dshContinuity protected IDs, group restriction and marker filtering', async (t) => {
  const { dir, api, makeSession, plugin } = await fixture(t);
  const session = makeSession('recovering');
  await session.created();
  assert.equal(api.hasPendingCapsule('recovering'), true);
  assert.equal(plugin.store.acknowledge('recovering', 1, 0, Date.now()), true);
  assert.equal(api.hasPendingCapsule('recovering'), false);

  const services = new Map();
  const events = new Map();
  const requests = [];
  services.set('dshMemoryWorker', {
    getState: () => 'READY',
    getForgetEpoch: () => 0,
    isForgetFrozen: () => false,
    async recall(params) {
      requests.push(params);
      return { items: [], forgetEpoch: 0 };
    },
  });
  services.set('dshContinuity', api);
  const ctx = {
    get: (key) => services.get(key),
    provide: (key, value) => services.set(key, value),
    on: (name, fn) => {
      const list = events.get(name) ?? [];
      list.push(fn);
      events.set(name, list);
    },
  };
  const recall = applyAutoRecall(ctx, { enabled: true, logRawText: true, hotDir: dir, logPath: join(dir, 'trace.jsonl') });
  recall.updateRuntimeConfig({ defaultBudget: 500 });

  const noisy = message('user', 'EXCLUDE_RUNTIME_TEXT', { kind: 'runtime-context' });
  const question = '你记得我们之前的路由项目文档保存在哪里吗？';
  const markers = ['continuity-restore', 'startup-brief', 'compact-alert']
    .map((name) => `<!-- dsh-memory:${name} EXCLUDE_MARKER_TEXT -->`).join('\n');
  const user = { ...message('user', question + '\n' + markers), id: 'msg-public-1' };
  const runPreStep = (sessionId, messages, beforeReturn) => events.get('agent/pre-step')[0](
    { sessionId, messages }, async () => {
      beforeReturn?.();
      return { kind: 'enter', messages };
    });

  await runPreStep('recovering', [noisy, user, noisy], () => {
    session.append('user/message', message('user', 'Summary of the previous work', { kind: 'compact-checkpoint' }), { replaced: true });
  });
  assert.equal(api.hasPendingCapsule('recovering'), true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].query, question);
  assert.doesNotMatch(JSON.stringify(requests[0]), /EXCLUDE_RUNTIME_TEXT|EXCLUDE_MARKER_TEXT/);

  // Restrict a turn via dshContinuity and confirm auto-recall skips retrieval for that protected message.
  const start = session.append('turn/start', { turn: 9 });
  const restrictedUser = { ...message('user', '你记得我们之前的私密路由在哪里吗？'), id: 'msg-restricted-9' };
  session.append('user/message', restrictedUser);
  assert.equal(api.restrictGroupTurn({
    sessionId: 'recovering', startSeq: start.seq, turn: 9, humanMessageId: 'msg-restricted-9',
  }), true);
  assert.ok(api.getProtectedMessageIds('recovering').has('msg-restricted-9'));
  await runPreStep('recovering', [restrictedUser]);
  assert.equal(requests.length, 1, 'auto-recall must skip turns whose message ID is protected by dshContinuity');

  // Verify conversation utilities strip runtime-context and continuity markers cleanly.
  const prior = message('assistant', '最后确定的归档方案是路由索引。' + markers);
  assert.deepEqual(recentMessages([prior, ...Array(25).fill(noisy), user], 26), [prior]);
  const plan = planRecallQuery(question + markers, [prior, noisy], {
    readMessage: (msg) => msg.content[0].text, clean: (text) => text, isPrivate: () => false,
  }, { intentGate: true, focusedRecall: true });
  assert.doesNotMatch(JSON.stringify(plan), /EXCLUDE_RUNTIME_TEXT|EXCLUDE_MARKER_TEXT/);

  for (const fn of events.get('dispose') ?? []) await fn();
});

test('dshAutoRecall allowPrivateRecall=false does not trip recallDenied or suppress public continuity, while privateMode and noTraceMode still shield', async (t) => {
  const flushes = [];
  const { dir, ctx, makeSession, plugin } = await fixture(t, {}, {
    worker: async (method, params) => {
      if (method === 'continuity.pre_compact_flush') flushes.push(params);
      return { ok: true };
    },
  });
  const recallEvents = new Map();
  const recallServices = new Map();
  const recallCtx = {
    get: (key) => recallServices.get(key),
    provide: (key, value) => recallServices.set(key, value),
    on: (name, fn) => {
      const list = recallEvents.get(name) ?? [];
      list.push(fn);
      recallEvents.set(name, list);
    },
  };
  const recall = applyAutoRecall(recallCtx, {
    enabled: true,
    allowPrivateRecall: false,
    privateMode: false,
    noTraceMode: false,
    hotDir: dir,
    logPath: join(dir, 'trace-allow-private.jsonl'),
  });
  t.after(async () => {
    for (const fn of recallEvents.get('dispose') ?? []) await fn();
  });
  ctx.provide('dshAutoRecall', recall);

  const s = makeSession('pub-session');
  await s.created();
  const userMsg = {
    ...message('user', '我们约好明天一起复查路由清单。' + '另外我们顺便确认网关超时与健康探针。'.repeat(60)),
    id: 'u-pub-1',
  };
  s.append('user/message', userMsg);
  s.append('turn/end', {});
  s.session.surface.nodes = [0];
  s.session.deriveMessages = () => [userMsg];

  const expOpen = plugin.exposure('pub-session');
  assert.equal(expOpen.recallDenied, false);
  assert.equal(expOpen.hidden, false);
  assert.equal(expOpen.excluded, false);

  const capsuleOpen = plugin.renderCapsule({ session: s.session });
  assert.match(capsuleOpen, /<!--\s*dsh-memory:startup-brief\b/);
  assert.match(capsuleOpen, /复查路由清单/);

  await plugin.flush(plugin.live.get('pub-session'), 'hard', 'hard_pressure');
  assert.equal(flushes.length, 1);

  ctx.on('llm/stream', async function* () {
    const out = '【此刻】准备复查路由清单。\n【近事】等待完成最终核对。\n§ops:\nadd u1: 明天一起复查路由清单';
    yield { type: 'block-start', index: 0, blockType: 'text' };
    yield { type: 'text-delta', index: 0, text: out };
    yield { type: 'block-end', index: 0, block: { type: 'text', text: out } };
    yield { type: 'finish', reason: { kind: 'stop' } };
  });
  const compactOpts = s.options([userMsg, message('user', COMPACTION_INSTRUCTION)], { purpose: 'compaction', loop: false });
  let compacted = '';
  for await (const chunk of ctx.get('llm').stream(compactOpts)) {
    if (chunk.type === 'text-delta') compacted += chunk.text;
  }
  assert.match(compacted, /\[起\d\d-\d\d\|↻0\].*复查路由清单/);
  assert.doesNotMatch(compacted, /§ops:|\bu1\b/);

  recall.updateRuntimeConfig({ privateMode: true, noTraceMode: false });
  const expPrivate = plugin.exposure('pub-session');
  assert.equal(expPrivate.privateMode, true);
  assert.equal(expPrivate.excluded, true);
  assert.equal(expPrivate.hidden, true);
  assert.doesNotMatch(plugin.renderCapsule({ session: s.session }), /复查路由清单/);
  await plugin.flush(plugin.live.get('pub-session'), 'hard', 'hard_pressure');
  assert.equal(flushes.length, 1);

  recall.updateRuntimeConfig({ privateMode: false, noTraceMode: true });
  const expNoTrace = plugin.exposure('pub-session');
  assert.equal(expNoTrace.noTrace, true);
  assert.equal(expNoTrace.excluded, true);
  assert.equal(expNoTrace.hidden, true);
  assert.doesNotMatch(plugin.renderCapsule({ session: s.session }), /复查路由清单/);
  await plugin.flush(plugin.live.get('pub-session'), 'hard', 'hard_pressure');
  assert.equal(flushes.length, 1);
});
