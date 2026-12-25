import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const AUTO_RECALL_DIR = path.join(REPO_ROOT, 'plugins', 'dsh-auto-recall');
const PANEL_DIR = path.join(REPO_ROOT, 'plugins', 'dsh-memory-panel');

function importFile(absPath) {
  return import(pathToFileURL(absPath).href);
}

test('dsh-auto-recall: tokenizer, auth-gate, query-plan, and evidence grading', async () => {
  const qwen = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'qwen-tokens.js'));
  const auth = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'auth-gate.js'));
  const conv = await importFile(path.join(AUTO_RECALL_DIR, 'conversation.js'));
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));

  assert.equal(qwen.hasExactQwenTokenizer(), true);
  assert.ok(qwen.estimateTokens('你好世界 hello world') > 0);

  assert.equal(auth.containsCredential('normal note about postgres'), false);
  assert.equal(auth.containsCredential('token sk-live1234567890abcdef'), true);
  assert.equal(
    auth.sameExposureGrant(
      { hasMoodPlugin: false, authVersion: 1, recallCacheKey: 'k1', policy: { forgetEpoch: 3, allowPrivateRecall: false } },
      { hasMoodPlugin: false, authVersion: 1, recallCacheKey: 'k1', policy: { forgetEpoch: 3, allowPrivateRecall: false } },
      {},
    ),
    true,
  );
  assert.equal(
    auth.sameExposureGrant(
      { hasMoodPlugin: false, authVersion: 1, recallCacheKey: 'k1', policy: { forgetEpoch: 3, allowPrivateRecall: false } },
      { hasMoodPlugin: false, authVersion: 1, recallCacheKey: 'k1', policy: { forgetEpoch: 4, allowPrivateRecall: false } },
      {},
    ),
    false,
  );

  const plan = conv.planRecallQuery(
    '它怎么处理 work-stealing 队列？',
    [
      { role: 'user', content: '我们在讨论 Rust 里的 Tokio 异步 runtime' },
      { role: 'assistant', content: '好的，你想看哪部分？' },
    ],
    { readMessage: (m) => m.content, isPrivate: () => false },
  );
  assert.ok(plan.query.includes('work-stealing'));
  assert.ok(plan.query.length >= '它怎么处理 work-stealing 队列？'.length);

  const graded = evidence.gradeRecallItems(
    [
      {
        id: 'chunk:1',
        mem_id: 1,
        subject: 'Tokio',
        text: 'Tokio uses a multi-threaded work-stealing scheduler.',
        parts: { rr: 0.91, cos: 0.84, fts: 0.7, c1: true, rr_evidence: { best_other_source: 0.1 } },
        routes: ['vector', 'fts'],
        zone: 'work',
        privacy: 'normal',
        tokens: 12,
      },
      {
        id: 'chunk:2',
        mem_id: 2,
        subject: 'Dinner',
        text: 'Unrelated dinner note.',
        parts: { rr: 0.05, cos: 0.1, fts: 0.0, c1: true, rr_evidence: { best_other_source: 0.91 } },
        routes: ['fts'],
        zone: 'daily',
        privacy: 'normal',
        tokens: 6,
      },
    ],
    'Tokio work-stealing scheduler',
    'Tokio work-stealing scheduler',
    { intent: 3 },
  );
  assert.ok(graded.items.some((item) => item.mem_id === 1));
  assert.ok(!graded.items.some((item) => item.mem_id === 2));
});

test('dsh-auto-recall: stream-abort non-reinforcement and active tool registration', async () => {
  const { apply } = await importFile(path.join(AUTO_RECALL_DIR, 'index.js'));
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-ar-test-'));
  try {
    const events = new Map();
    const tools = new Map();
    const confirms = [];
    const mockCtx = {
      logger: () => ({ info() {}, warn() {}, error() {}, debug() {} }),
      on(name, fn) {
        if (!events.has(name)) events.set(name, []);
        events.get(name).push(fn);
        return () => {};
      },
      once() { return () => {}; },
      effect() {},
      inject(_deps, fn) { fn(mockCtx); },
      provide() {},
      set() {},
      tools: {
        register(def) { tools.set(def.name, def); return () => tools.delete(def.name); },
      },
      dshMemory: {
        isReady: () => true,
        getForgetEpoch: () => 1,
        getPrivacyPolicy: () => ({ allowPrivate: false, privateMode: false, noTraceMode: false }),
        recall: async () => ({
          recall_state: 'complete',
          level: 'L0',
          forgetEpoch: 1,
          confirmation_id: 'conf-1',
          binding: { session_id: 's1', turnId: 't1', requestId: 'r1', attempt: 1, authVersion: 1, forgetEpoch: 1, contentHash: 'h1' },
          items: [
            { id: 'chunk:10', mem_id: 10, kind: 'fact', subject: 'Rust', text: 'Prefer cargo nextest for fast Rust test runs.', rr: 0.88, cos: 0.8, fts: 0.7, routes: ['vector', 'fts'], zone: 'work', privacy: 'normal', tokens: 12, window: { excerpt: false } },
          ],
        }),
        confirmRecall: async (payload) => { confirms.push(payload); return { confirmed: true }; },
        search: async () => ({ items: [], cold_matches: [] }),
      },
    };
    apply(mockCtx, { enabled: true, activeRecallEnabled: true, hotDir: tmpDir });
    assert.ok(events.has('agent/pre-step'));
    assert.ok(events.has('llm/stream'));
    assert.ok(tools.has('dsh_memory_search'));

    const preStep = events.get('agent/pre-step')[0];
    const llmStream = events.get('llm/stream')[0];
    const messages = [
      { role: 'tool', name: 'dsh_memory_search', content: 'old stale result from earlier epoch', tool_call_id: 'tc-old' },
      { role: 'user', content: 'Which Rust test runner do I prefer?' },
    ];
    const stepCtx = {
      sessionId: 's1',
      session: { id: 's1' },
      turnId: 't1',
      messages,
      systemPrompt: 'Base prompt',
    };
    await preStep(stepCtx);

    async function* abortedStream() {
      yield { type: 'error', error: new Error('aborted') };
    }
    try {
      const wrapped = await llmStream(stepCtx, abortedStream());
      if (wrapped && typeof wrapped[Symbol.asyncIterator] === 'function') {
        for await (const _chunk of wrapped) { /* consume */ }
      }
    } catch { /* expected abort */ }
    assert.equal(confirms.length, 0);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('recall correlates worker, turn, active search and gated traces without logging protected turns', async (t) => {
  const { apply } = await importFile(path.join(AUTO_RECALL_DIR, 'index.js'));
  const writes = [];
  t.mock.method(fs.promises, 'mkdir', async () => {});
  t.mock.method(fs.promises, 'stat', async () => ({ size: 0 }));
  t.mock.method(fs.promises, 'chmod', async () => {});
  t.mock.method(fs.promises, 'appendFile', async (_file, line) => { writes.push(JSON.parse(line)); });
  const events = new Map();
  let tool, autoParams, activeParams;
  let reply = { level: 'L2', rerank_fallback: 'rerank_timeout', request_id: 'worker-echo' };
  const ctx = {
    on(name, handler, options) {
      if (name === 'agent/pre-step') assert.deepEqual(options, { global: true });
      events.set(name, handler);
    },
    tools: { register(def) { tool = def; } },
    dshMemoryWorker: {
      getState: () => 'READY', getForgetEpoch: () => 3, isForgetFrozen: () => false,
      async recall(params) {
        autoParams = params;
        if (params.turnId === 'paused-in-flight') api.updateRuntimeConfig({ paused: true });
        if (params.turnId === 'hidden-in-flight') api.updateRuntimeConfig({ noTraceMode: true });
        return { forgetEpoch: 3, items: [], ...reply };
      },
      async call(method, params) {
        assert.equal(method, 'recall.query');
        activeParams = params;
        return params.noTraceMode
          ? { forgetEpoch: 3, items: [], level: 'L0' }
          : { forgetEpoch: 3, items: [], level: 'L3', embed_fallback: 'embed_timeout' };
      },
    },
  };
  const api = apply(ctx, { enabled: true, activeRecallEnabled: true, contextualRecall: false });
  const step = async (id, content = 'Which Rust test runner do I prefer?') => {
    const messages = [{ role: 'user', source: { kind: 'user' }, id, content }];
    const session = { id: 'trace-session', deriveMessages: () => messages };
    await events.get('agent/pre-step')({ messages, session, decision: { messages } });
    return { session };
  };
  const latest = () => api.getRecentTraces()[0];
  const exec = await step('turn-1');
  assert.equal(latest().requestId, 'worker-echo');
  assert.equal(latest().turnId, autoParams.turnId);
  assert.equal(api.getRuntimeState().lastLevel, 'L2');
  assert.equal(api.getRuntimeState().lastFallback, 'rerank_timeout');
  await tool.execute({ query: 'Rust test runner' }, exec);
  const active = latest();
  assert.equal(active.gate, 'active_search');
  assert.equal(active.requestId, activeParams.requestId);
  assert.notEqual(active.requestId, autoParams.requestId);
  assert.equal(active.turnId, 'turn-1');
  assert.equal(active.level, 'L3');
  assert.equal(active.embedFallback, 'embed_timeout');
  assert.equal(active.fallback, true);
  assert.equal(api.getRuntimeState().lastLevel, 'L3');
  assert.equal(api.getRuntimeState().lastFallback, 'embed_timeout');
  for (const state of ['aborted', 'stale']) {
    reply = { recall_state: state };
    await step(state);
    assert.equal(latest().gate, state);
    assert.equal(latest().requestId, autoParams.requestId);
    assert.equal(latest().turnId, state);
  }
  await step('short', 'hi');
  assert.equal(latest().turnId, 'short');
  assert.ok(latest().requestId);
  assert.notEqual(latest().requestId, autoParams.requestId);
  await new Promise(setImmediate);
  assert.ok(writes.some(tr => tr.requestId === active.requestId && tr.turnId === active.turnId));
  const count = writes.length;
  reply = { level: 'L0' };
  await step('paused-in-flight');
  assert.equal(latest().gate, 'paused_post_recall');
  assert.equal(latest().requestId, autoParams.requestId);
  assert.equal(latest().turnId, 'paused-in-flight');
  api.updateRuntimeConfig({ paused: false });
  await step('hidden-in-flight');
  assert.equal(latest().requestId, undefined);
  assert.equal(latest().turnId, undefined);
  const hidden = await step('hidden');
  await tool.execute({ query: 'Rust test runner' }, hidden);
  assert.equal(activeParams.noTraceMode, true);
  api.updateRuntimeConfig({ noTraceMode: false, privateMode: true });
  await step('private-turn');
  await new Promise(setImmediate);
  assert.equal(writes.length, count);
  assert.equal(api.getRuntimeState().lastLevel, 'L3');
  assert.ok(api.getRecentTraces().every(tr => !['hidden', 'private-turn'].includes(tr.turnId)));
});

test('panel overview distinguishes retrieval degradation from worker unavailability', async () => {
  const { createRecallConfig } = await importFile(path.join(PANEL_DIR, 'lib', 'recall-config.js'));
  const { createRpcActions } = await importFile(path.join(PANEL_DIR, 'lib', 'rpc-actions.js'));
  const retrieval = { level: 'L2', degraded: true, reason: 'rerank_timeout' };
  const worker = {
    getState: () => 'READY', getDegradedReason: () => null, getNextRetryAt: () => null,
    call: async () => ({ state: 'READY', retrieval_health: retrieval }),
  };
  const config = createRecallConfig({ ctx: {}, config: {}, worker, hotDir: PANEL_DIR });
  const dispatch = createRpcActions({ worker, ...config });
  const overview = await dispatch('overview', {});
  assert.equal(overview.degraded, false);
  assert.deepEqual(overview.retrievalHealth, retrieval);
  worker.call = async () => ({ state: 'READY' });
  assert.equal((await dispatch('overview', {})).retrievalHealth, null);
  worker.call = async () => { throw new Error('offline'); };
  assert.deepEqual((await dispatch('overview', {})).retrievalHealth, { level: 'L3', degraded: true, reason: 'offline' });
});

test('panel forget HTTP response projects strictly anonymous counts while governance keeps full sessionIds', async () => {
  const { createRpcActions } = await importFile(path.join(PANEL_DIR, 'lib', 'rpc-actions.js'));
  const rawWorkerReceipt = {
    ok: true,
    permanent: true,
    forgetEpoch: 5,
    epoch: 9,
    index_generation: 'gen-abc',
    removed: { memories: 1, chunks: 2 },
    tombstones: 7,
    mirrors: 4,
    memoryIds: ['42'],
    loopKeys: ['loop-1'],
    sessionIds: ['sess-private-1'],
    cache_sessions: ['sess-private-1'],
    scope: 'Local memories and mirrors.',
  };
  let governanceSaw = null;
  const dispatch = createRpcActions({
    sandbox: true,
    worker: { call: async () => rawWorkerReceipt },
    getPanelExposure: () => ({}),
    governance: {
      async erase(send) {
        governanceSaw = await send();
        return governanceSaw;
      },
    },
    state: { forgetEpoch: 4, forgetRevision: 1 },
  });
  const httpRes = await dispatch('forget', {}, null, false, { target_type: 'memory', target_key: '42' });
  assert.deepEqual(governanceSaw.sessionIds, ['sess-private-1']);
  assert.deepEqual(httpRes, {
    ok: true,
    permanent: true,
    forgetEpoch: 5,
    epoch: 9,
    index_generation: 'gen-abc',
    removed: { memories: 1, chunks: 2 },
    tombstones: 7,
    mirrors: 4,
  });
  for (const forbidden of ['memoryIds', 'loopKeys', 'sessionIds', 'cache_sessions', 'scope']) {
    assert.equal(Object.hasOwn(httpRes, forbidden), false, `HTTP forget receipt must omit ${forbidden}`);
  }
});

test('dsh-memory-panel: clean 6 routes, default worker path, and VM-verified client.js bundle', async () => {
  const { resolveWorkerScript, resolveDbPath, resolveHotDir, isSandbox } = await importFile(
    path.join(PANEL_DIR, 'lib', 'environment.js'),
  );
  const { v2Routes } = await importFile(path.join(PANEL_DIR, 'lib', 'routes.js'));

  const workerScript = resolveWorkerScript({});
  assert.ok(workerScript.endsWith(path.join('runtime', 'sandbox_v2', 'worker_v2.py')));
  assert.equal(fs.existsSync(workerScript), true);
  assert.equal(isSandbox({}), true);
  assert.ok(resolveDbPath({}).endsWith('mem_v2.sqlite'));
  assert.ok(resolveHotDir({}).endsWith('runtime'));

  assert.deepEqual(
    Object.keys(v2Routes).sort(),
    [
      'contested_list',
      'contested_resolve',
      'memory_reactivate_cold',
      'prospective_consume',
      'prospective_list_due',
      'prospective_upsert',
    ],
  );

  const bundlePath = path.join(PANEL_DIR, 'client.js');
  const code = fs.readFileSync(bundlePath, 'utf8');
  const manifest = JSON.parse(fs.readFileSync(path.join(PANEL_DIR, 'package.json'), 'utf8'));
  assert.equal(Object.hasOwn(manifest.dsh.client, 'immediately'), false);
  assert.ok(code.includes('createSseHub("dsh-mem/events",'));
  assert.ok(code.length > 50_000);
  assert.ok(code.includes('const CSS_VERSION = "dsh-mem-panel-v1-6b2c90d3"'));

  let registeredModule = null;
  const slots = [];
  const sandbox = {
    console,
    setTimeout,
    clearTimeout,
    URL,
    window: {
      __ModuleLoader__: {
        load(mod) { registeredModule = mod; },
      },
    },
    document: { head: { appendChild() {} }, createElement: () => ({ setAttribute() {}, textContent: '' }), getElementById: () => null },
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(code, sandbox, { filename: 'client.js' });
  assert.ok(registeredModule && registeredModule.id === 'dsh-memory-panel');
  const components = new Map();
  let memories;
  const notices = [];
  const fakeReact = {
    createElement: (...args) => {
      if (typeof args[0] === 'function') components.set(args[0].name, args[0]);
      if (args[0]?.name === 'MemoriesTab') memories = args[1].features.memories;
      return { args };
    },
    createContext: (v) => ({ Provider: () => null, Consumer: () => null, _currentValue: v }),
    useContext: () => ({}),
    forwardRef: (fn) => fn,
    memo: (fn) => fn,
    useState: (v) => [typeof v === 'function' ? v() : v, value => {
      if (typeof value === 'string') notices.push(value);
    }],
    useReducer: (_r, v) => [v, () => {}],
    useEffect() {},
    useLayoutEffect() {},
    useSyncExternalStore: (_sub, getSnap) => getSnap(),
    useMemo: (fn) => fn(),
    useCallback: (fn) => fn,
    useRef: (v) => ({ current: v }),
    useId: () => 'id-1',
    Fragment: Symbol('Fragment'),
  };
  const fakeJsx = { jsx: fakeReact.createElement, jsxs: fakeReact.createElement, Fragment: fakeReact.Fragment };
  const moduleObj = { exports: {} };
  const mockRequire = (id) => {
    if (id === 'react') return fakeReact;
    if (id === 'react/jsx-runtime') return fakeJsx;
    throw new Error(`Unexpected external require: ${id}`);
  };
  const legacy = moduleObj.exports;
  assert.equal(registeredModule.factory(mockRequire, legacy, moduleObj), moduleObj.exports);
  assert.equal(legacy.default, moduleObj.exports.default);
  const returned = registeredModule.factory(mockRequire);
  const plugin = returned.default || returned;
  assert.equal(typeof plugin.apply, 'function');
  sandbox.window.__ModuleLoader__.require = mockRequire;
  vm.runInNewContext(code, sandbox);
  assert.equal(typeof registeredModule.default.apply, 'function');
  const locales = [];
  plugin.apply({
    connection: { rpc: { call: async () => ({ ok: true, value: {} }) } },
    locale: {
      register(ns, dicts) { locales.push({ ns, dicts }); return () => {}; },
      bind: (ns) => (k) => `${ns}:${k}`,
    },
    slots: {
      inject(_name, fn) { fn(); },
      register(meta, render) { slots.push({ meta, render }); return () => {}; },
    },
    on() { return () => {}; },
    effect(fn) { fn?.(); return () => {}; },
  });
  assert.ok(slots.some((s) => s.meta?.name === 'sidebar.panellist' && s.meta?.id === 'memory'));
  assert.ok(slots.some((s) => s.meta?.name === 'main' && s.meta?.key === 'memory'));
  assert.ok(locales.some((l) => l.ns === 'memory.panel'));

  // Walk the registered main slot with the same fake React host, without mounting effects.
  const render = ({ args: [component, props] }) => component(props);
  const root = render(slots.find(s => s.meta.name === 'main').render());
  const panel = render(root);
  const item = { id: 9, target_key: 'private-key-data', text: 'private-body' };
  let receipt = { removed: { rows: 2, edges: 3, note: item.text }, mirrors: 4, tombstones: 0, forgetEpoch: 7,
    cache_sessions: ['private-session'], scope: 'private-scope' };
  render({ args: [panel.args[0], { ...panel.args[1], tab: 'memories', privacyKnown: true, protectedView: false,
    callApi: async (action, payload) => {
      assert.equal(action, 'forget');
      assert.equal(payload.target_key, item.target_key);
      return receipt;
    } }] });
  await memories.executeForget(item);
  assert.match(notices.at(-1), /已清理 5 项记录、写入 0 条墓碑、同步 4 处镜像，Epoch #7；外部聊天日志与离线备份不在清除范围/);
  receipt = { ...receipt, removed: {} };
  await memories.executeForget(item);
  assert.match(notices.at(-1), /已清理 0 项记录、写入 0 条墓碑、同步 4 处镜像，Epoch #7；外部聊天日志与离线备份不在清除范围/);
  receipt = { ...receipt, removed: 0 };
  await memories.executeForget(item);
  assert.match(notices.at(-1), /已清理 0 项/);
  for (const badRemoved of [[], [1], -1, NaN, Infinity, { rows: -1 }, { note: 'dirty' }]) {
    receipt = { ...receipt, removed: badRemoved };
    await memories.executeForget(item);
    assert.equal(notices.at(-1), '已永久遗忘');
  }
  receipt = { ...receipt, removed: 0, mirrors: item.text };
  await memories.executeForget(item);
  assert.equal(notices.at(-1), '已永久遗忘');
  for (const subject of ['Rust', 'Bearer secret123456', '银行卡密码 654321']) {
    await memories.executeForget({ ...item, subject });
    assert.equal(notices.at(-1), '已永久遗忘');
  }
  assert.doesNotMatch(JSON.stringify(notices), /private-|Bearer|银行卡密码|654321|Rust/);
  // The forget broadcast invalidates the generation before the RPC can resolve.
  const hooks = { ...fakeReact };
  let lastForget;
  fakeReact.useState = () => [lastForget, value => { lastForget = value; }];
  fakeReact.useReducer = () => [{ phase: 'public', generation: 0, overview: { forgetEpoch: 7 } }, () => {}];
  fakeReact.useLayoutEffect = effect => effect();
  const pending = Promise.withResolvers();
  const connection = { rpc: { call: async (_, endpoint) => endpoint === 'forget' ? pending.promise : { shielded: false } } };
  const session = () => render({ args: [root.args[0], { ...root.args[1], connection }] }).args[1];
  const before = session();
  const request = before.callApi('forget');
  before.requestGenRef.current++;
  pending.resolve({ ...receipt, mirrors: 4 });
  await assert.rejects(request, /会话已切换/);
  assert.match(session().forgetStatus, /Epoch #7/);
  assert.doesNotMatch(JSON.stringify(lastForget), /private-/);
  fakeReact.useReducer = () => [{ phase: 'private', generation: 0, overview: { forgetEpoch: 7 } }, () => {}];
  assert.equal(session().forgetStatus, '');
  Object.assign(fakeReact, hooks);
  render({ args: [panel.args[0], { ...panel.args[1], tab: 'inject', privacyKnown: true }] });
  const features = { session: {}, memories: {}, injection: { proposals: [], tracesData: { traces: [] } } };
  const toolbar = overview => {
    features.session.overview = { state: 'READY', autoRecall: { state: { lastLatencyMs: 31 } }, ...overview };
    return JSON.stringify(components.get('Toolbar')({ features }));
  };
  const degraded = toolbar({ retrievalHealth: { level: 'L2', degraded: true, reason: 'rerank_timeout' } });
  assert.match(degraded, /● 降级 L2 31ms/);
  assert.match(degraded, /检索已降级至 L2：重排超时/);
  assert.match(degraded, /mem-degraded-bar/);
  for (const [code, label] of [
    ['index_missing_tables', '检索索引表缺失'],
    ['model_sig_mismatch', '嵌入模型版本变更（需重建向量）'],
    ['dirty_fts', '词法索引待同步'],
    ['index_not_ready', '词法索引未就绪'],
    ['vectors_not_ready', '向量索引未就绪'],
  ]) {
    const l0Issue = toolbar({ retrievalHealth: { level: 'L0', degraded: true, reason: code } });
    assert.match(l0Issue, /● 索引异常 \(L0\) 31ms/);
    assert.doesNotMatch(l0Issue, /降级 L0/);
    assert.match(l0Issue, new RegExp(`检索索引异常（L0）：${label.replace(/[()（）]/g, '\\$&')}`));
    const l2Issue = toolbar({ retrievalHealth: { level: 'L2', degraded: true, reason: code } });
    assert.match(l2Issue, /● 降级 L2 31ms/);
    assert.match(l2Issue, new RegExp(`检索已降级至 L2：${label.replace(/[()（）]/g, '\\$&')}`));
  }
  const cpu = toolbar({ retrieval_health: { level: 'L3', degraded: false } });
  assert.match(cpu, /● 就绪 \(L3\) 31ms/);
  assert.doesNotMatch(cpu, /mem-degraded-bar/);
  features.injection.tracesData.traces.push({
    id: 'tr1', level: 'L2', requestId: '12345678private-tail', embedFallback: 'embed_timeout',
    rerankFallback: 'rerank_timeout', rejectedReasons: { weak: 2 },
  });
  const inject = () => JSON.stringify(components.get('InjectTab')({ features }));
  assert.match(inject(), /L2/);
  assert.match(inject(), /--mem-warn/);
  assert.doesNotMatch(inject(), /12345678|embed_timeout|rerank_timeout|weak:2/);
  features.session.debug = true;
  assert.match(inject(), /req:12345678.*embed_timeout.*rerank_timeout.*weak:2/);
  assert.doesNotMatch(inject(), /private-tail/);
});

test('dsh-auto-recall: protectedIds stays open without optional continuity/bridge plugins and fails closed if bridge requires continuity', async () => {
  const { protectedIds, currentTurnRestricted } = await importFile(
    path.join(AUTO_RECALL_DIR, 'lib', 'group-turn.js'),
  );
  const standaloneCtx = { get: () => undefined };
  assert.equal(protectedIds(standaloneCtx, 'sess-1', 0), undefined);
  assert.equal(currentTurnRestricted(standaloneCtx, 'sess-1', { turnId: 'u1', generation: 0 }), false);

  const bridgeWithoutContinuity = {
    get: (k) => (k === 'dshQqBridge' ? { admitGroupResumeTurn: () => null } : undefined),
  };
  assert.equal(protectedIds(bridgeWithoutContinuity, 'sess-1', 0), null);
  assert.equal(currentTurnRestricted(bridgeWithoutContinuity, 'sess-1', { turnId: 'u1', generation: 0 }), true);

  const brokenContinuity = { get: (k) => (k === 'dshContinuity' ? {} : undefined) };
  assert.equal(protectedIds(brokenContinuity, 'sess-1', 0), null);
});

test('dsh-auto-recall: evidence Phase 1 calibration (#11/#12-P1/#14)', async () => {
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));

  // #12-P1: hardcoded 8-pair bilingual dictionary is removed; low-score bilingual pair no longer passes.
  assert.equal(
    evidence.corroborates(
      'The canvas rendering configuration uses 2048 pixels.',
      '画布像素渲染配置',
      { rr: 0.4, cos: 0.4 },
      'Specs > Canvas',
    ),
    false,
  );

  // #12-P1: zero-dictionary cross-lingual neural rescue (P35/P36 empirical regime: rr 0.90, cos 0.64, raw_cos 0.65).
  const crossItem = {
    id: 'chunk:p35',
    mem_id: 53,
    subject: 'Glaze Notes',
    heading_full: 'Studio > Glaze Notes',
    text: 'Preferred glaze finish is matte celadon blue with subtle stoneware speckles.',
    parts: {
      c1: true,
      rr: 0.90,
      cos: 0.64,
      raw_cos: 0.65,
      fts: 0.0,
      digit_conflict: false,
      rr_evidence: {
        best: 0.90,
        pool_size: 8,
        best_other_source: 0.45,
        has_pending_correction: false,
        margin: 5.5,
        margin_over_other_source: 5.0,
      },
    },
    routes: ['vector'],
    zone: 'daily',
    privacy: 'normal',
    retrieval_rank: 1,
  };
  const crossQuery = '我们之前定的陶艺釉色偏好是什么';
  assert.equal(evidence.corroborates(crossItem.text, crossQuery, crossItem.parts, crossItem.heading_full), true);
  const crossGraded = evidence.gradeRecallItems([crossItem], crossQuery, crossQuery, { intent: 2 });
  assert.equal(crossGraded.items.length, 1);
  assert.equal(crossGraded.items[0].tier, 'A');
  assert.equal(crossGraded.items[0].rrFastPass, true);

  // Rejects unmatched ASCII entity in query (never tier A/B; rejected outright at intent < 3).
  const unmatchedQuery = 'Krakatoa 的陶艺釉色偏好是什么';
  assert.equal(evidence.hasUnmatchedAsciiEntity(unmatchedQuery, crossItem.text, crossItem.heading_full), true);
  assert.equal(evidence.corroborates(crossItem.text, unmatchedQuery, crossItem.parts, crossItem.heading_full), false);
  const unmatchedGraded = evidence.gradeRecallItems([crossItem], unmatchedQuery, unmatchedQuery, { intent: 2 });
  assert.equal(unmatchedGraded.items.length, 0);
  const unmatchedHighIntent = evidence.gradeRecallItems([crossItem], unmatchedQuery, unmatchedQuery, { intent: 3 });
  assert.ok(unmatchedHighIntent.items.every((it) => it.tier === 'C' && !it.rrFastPass));

  // Rejects digit_conflict, overview heading, and low raw_cos / contextual inflation in the cross-lingual band.
  assert.equal(
    evidence.corroborates(crossItem.text, crossQuery, { ...crossItem.parts, digit_conflict: true }, crossItem.heading_full),
    false,
  );
  assert.equal(
    evidence.corroborates(crossItem.text, crossQuery, crossItem.parts, 'Studio > Overview'),
    false,
  );
  assert.equal(
    evidence.corroborates(crossItem.text, crossQuery, { ...crossItem.parts, cos: 0.65, raw_cos: 0.50 }, crossItem.heading_full),
    false,
  );
  // Preserves legacy cold-archive fallback (rr >= 0.72 && cos >= 0.68) when raw_cos is absent.
  assert.equal(
    evidence.corroborates(crossItem.text, crossQuery, { rr: 0.75, cos: 0.70 }, crossItem.heading_full),
    true,
  );

  // #14: asymmetric host actor_mismatch veto (blocks auto-recall, permits activeLookup).
  const mismatchItem = {
    ...crossItem,
    id: 'chunk:actor-mismatch',
    parts: { ...crossItem.parts, actor_mismatch: true },
  };
  const autoActor = evidence.gradeRecallItems([mismatchItem], crossQuery, crossQuery, { intent: 3 });
  assert.equal(autoActor.items.length, 0);
  assert.equal(autoActor.rejectedReasons.actor_mismatch, 1);
  const activeActor = evidence.gradeRecallItems([mismatchItem], crossQuery, crossQuery, { intent: 3, activeLookup: true });
  assert.equal(activeActor.items.length, 1);

  // #11: conformal floor on verifiedLiteral rejects negative-margin lexical trap (N27, margin = -3.6).
  const literalBase = {
    id: 'chunk:n27',
    mem_id: 27,
    subject: 'Config',
    text: 'Set port=8080 for the staging proxy listener.',
    fts_rank: 1,
    retrieval_rank: 1,
    routes: ['fts'],
    zone: 'work',
    privacy: 'normal',
    parts: {
      c1: true,
      literal: true,
      rr: 0.22,
      cos: 0.35,
      fts: 0.75,
      rr_evidence: { best: 0.22, best_other_source: 0.30, margin: -3.6 },
    },
  };
  const trapGraded = evidence.gradeRecallItems([literalBase], 'port=8080 怎么配', 'port=8080 怎么配', { intent: 3 });
  assert.equal(trapGraded.items.length, 0);
  const trueLit = {
    ...literalBase,
    parts: { ...literalBase.parts, rr_evidence: { ...literalBase.parts.rr_evidence, margin: 4.1 } },
  };
  const litGraded = evidence.gradeRecallItems([trueLit], 'port=8080 怎么配', 'port=8080 怎么配', { intent: 3 });
  assert.equal(litGraded.items.length, 1);
  assert.equal(litGraded.items[0].tier, 'A');

  // #11: raw logit de-compression admits sigmoid-saturated candidate with margin_over_other_source >= 1.2.
  const saturated = {
    ...crossItem,
    id: 'chunk:saturated',
    parts: {
      ...crossItem.parts,
      rr: 0.95,
      rr_evidence: {
        best: 0.95,
        pool_size: 8,
        best_other_source: 0.89,
        has_pending_correction: false,
        margin: 6.2,
        margin_over_other_source: 1.5,
      },
    },
  };
  const satGraded = evidence.gradeRecallItems([saturated], crossQuery, crossQuery, { intent: 2 });
  assert.equal(satGraded.items.length, 1);
  assert.equal(satGraded.items[0].tier, 'A');
  assert.equal(satGraded.items[0].rrFastPass, true);

  // Saturated candidate with digit_conflict must NOT pass logit de-compression.
  const satConflict = {
    ...saturated,
    parts: { ...saturated.parts, digit_conflict: true },
  };
  const satConflictGraded = evidence.gradeRecallItems([satConflict], crossQuery, crossQuery, { intent: 2 });
  assert.equal(satConflictGraded.items.length, 0);
  const satConflictHighIntent = evidence.gradeRecallItems([satConflict], crossQuery, crossQuery, { intent: 3 });
  assert.ok(satConflictHighIntent.items.every((it) => it.tier === 'C' && !it.rrFastPass));
});

test('dsh-auto-recall: search-render conditional multi-hop cap (#06-active/2A) and attribution stamps', async () => {
  const limits = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'limits.js'));
  const render = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'search-render.js'));
  const qwen = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'qwen-tokens.js'));

  assert.equal(limits.ACTIVE_RESULT_LIMIT, 5);
  assert.equal(limits.ACTIVE_RENDER_MAX_UTF8_BYTES, 1360);
  assert.equal(limits.ACTIVE_MULTI_MAX_UTF8_BYTES, 2048);
  assert.equal(limits.ACTIVE_MULTI_MAX_TOKENS, 680);

  // <= 3 items strictly stay within legacy 1360 B / 480 tok cap.
  const threeLarge = {
    status: 'found',
    requestId: 'req-3',
    evidence: [1, 2, 3].map((n) => ({
      id: `c:${n}`,
      source: `notes/doc${n}.md`,
      heading: `Section ${n}`,
      text: `Memory entry ${n}: ` + 'alpha beta gamma delta epsilon zeta '.repeat(14),
      rank: n,
      tier: 'A',
      excerpt: false,
    })),
  };
  const bounded3 = render.boundedSearch(threeLarge, true);
  assert.ok(bounded3.value.evidence.length <= 3);
  assert.ok(Buffer.byteLength(bounded3.rendered) <= 1360);
  assert.ok(qwen.estimateTokens(bounded3.rendered) <= 480);
  // Legacy items without attribution metadata remain unstamped.
  assert.ok(!/^\[[^|\]]+\|/u.test(bounded3.value.evidence[0].text));

  // 4-5 stamped items expand to conditional 2048 B / 680 tok cap, preserve stamps, and strip sensitive fields.
  const tsBase = Date.parse('2023-05-18T12:00:00Z') / 1000;
  const originals = new Map();
  const fiveEvidence = [1, 2, 3, 4, 5].map((n) => {
    const id = `multi:${n}`;
    originals.set(id, {
      id,
      observed_at: tsBase + (n - 1) * 86400,
      speaker: n % 2 === 1 ? 'Caroline' : 'Melanie',
      provenance: n % 2 === 1 ? 'd' : 'q',
      privacy: 'normal',
      zone: 'daily',
      write_actor: 'user_direct',
    });
    return {
      id,
      source: `sessions/s${n}.md`,
      heading: `Session ${n}`,
      text: `Hop ${n}: detailed factual observation about pottery studio schedule, clay kiln firing temperatures, and weekend class notes for session ${n}.`,
      rank: n,
      tier: 'A',
      excerpt: false,
      privacy: 'normal',
      zone: 'daily',
      write_actor: 'agent_auto',
    };
  });
  const fiveReply = {
    status: 'found',
    requestId: 'req-5',
    evidence: fiveEvidence,
    coldMatches: [{
      archive_id: 99,
      text: 'Archived studio receipt for stoneware clay.',
      privacy: 'normal',
      zone: 'daily',
      write_actor: 'user_direct',
    }],
  };
  const bounded5 = render.boundedSearch(fiveReply, true, { originals, zone: 'UTC' });
  assert.ok(bounded5.value.evidence.length >= 4 && bounded5.value.evidence.length <= 5);
  assert.ok(Buffer.byteLength(bounded5.rendered) > 1360);
  assert.ok(Buffer.byteLength(bounded5.rendered) <= 2048);
  assert.ok(qwen.estimateTokens(bounded5.rendered) <= 680);
  assert.ok(bounded5.value.evidence[0].text.startsWith('[23May18|Caroline|d] '));
  assert.ok(bounded5.value.evidence[1].text.startsWith('[23May19|Melanie|q] '));
  // Tier is already a JSON field and must not be duplicated in search-render stamps.
  assert.ok(!bounded5.value.evidence[0].text.startsWith('[23May18|Caroline|d|A]'));
  // Zero privacy / zone / write_actor anywhere in rendered JSON.
  assert.doesNotMatch(bounded5.rendered, /"(?:privacy|zone|write_actor)"/u);
  // Idempotent on second render pass (tool.output.render).
  assert.equal(render.renderBoundedSearchResult(bounded5.value, true), bounded5.rendered);

  // Attribution stamp survives answerWindow() / safeOmission() trimming on an oversized item.
  const longBody = Array.from(
    { length: 28 },
    (_, i) => `Sentence ${i + 1} describes Caroline painting a ceramic vase at the community studio.`,
  ).join(' ');
  const singleLong = {
    status: 'found',
    requestId: 'req-trim',
    evidence: [{
      id: 'trim:1',
      source: 'sessions/long.md',
      heading: 'Studio',
      text: longBody,
      rank: 1,
      tier: 'A',
      excerpt: false,
      privacy: 'normal',
      zone: 'daily',
      write_actor: 'user_direct',
    }],
  };
  const trimOriginals = new Map([[
    'trim:1',
    { id: 'trim:1', observed_at: tsBase, speaker: 'Caroline', provenance: 'd', text: longBody },
  ]]);
  const trimmed = render.boundedSearch(singleLong, true, {
    originals: trimOriginals,
    currentTerms: ['ceramic', 'vase'],
    zone: 'UTC',
  });
  assert.equal(trimmed.value.evidence.length, 1);
  assert.equal(trimmed.value.evidence[0].excerpt, true);
  assert.ok(trimmed.value.evidence[0].text.startsWith('[23May18|Caroline|d] '));
  assert.ok(Buffer.byteLength(trimmed.rendered) <= 1360);
  assert.ok(qwen.estimateTokens(trimmed.rendered) <= 480);
  assert.doesNotMatch(trimmed.rendered, /"(?:privacy|zone|write_actor)"/u);
});

test('dsh-auto-recall: injection-format attribution stamps, epistemic guardrail, and Qwen3 token delta (#18)', async () => {
  const fmt = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'injection-format.js'));
  const qwen = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'qwen-tokens.js'));

  const ts1 = Date.parse('2023-05-18T12:00:00Z') / 1000;
  const ts2 = Date.parse('2023-05-19T12:00:00Z') / 1000;
  const ts3 = Date.parse('2023-05-20T12:00:00Z') / 1000;
  assert.equal(fmt.formatShortDate(ts1, 'UTC'), '23May18');
  assert.equal(qwen.estimateTokens(fmt.formatShortDate(ts1, 'UTC')), 5);
  assert.equal(fmt.formatShortDate(null), '');
  assert.equal(fmt.formatShortDate(0), '');

  const legacyItems = [
    {
      id: 'c1', mem_id: 1, kind: 'fact', subject: 'Caroline', tier: 'A',
      text: 'Caroline attended a pottery workshop and made a blue mug.',
      parts: { rr: 0.91, cos: 0.80, c1: true },
    },
    {
      id: 'c2', mem_id: 2, kind: 'fact', subject: 'Melanie', tier: 'B',
      text: 'Melanie mentioned she enjoys painting landscapes on weekends.',
      parts: { rr: 0.85, cos: 0.76, c1: true },
    },
    {
      id: 'c3', mem_id: 3, kind: 'fact', subject: 'Caroline', tier: 'A',
      text: 'Caroline plans to adopt a rescue dog next month.',
      parts: { rr: 0.82, cos: 0.74, c1: true },
    },
  ];
  const stampedItems = [
    { ...legacyItems[0], observed_at: ts1, speaker: 'Caroline', provenance: 'd' },
    { ...legacyItems[1], observed_at: ts2, speaker: 'Melanie', provenance: 'q' },
    { ...legacyItems[2], observed_at: ts3, speaker: 'Caroline', provenance: 'd' },
  ];
  const plan = { query: 'Caroline pottery workshop', currentQuery: 'Caroline pottery workshop', intentScore: 3 };
  const adoptionMarkerRe = /^<!--\s*dsh-memory:(?:auto-recall|hot-fallback)\s*-->[ \t]*\r?\n\s*\S/mu;

  // Verify Qwen3 token delta <= 35 for 3 stamped items across default, explicit_recall, and task modes.
  for (const mode of [undefined, 'explicit_recall', 'task']) {
    const legacy = fmt.formatBoundedInjection(legacyItems, {
      maxTokens: 500, plan, currentQuestion: 'Caroline什么时候去的陶艺课？', conversationMode: mode,
    });
    const stamped = fmt.formatBoundedInjection(stampedItems, {
      maxTokens: 500, plan, currentQuestion: 'Caroline什么时候去的陶艺课？', conversationMode: mode,
    });
    const delta = stamped.tokens - legacy.tokens;
    assert.ok(delta <= 35, `Expected Qwen3 token delta <= 35 for mode=${String(mode)}, got ${delta}`);
    assert.ok(stamped.tokens <= 500);
    assert.equal(stamped.text.split('\n')[0], '<!-- dsh-memory:auto-recall -->');
    assert.match(stamped.text, adoptionMarkerRe);
    assert.match(stamped.text, /核日\|主\|源\|级，异主勿错归/u);
    assert.match(stamped.text, /- \[23May18\|Caroline\|d\|A\] /u);
    assert.match(stamped.text, /- \[23May19\|Melanie\|q\|B\] /u);
    assert.doesNotMatch(stamped.text, /（待确认）/u);
  }

  // S2 header uses 核日|主|源|级，异主直说 in explicit_recall / task mode.
  const s2Items = stampedItems.map((it) => ({ ...it, tier: 'B' }));
  const s2Explicit = fmt.formatBoundedInjection(s2Items, {
    maxTokens: 500, plan, currentQuestion: 'Caroline什么时候去的陶艺课？', conversationMode: 'explicit_recall',
  });
  assert.equal(s2Explicit.hintState, 'S2');
  assert.match(s2Explicit.text, /核日\|主\|源\|级，异主直说/u);

  // Casual mode and association mode omit the epistemic citation mandate.
  const casual = fmt.formatBoundedInjection(stampedItems, {
    maxTokens: 500, plan, currentQuestion: 'Caroline什么时候去的陶艺课？', conversationMode: 'casual',
  });
  assert.equal(casual.text.split('\n')[0], '<!-- dsh-memory:auto-recall -->');
  assert.match(casual.text, adoptionMarkerRe);
  assert.doesNotMatch(casual.text, /核日\|主\|源\|级|异主勿错归|异主直说/u);

  const assoc = fmt.formatBoundedInjection([stampedItems[0]], {
    maxTokens: 500, plan, currentQuestion: '刚路过陶艺店', conversationMode: 'explicit_recall', association: true,
  });
  assert.doesNotMatch(assoc.text, /核日\|主\|源\|级|异主勿错归|异主直说/u);

  // Hot-fallback preserves line-1 hot-fallback marker matching adoption.js regex.
  const fb = fmt.formatBoundedInjection(stampedItems, {
    maxTokens: 1200, plan, currentQuestion: 'Caroline什么时候去的陶艺课？', fallback: true,
  });
  assert.equal(fb.text.split('\n')[0], '<!-- dsh-memory:hot-fallback -->');
  assert.match(fb.text, adoptionMarkerRe);
  assert.ok(fb.tokens <= 1200);

  // P0-1 regression: single-user stamped memory retains subject alongside stamp, and non-priority correction retains [纠错].
  const singleUserPlan = {
    query: '主服务器 Redis 端口',
    currentQuery: '主服务器 Redis 端口',
    intentScore: 3,
  };
  const singleUser = fmt.formatBoundedInjection([
    {
      id: 'u-redis', mem_id: 201, kind: 'fact',
      subject: '主服务器 Redis 端口', text: '改为 16379',
      observed_at: ts1, speaker: 'user', provenance: 'd', tier: 'A',
      parts: { rr: 0.92, cos: 0.85, c1: true },
    },
  ], {
    maxTokens: 500, plan: singleUserPlan, currentQuestion: '主服务器 Redis 端口是多少？',
  });
  assert.match(singleUser.text, /- \[23May18\|user\|d\|A\] 主服务器 Redis 端口：改为 16379/u);

  const nonPriCorr = fmt.formatBoundedInjection([
    {
      id: 'u-corr-b', mem_id: 202, kind: 'correction',
      subject: '主服务器 Redis 端口', text: '测试环境端口改为 26379',
      observed_at: ts2, speaker: 'user', provenance: 'd', tier: 'B',
      parts: { rr: 0.80, cos: 0.50, c1: true },
    },
  ], {
    maxTokens: 500, plan: singleUserPlan, currentQuestion: '主服务器 Redis 端口是多少？',
  });
  assert.match(nonPriCorr.text, /- \[23May19\|user\|d\|B\] \[纠错\] 主服务器 Redis 端口：测试环境端口改为 26379/u);

  // Priority correction keeps 【纠错优先】 without duplicating [纠错].
  const priCorr = fmt.formatBoundedInjection([
    {
      id: 'u-corr-a', mem_id: 203, kind: 'correction',
      subject: '主服务器 Redis 端口', text: '生产环境端口改为 16379',
      observed_at: ts3, speaker: 'user', provenance: 'd', tier: 'A',
      parts: { rr: 0.94, cos: 0.85, c1: true },
    },
  ], {
    maxTokens: 500, plan: singleUserPlan, currentQuestion: '主服务器 Redis 端口是多少？', evidenceGated: true,
  });
  assert.match(priCorr.text, /【纠错优先 · 冲突时以本条为准】 - \[23May20\|user\|d\|A\] 主服务器 Redis 端口：生产环境端口改为 16379/u);
  assert.doesNotMatch(priCorr.text, /\[纠错\]/u);
});

test('dsh-auto-recall: evidence Phase 2A Cat 5 precision guard (#17)', async () => {
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));

  const baseItem = {
    id: 'chunk:cat5',
    mem_id: 301,
    subject: 'Melanie',
    heading: 'Session 4',
    text: 'Melanie went hiking with friends near the river last Sunday.',
    retrieval_rank: 1,
    routes: ['vector', 'fts'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.70,
      cos: 0.62,
      fts: 0.40,
      rr_evidence: { best: 0.70, best_other_source: 0.65, pool_size: 8 },
    },
  };

  // (a1) veto_dominated === true rejects outright (both top-level rr_evidence and parts.rr_evidence).
  const vetoTop = evidence.gradeRecallItems(
    [{ ...baseItem, rr_evidence: { ...baseItem.parts.rr_evidence, veto_dominated: true } }],
    'What instruments does Melanie play?',
    'What instruments does Melanie play?',
    { intent: 3 },
  );
  assert.equal(vetoTop.items.length, 0);
  assert.equal(vetoTop.rejectedReasons.veto_dominated, 1);

  const vetoParts = evidence.gradeRecallItems(
    [{
      ...baseItem,
      text: 'Melanie plays acoustic guitar and violin.',
      parts: { ...baseItem.parts, rr: 0.92, rr_evidence: { best: 0.92, best_other_source: 0.30, veto_dominated: true } },
    }],
    'What instruments does Melanie play?',
    'What instruments does Melanie play?',
    { intent: 3 },
  );
  assert.equal(vetoParts.items.length, 0);
  assert.equal(vetoParts.rejectedReasons.veto_dominated, 1);

  // (a2) Tier C suppression when vetoed_best_rr >= 0.50 or predicate_cov < 0.45.
  const tierCCand = {
    id: 'chunk:tier-c',
    mem_id: 302,
    subject: 'Weekend Notes',
    heading: 'Session 2',
    text: 'Spent the afternoon rearranging books on the shelf.',
    retrieval_rank: 1,
    routes: ['vector'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.52,
      cos: 0.50,
      fts: 0.0,
      rr_evidence: { best: 0.52, best_other_source: 0.48, pool_size: 6 },
    },
  };
  const tierCQuery = 'What instrument does Melanie play?';
  // Baseline without vetoed_best_rr / predicate_cov admits Tier C at intent >= 3.
  const baselineC = evidence.gradeRecallItems([tierCCand], tierCQuery, tierCQuery, { intent: 3 });
  assert.equal(baselineC.items.length, 1);
  assert.equal(baselineC.items[0].tier, 'C');

  // Suppressed at vetoed_best_rr === 0.50; still allowed at 0.49.
  const blockedVetoRr = evidence.gradeRecallItems(
    [{ ...tierCCand, rr_evidence: { ...tierCCand.parts.rr_evidence, vetoed_best_rr: 0.50 } }],
    tierCQuery,
    tierCQuery,
    { intent: 3 },
  );
  assert.equal(blockedVetoRr.items.length, 0);
  const allowedVetoRr = evidence.gradeRecallItems(
    [{ ...tierCCand, rr_evidence: { ...tierCCand.parts.rr_evidence, vetoed_best_rr: 0.49 } }],
    tierCQuery,
    tierCQuery,
    { intent: 3 },
  );
  assert.equal(allowedVetoRr.items.length, 1);
  assert.equal(allowedVetoRr.items[0].tier, 'C');

  // Suppressed at predicate_cov < 0.45; still allowed at 0.45.
  const blockedPred = evidence.gradeRecallItems(
    [{ ...tierCCand, rr_evidence: { ...tierCCand.parts.rr_evidence, predicate_cov: 0.44 } }],
    tierCQuery,
    tierCQuery,
    { intent: 3 },
  );
  assert.equal(blockedPred.items.length, 0);
  const allowedPred = evidence.gradeRecallItems(
    [{ ...tierCCand, rr_evidence: { ...tierCCand.parts.rr_evidence, predicate_cov: 0.45 } }],
    tierCQuery,
    tierCQuery,
    { intent: 3 },
  );
  assert.equal(allowedPred.items.length, 1);
  assert.equal(allowedPred.items[0].tier, 'C');

  // (a3) Actor-stripped topic prevents queried actor name alone from satisfying topic.
  const actorQuery = 'What instruments does Melanie play?';
  // Without queried_actors (legacy), "melanie" satisfies topic and admits Tier A.
  const legacyActor = evidence.gradeRecallItems([baseItem], actorQuery, actorQuery, { intent: 3 });
  assert.equal(legacyActor.items.length, 1);
  assert.equal(legacyActor.items[0].tier, 'A');

  // With queried_actors: ['Melanie'] and predicate_cov: 0, unrelated Melanie turn is rejected.
  const strippedActor = evidence.gradeRecallItems(
    [{
      ...baseItem,
      rr_evidence: { ...baseItem.parts.rr_evidence, queried_actors: ['Melanie'], predicate_cov: 0.0 },
    }],
    actorQuery,
    actorQuery,
    { intent: 3 },
  );
  assert.equal(strippedActor.items.length, 0);

  // Same queried_actors still admits when an actual predicate term ("instruments") matches.
  const predicateMatch = evidence.gradeRecallItems(
    [{
      ...baseItem,
      text: 'Melanie plays several instruments including violin and piano.',
      rr_evidence: { ...baseItem.parts.rr_evidence, queried_actors: ['Melanie'], predicate_cov: 1.0 },
    }],
    actorQuery,
    actorQuery,
    { intent: 3 },
  );
  assert.equal(predicateMatch.items.length, 1);
  assert.equal(predicateMatch.items[0].tier, 'A');

  // Chinese queried_actors also excluded from Han bigram pairSupport & topic.
  const zhActorQuery = '小明最喜欢什么乐器？';
  const zhUnrelated = {
    ...baseItem,
    id: 'chunk:zh-actor',
    subject: '小明',
    text: '小明周末去公园散步拍照了。',
    parts: {
      c1: true,
      rr: 0.68,
      cos: 0.56,
      fts: 0.40,
      rr_evidence: { best: 0.68, best_other_source: 0.62, queried_actors: ['小明'], predicate_cov: 0.0 },
    },
  };
  assert.equal(evidence.gradeRecallItems([zhUnrelated], zhActorQuery, zhActorQuery, { intent: 3 }).items.length, 0);
});

test('dsh-auto-recall: injection-format Phase 2A TZ parity, chronological S1, spare context, and liveliness guardrail (#18)', async () => {
  const fmt = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'injection-format.js'));
  const render = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'search-render.js'));

  // (b1) TZ parity between injection-format and search-render across midnight boundary.
  const tsBoundary = Date.parse('2023-05-18T22:30:00Z') / 1000; // 23May18 in UTC, 23May19 in Asia/Shanghai
  const tzItem = {
    id: 'tz:1', mem_id: 401, kind: 'fact', subject: 'Pottery', tier: 'A',
    text: 'Caroline fired a celadon bowl in the studio kiln.',
    observed_at: tsBoundary, speaker: 'Caroline', provenance: 'd',
    parts: { rr: 0.90, cos: 0.82, c1: true },
  };
  const tzPlan = { query: 'celadon bowl', currentQuery: 'celadon bowl', intentScore: 3 };
  const injUtc = fmt.formatBoundedInjection([tzItem], { maxTokens: 500, plan: tzPlan, currentQuestion: 'celadon bowl?', zone: 'UTC' });
  const injSh = fmt.formatBoundedInjection([tzItem], { maxTokens: 500, plan: tzPlan, currentQuestion: 'celadon bowl?', zone: 'Asia/Shanghai' });
  const searchUtc = render.boundedSearch({
    status: 'found',
    evidence: [{ id: 'tz:1', text: tzItem.text, rank: 1, tier: 'A', excerpt: false }],
  }, true, { originals: new Map([['tz:1', tzItem]]), zone: 'UTC' });
  assert.match(injUtc.text, /\[23May18\|Caroline\|d\|A\]/u);
  assert.match(injSh.text, /\[23May19\|Caroline\|d\|A\]/u);
  assert.ok(searchUtc.value.evidence[0].text.startsWith('[23May18|Caroline|d] '));

  // (b2) Two-phase chronological rendering preserves Phase 1 S1 hintState and pins priority / [纠错] first.
  const tsMay10 = Date.parse('2023-05-10T12:00:00Z') / 1000;
  const tsMay12 = Date.parse('2023-05-12T12:00:00Z') / 1000;
  const tsMay25 = Date.parse('2023-05-25T12:00:00Z') / 1000;
  const tsMay28 = Date.parse('2023-05-28T12:00:00Z') / 1000;
  const chronoItems = [
    {
      id: 'ch:new-a', mem_id: 410, kind: 'fact', subject: 'Studio', tier: 'A', retrieval_rank: 1,
      text: 'Caroline moved her ceramics wheel to the new east studio.',
      observed_at: tsMay25, speaker: 'Caroline', provenance: 'd',
      parts: { rr: 0.93, cos: 0.85, c1: true },
    },
    {
      id: 'ch:old-b', mem_id: 411, kind: 'fact', subject: 'Studio', tier: 'B', retrieval_rank: 2,
      text: 'Caroline started testing ceramics wheel motors in the garage.',
      observed_at: tsMay10, speaker: 'Caroline', provenance: 'd',
      superseded_by: 410,
      parts: { rr: 0.72, cos: 0.70, c1: true },
    },
    {
      id: 'ch:mid-b', mem_id: 412, kind: 'fact', subject: 'Studio', tier: 'B', retrieval_rank: 3,
      text: 'Caroline ordered stoneware clay for her ceramics wheel.',
      observed_at: tsMay12, speaker: 'Caroline', provenance: 'd',
      parts: { rr: 0.68, cos: 0.66, c1: true },
    },
  ];
  const chronoPlan = { query: 'Caroline ceramics wheel', currentQuery: 'Caroline ceramics wheel', intentScore: 3 };
  const chronoRes = fmt.formatBoundedInjection(chronoItems, {
    maxTokens: 600, plan: chronoPlan, currentQuestion: 'Where is Caroline ceramics wheel?', zone: 'UTC',
  });
  // Top relevance item is Tier A answering current turn -> MUST remain S1 even though it renders 3rd chronologically!
  assert.equal(chronoRes.hintState, 'S1');
  const idxMay10 = chronoRes.text.indexOf('23May10');
  const idxMay12 = chronoRes.text.indexOf('23May12');
  const idxMay25 = chronoRes.text.indexOf('23May25');
  assert.ok(idxMay10 > 0 && idxMay12 > idxMay10 && idxMay25 > idxMay12, `Expected May10 < May12 < May25 in:\n${chronoRes.text}`);
  // Supersession marker [旧→#410] emitted on superseded item.
  assert.match(chronoRes.text, /\[旧→#410\]/u);

  // Pinned priority correction stays ahead of older facts even when correction timestamp is newest.
  const withCorr = fmt.formatBoundedInjection([
    ...chronoItems,
    {
      id: 'ch:corr', mem_id: 413, kind: 'correction', subject: 'Studio', tier: 'A', retrieval_rank: 1,
      text: 'Actually Caroline moved her ceramics wheel to the west studio.',
      observed_at: tsMay28, speaker: 'Caroline', provenance: 'd',
      parts: { rr: 0.95, cos: 0.88, c1: true },
    },
  ], {
    maxTokens: 700, plan: chronoPlan, currentQuestion: 'Where is Caroline ceramics wheel?', evidenceGated: true, zone: 'UTC',
  });
  assert.ok(withCorr.text.indexOf('23May28') < withCorr.text.indexOf('23May10'));

  // (b3) Spare-budget context pass: prev_turn (without lexical overlap), clipped [Photo:...], and resolved_dates.
  const longWithPhoto = 'Caroline finished glazing the tall celadon tea bowl at the studio. '
    + 'She described the kiln firing curve in detail across several hours of careful temperature checks. '.repeat(7)
    + '[Photo: handmade celadon tea bowl on oak table]';
  const spareItem = {
    id: 'sp:1', mem_id: 420, kind: 'fact', subject: 'Kiln', tier: 'A',
    text: longWithPhoto,
    observed_at: tsMay10, speaker: 'Caroline', provenance: 'd',
    resolved_dates: ['2023-05-07'],
    sibling_context: [{
      role: 'prev',
      speaker: 'Melanie',
      text: 'Hey by the way, what did you end up firing in that big kiln yesterday afternoon?',
    }],
    parts: { rr: 0.92, cos: 0.84, c1: true },
  };
  const sparePlan = { query: 'celadon tea bowl', currentQuery: 'celadon tea bowl', intentScore: 3 };
  const spareRes = fmt.formatBoundedInjection([spareItem], {
    maxTokens: 500, compact: false, plan: sparePlan, currentQuestion: 'What did Caroline glaze?', zone: 'UTC',
  });
  assert.equal(spareRes.includedItems.length, 1);
  assert.equal(spareRes.includedItems[0].excerpt, true);
  assert.match(spareRes.text, /\[≈23May7\]/u);
  assert.match(spareRes.text, /\[Photo: handmade celadon tea bowl on oak table\]/u);
  assert.match(spareRes.text, /\n  ‹Melanie: /u);
  const prevLine = spareRes.text.split('\n').find((l) => l.startsWith('  ‹Melanie: '));
  assert.ok(prevLine && [...prevLine.slice('  ‹Melanie: '.length)].length <= 64);

  // Also supports top-level item.prev_turn without currentTerms lexical overlap and bitemporal anchor dicts.
  const prevTurnRes = fmt.formatBoundedInjection([{
    ...spareItem,
    sibling_context: undefined,
    resolved_dates: [{ anchor: '2023-05-07', start: '2023-05-07', end: '2023-05-07', relative: true }],
    text: 'Caroline finished glazing the celadon tea bowl.',
    prev_turn: { speaker: 'Melanie', text: 'Did you bring anything back from the kiln yesterday?' },
  }], { maxTokens: 500, plan: sparePlan, currentQuestion: 'What did Caroline glaze?', zone: 'UTC' });
  assert.match(prevTurnRes.text, /\[≈23May7\]/u);
  assert.match(prevTurnRes.text, /\n  ‹Melanie: Did you bring anything back from the kiln yesterday\?/u);

  // Tight budget: primary evidence survives with ZERO eviction while spare prev_turn / [≈date] are dropped cleanly.
  const zhPrimaryA = {
    id: 'sp:tight-a', mem_id: 421, kind: 'fact', subject: '窑炉记录', tier: 'A',
    text: '青瓷茶碗烧制十二小时出窑。',
    observed_at: tsMay10, speaker: 'Caroline', provenance: 'd',
    resolved_dates: ['2023-05-07'],
    prev_turn: { speaker: 'Melanie', text: '昨天那批青瓷茶碗最后烧得怎么样，有没有开片或者色差？' },
    parts: { rr: 0.92, cos: 0.84, c1: true },
  };
  const zhPrimaryB = {
    id: 'sp:tight-b', mem_id: 422, kind: 'fact', subject: '釉料配方', tier: 'A',
    text: '青瓷茶碗采用龙泉粉青釉配方。',
    observed_at: tsMay12, speaker: 'Caroline', provenance: 'd',
    resolved_dates: ['2023-05-11'],
    prev_turn: { speaker: 'Melanie', text: '你这次用的是哪一种青瓷釉料配方呀？' },
    parts: { rr: 0.88, cos: 0.80, c1: true },
  };
  const zhTightPlan = { query: '青瓷茶碗', currentQuery: '青瓷茶碗', intentScore: 3 };
  const basePair = [
    { ...zhPrimaryA, resolved_dates: undefined, prev_turn: undefined },
    { ...zhPrimaryB, resolved_dates: undefined, prev_turn: undefined },
  ];
  const primaryOnly = fmt.formatBoundedInjection(basePair, {
    maxTokens: 500, plan: zhTightPlan, currentQuestion: '青瓷茶碗记录？', zone: 'UTC',
  });
  const fullSpare = fmt.formatBoundedInjection([zhPrimaryA, zhPrimaryB], {
    maxTokens: 500, plan: zhTightPlan, currentQuestion: '青瓷茶碗记录？', zone: 'UTC',
  });
  assert.equal(primaryOnly.includedItems.length, 2);
  assert.ok(fullSpare.tokens > primaryOnly.tokens + 20);
  // Find the smallest maxTokens where both primary items fit un-excerpted; verify zero primary eviction and spare prev_turn omission.
  let tightBudget = primaryOnly.tokens;
  while (tightBudget < fullSpare.tokens) {
    const probe = fmt.formatBoundedInjection(basePair, {
      maxTokens: tightBudget, plan: zhTightPlan, currentQuestion: '青瓷茶碗记录？', zone: 'UTC',
    });
    if (probe.includedItems.length === 2 && probe.includedItems.every((it) => !it.excerpt)) break;
    tightBudget += 1;
  }
  const tightRes = fmt.formatBoundedInjection([zhPrimaryA, zhPrimaryB], {
    maxTokens: tightBudget, plan: zhTightPlan, currentQuestion: '青瓷茶碗记录？', zone: 'UTC',
  });
  assert.equal(tightRes.includedItems.length, 2);
  assert.ok(tightRes.tokens <= tightBudget);
  assert.doesNotMatch(tightRes.text, /\n  ‹Melanie:/u);

  // (b4) Opt-in lang:'en' BPE delta <= 35 tok AND default Chinese auto headers free of robotic exam directives.
  const legacy3 = [
    { id: 'e1', mem_id: 1, kind: 'fact', subject: 'Caroline', tier: 'A', text: 'Caroline attended a pottery workshop and made a blue mug.', parts: { rr: 0.91, cos: 0.80, c1: true } },
    { id: 'e2', mem_id: 2, kind: 'fact', subject: 'Melanie', tier: 'B', text: 'Melanie mentioned she enjoys painting landscapes on weekends.', parts: { rr: 0.85, cos: 0.76, c1: true } },
    { id: 'e3', mem_id: 3, kind: 'fact', subject: 'Caroline', tier: 'A', text: 'Caroline plans to adopt a rescue dog next month.', parts: { rr: 0.82, cos: 0.74, c1: true } },
  ];
  const stamped3 = [
    { ...legacy3[0], observed_at: tsMay10, speaker: 'Caroline', provenance: 'd' },
    { ...legacy3[1], observed_at: tsMay12, speaker: 'Melanie', provenance: 'q' },
    { ...legacy3[2], observed_at: tsMay25, speaker: 'Caroline', provenance: 'd' },
  ];
  const enPlan = { query: 'Caroline pottery workshop', currentQuery: 'Caroline pottery workshop', intentScore: 3 };
  for (const mode of [undefined, 'explicit_recall', 'task']) {
    const leg = fmt.formatBoundedInjection(legacy3, { maxTokens: 500, plan: enPlan, currentQuestion: 'When did Caroline go to pottery class?', conversationMode: mode, zone: 'UTC' });
    const en = fmt.formatBoundedInjection(stamped3, { maxTokens: 500, plan: enPlan, currentQuestion: 'When did Caroline go to pottery class?', conversationMode: mode, zone: 'UTC', lang: 'en' });
    const delta = en.tokens - leg.tokens;
    assert.ok(delta <= 35, `Expected lang:'en' Qwen3 BPE delta <= 35 for mode=${String(mode)}, got ${delta}`);
    assert.match(en.text, /Memory: oldest first; dates from row; h\/q\/i not fact; wrong speaker or omitted unverified; list all\./u);

    // Default Chinese auto header MUST remain free of robotic exam/legal directives.
    const zh = fmt.formatBoundedInjection(stamped3, { maxTokens: 500, plan: enPlan, currentQuestion: 'Caroline什么时候去的陶艺课？', conversationMode: mode, zone: 'UTC' });
    assert.doesNotMatch(zh.text, /多问全列|异主未提直说未核实|逐项枚举|未核实/u);
  }
});

test('dsh-auto-recall: search-render Phase 2A EN protectedText, chronological survivingIds, sup, and zero-eviction note (#18)', async () => {
  const render = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'search-render.js'));

  const tsMay10 = Date.parse('2023-05-10T12:00:00Z') / 1000;
  const tsMay25 = Date.parse('2023-05-25T12:00:00Z') / 1000;
  const tsMay28 = Date.parse('2023-05-28T12:00:00Z') / 1000;

  // (c1) English negation ("did not" / "didn't") and "[Photo:" block unsafe omission trimming.
  const filler = Array.from({ length: 24 }, (_, i) => `Detail sentence ${i + 1} talks about ceramic clay texture in the studio.`).join(' ');
  const negatedLong = `Caroline did not buy a kiln for her garage. ${filler} She likes pottery.`;
  const contractionLong = `Caroline didn't attend the museum gala. ${filler} She likes pottery.`;
  const photoLong = `Caroline likes pottery at the studio. ${filler} [Photo: blue glazed stoneware mug]`;
  const cleanFallback = 'Caroline likes pottery and paints vases on weekends.';

  const negResult = render.boundedSearch({
    status: 'found',
    requestId: 'req-neg',
    evidence: [
      { id: 'neg:1', text: negatedLong, rank: 1, tier: 'A', excerpt: false },
      { id: 'neg:2', text: contractionLong, rank: 2, tier: 'A', excerpt: false },
      { id: 'photo:3', text: photoLong, rank: 3, tier: 'A', excerpt: false },
      { id: 'clean:4', text: cleanFallback, rank: 4, tier: 'A', excerpt: false },
    ],
  }, true, { currentTerms: ['pottery'] });
  assert.deepEqual(negResult.survivingIds, ['clean:4']);
  assert.equal(negResult.value.evidence[0].id, 'clean:4');

  // Word-boundary safety: words containing "not"/"no"/"but" substrings ("noticed", "piano", "button") still trim cleanly.
  const benignLong = Array.from(
    { length: 28 },
    (_, i) => `Entry ${i + 1}: Caroline noticed a vintage piano near a brass button at the pottery studio.`,
  ).join(' ');
  const benignTrimmed = render.boundedSearch({
    status: 'found',
    requestId: 'req-benign',
    evidence: [{ id: 'benign:1', text: benignLong, rank: 1, tier: 'A', excerpt: false }],
  }, true, { currentTerms: ['pottery', 'studio'] });
  assert.deepEqual(benignTrimmed.survivingIds, ['benign:1']);
  assert.equal(benignTrimmed.value.evidence[0].excerpt, true);

  // (c2) Chronological sorting (pinned [纠错] first), sup field, survivingIds alignment, and idempotence.
  const originals = new Map([
    ['m-new', { id: 'm-new', observed_at: tsMay25, speaker: 'Caroline', provenance: 'd', kind: 'fact' }],
    ['m-old', { id: 'm-old', observed_at: tsMay10, speaker: 'Caroline', provenance: 'd', kind: 'fact', superseded_by: 99 }],
    ['m-corr', { id: 'm-corr', observed_at: tsMay28, speaker: 'Caroline', provenance: 'd', kind: 'correction' }],
  ]);
  const chronoSearch = render.boundedSearch({
    status: 'found',
    requestId: 'req-chrono',
    evidence: [
      { id: 'm-new', text: 'Caroline moved her wheel to east studio.', rank: 1, tier: 'A', excerpt: false },
      { id: 'm-old', text: 'Caroline kept her wheel in the garage.', rank: 2, tier: 'A', excerpt: false },
      { id: 'm-corr', text: 'Correction: Caroline moved her wheel to west studio.', rank: 3, tier: 'A', excerpt: false },
    ],
  }, true, { originals, zone: 'UTC' });
  assert.deepEqual(chronoSearch.survivingIds, ['m-corr', 'm-old', 'm-new']);
  assert.deepEqual(chronoSearch.value.evidence.map((e) => e.id), ['m-corr', 'm-old', 'm-new']);
  assert.equal(chronoSearch.value.evidence[1].sup, 99);
  assert.equal(chronoSearch.value.evidence[1].superseded_by, undefined);
  assert.equal(
    chronoSearch.value.note,
    'old→new;rel-date=row;h/q/i≠fact;wrong-speaker/omitted→unverified;list all',
  );
  // Idempotent on second render pass.
  assert.equal(render.renderBoundedSearchResult(chronoSearch.value, true), chronoSearch.rendered);

  // (c3) Tight budget omits "note" WITHOUT evicting any evidence or coldMatches item.
  const tightPad = 'ceramic studio glaze schedule notes '.repeat(10); // ~360 B per item -> 3 items ~1310 B (<1360, +90 B note > 1360)
  const tightSearch = render.boundedSearch({
    status: 'found',
    requestId: 'req-tight',
    evidence: [1, 2, 3].map((n) => ({
      id: `t:${n}`,
      text: `Row ${n}: ${tightPad}`,
      rank: n,
      tier: 'A',
      excerpt: false,
    })),
  }, false);
  assert.equal(tightSearch.value.evidence.length, 3);
  assert.equal(tightSearch.value.note, undefined);
  assert.ok(Buffer.byteLength(tightSearch.rendered) <= 1360);
  assert.ok(Buffer.byteLength(tightSearch.rendered) > 1270);

  // Empty no_match does not attach note.
  const emptySearch = render.boundedSearch({ status: 'no_match', evidence: [] }, true);
  assert.equal(emptySearch.value.note, undefined);
});

test('dsh-auto-recall: Phase 2A hotfixes (P0-3 active/paraphrase veto, P0-5 cross-turn sibling privacy, P2-5 prev_turn prefix)', async () => {
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));
  const { createPrivacy } = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'privacy.js'));
  const fmt = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'injection-format.js'));

  // (a) P0-3: activeLookup: true admits open-domain person queries even with predicate_cov=0 and queried_actors.
  const openDomainQuery = 'What happened to Caroline?';
  const activeItems = [
    {
      id: 'chunk:act-1',
      mem_id: 501,
      subject: 'Caroline',
      heading: 'Session 1',
      text: 'Caroline moved to Austin and joined an evening ceramics workshop.',
      retrieval_rank: 1,
      routes: ['vector', 'fts'],
      zone: 'daily',
      privacy: 'normal',
      parts: {
        c1: true,
        rr: 0.82,
        cos: 0.64,
        fts: 0.40,
        rr_evidence: {
          best: 0.82,
          best_other_source: 0.79,
          vetoed_count: 0,
          vetoed_best_rr: 0,
          predicate_cov: 0.0,
          queried_actors: ['Caroline'],
        },
      },
    },
    {
      id: 'chunk:act-2',
      mem_id: 502,
      subject: 'Caroline',
      heading: 'Session 2',
      text: 'Caroline adopted a golden retriever from the local shelter.',
      retrieval_rank: 2,
      routes: ['vector', 'fts'],
      zone: 'daily',
      privacy: 'normal',
      parts: {
        c1: true,
        rr: 0.79,
        cos: 0.61,
        fts: 0.35,
        rr_evidence: {
          best: 0.82,
          best_other_source: 0.79,
          vetoed_count: 0,
          vetoed_best_rr: 0,
          predicate_cov: 0.0,
          queried_actors: ['Caroline'],
        },
      },
    },
  ];
  const activeGraded = evidence.gradeRecallItems(
    activeItems,
    openDomainQuery,
    openDomainQuery,
    { intent: 3, activeLookup: true },
  );
  assert.equal(activeGraded.items.length, 2);
  assert.ok(activeGraded.items.every((it) => it.tier === 'A'));

  // activeLookup: true also bypasses veto_dominated and Tier C suppression (matching c1.py purpose="active").
  const activeVetoBypass = evidence.gradeRecallItems(
    [{
      ...activeItems[0],
      id: 'chunk:act-veto',
      parts: {
        ...activeItems[0].parts,
        rr: 0.55,
        cos: 0.52,
        rr_evidence: {
          best: 0.55,
          best_other_source: 0.50,
          veto_dominated: true,
          vetoed_count: 1,
          vetoed_best_rr: 0.75,
          predicate_cov: 0.0,
          queried_actors: ['Caroline'],
        },
      },
    }],
    openDomainQuery,
    openDomainQuery,
    { intent: 3, activeLookup: true },
  );
  assert.equal(activeVetoBypass.items.length, 1);

  // (b) P0-3: auto benign paraphrase with vetoed_count=0, rr=0.74 is ADMITTED, while adversarial conflict IS REJECTED.
  const paraQuery = '小明平时爱吃啥？';
  const benignPara = {
    id: 'chunk:para-ok',
    mem_id: 503,
    subject: '小明',
    heading: '日常',
    text: '小明最喜欢抹茶蛋糕',
    retrieval_rank: 1,
    routes: ['vector', 'fts'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.74,
      cos: 0.65,
      fts: 0.35,
      rr_evidence: {
        best: 0.74,
        best_other_source: 0.68,
        vetoed_count: 0,
        vetoed_best_rr: 0.0,
        predicate_cov: 0.0,
        queried_actors: ['小明'],
      },
    },
  };
  const paraGraded = evidence.gradeRecallItems([benignPara], paraQuery, paraQuery, { intent: 3 });
  assert.equal(paraGraded.items.length, 1);
  assert.equal(paraGraded.items[0].tier, 'A');

  // Auto corroborated positive item (vetoed_count=0, rr>=0.72, cos>=0.68) is not dropped by suppressTierC even with predicate_cov=0.
  const corroboratedTierC = {
    id: 'chunk:para-tierc',
    mem_id: 504,
    subject: '饮食偏好',
    heading: '日常',
    text: '最喜欢抹茶蛋糕和草莓慕斯。',
    retrieval_rank: 1,
    routes: ['vector'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.74,
      cos: 0.70,
      fts: 0.0,
      rr_evidence: {
        best: 0.74,
        best_other_source: 0.68,
        vetoed_count: 0,
        vetoed_best_rr: 0.0,
        predicate_cov: 0.0,
        queried_actors: ['小明'],
      },
    },
  };
  const corrTierCGraded = evidence.gradeRecallItems([corroboratedTierC], paraQuery, paraQuery, { intent: 3 });
  assert.equal(corrTierCGraded.items.length, 1);
  assert.equal(corrTierCGraded.items[0].tier, 'C');

  // Adversarial conflict (vetoed_count=1, vetoed_best_rr=0.75, rr=0.45, predicate_cov=0.0) IS REJECTED.
  const advConflict = {
    ...benignPara,
    id: 'chunk:para-adv',
    text: '小明周末去爬山拍风景照。',
    parts: {
      c1: true,
      rr: 0.45,
      cos: 0.50,
      fts: 0.35,
      rr_evidence: {
        best: 0.45,
        best_other_source: 0.40,
        vetoed_count: 1,
        vetoed_best_rr: 0.75,
        predicate_cov: 0.0,
        queried_actors: ['小明'],
      },
    },
  };
  const advGraded = evidence.gradeRecallItems([advConflict], paraQuery, paraQuery, { intent: 3 });
  assert.equal(advGraded.items.length, 0);

  // (c) P0-5: privacy.js preserves same-session same-privacy/zone cross-turn prev/next siblings while dropping boundary violations.
  const privacy = createPrivacy({
    ctx: {},
    runtimeConfig: { privateKeywords: ['secret-diary-token'] },
    isV2: () => true,
  });
  const baseRecallItem = {
    id: 'chunk:d1-2',
    mem_id: 602,
    status: 'live',
    privacy: 'normal',
    zone: 'daily',
    source: 'locomo/conv_00/s01/D1:2',
    subject: 'Caroline',
    heading: 'Session 1',
    text: 'Caroline: I painted a sunset over the lake yesterday.',
    sibling_context: [
      {
        chunk_id: 'chunk:d1-1',
        mem_id: 601,
        role: 'prev',
        speaker: 'Melanie',
        source: 'locomo/conv_00/s01/D1:1',
        privacy: 'normal',
        zone: 'daily',
        text: 'Melanie: What have you been working on in art class?',
      },
      {
        chunk_id: 'chunk:d1-priv',
        mem_id: 600,
        role: 'prev',
        speaker: 'Melanie',
        source: 'locomo/conv_00/s01/D1:0',
        privacy: 'private',
        zone: 'daily',
        text: 'Private note from another privacy level.',
      },
      {
        chunk_id: 'chunk:d1-work',
        mem_id: 603,
        role: 'prev',
        speaker: 'Melanie',
        source: 'locomo/conv_00/s01/D1:3',
        privacy: 'normal',
        zone: 'work',
        text: 'Work zone turn that must not cross into daily.',
      },
      {
        chunk_id: 'chunk:d2-1',
        mem_id: 604,
        role: 'prev',
        speaker: 'Melanie',
        source: 'locomo/conv_00/s02/D2:1',
        privacy: 'normal',
        zone: 'daily',
        text: 'Turn from a completely different session s02.',
      },
      {
        chunk_id: 'chunk:d1-cred',
        mem_id: 605,
        role: 'prev',
        speaker: 'Melanie',
        source: 'locomo/conv_00/s01/D1:4',
        privacy: 'normal',
        zone: 'daily',
        text: 'Leak token sk-live1234567890abcdef in prev turn.',
      },
      {
        chunk_id: 'chunk:intra-other-mem',
        mem_id: 601,
        source: 'locomo/conv_00/s01/D1:2',
        privacy: 'normal',
        zone: 'daily',
        text: 'Intra-chunk sibling with mismatched mem_id must remain blocked.',
      },
      {
        chunk_id: 'chunk:intra-same-mem',
        mem_id: 602,
        source: 'locomo/conv_00/s01/D1:2',
        privacy: 'normal',
        zone: 'daily',
        text: 'Intra-chunk continuation with matching mem_id and source.',
      },
    ],
  };
  const filtered = privacy.filterAllowedRecallItems([baseRecallItem], false, { suppressWork: false });
  assert.equal(filtered.length, 1);
  assert.deepEqual(
    filtered[0].sibling_context.map((s) => s.chunk_id),
    ['chunk:d1-1', 'chunk:intra-same-mem'],
  );

  // (d) P2-5: extractPrevTurn strips [D1:1] (8 May, 2023) Caroline: cleanly without duplicating speaker prefix.
  const tsMay8 = Date.parse('2023-05-08T12:00:00Z') / 1000;
  const locomoPlan = { query: 'Caroline sunset painting', currentQuery: 'Caroline sunset painting', intentScore: 3 };
  const locomoPrevExplicit = fmt.formatBoundedInjection([{
    id: 'loc:1',
    mem_id: 701,
    kind: 'fact',
    subject: 'Art',
    tier: 'A',
    text: 'Melanie asked about Caroline sunset painting.',
    observed_at: tsMay8,
    speaker: 'Melanie',
    provenance: 'd',
    sibling_context: [{
      role: 'prev',
      speaker: 'Caroline',
      text: '[D1:1] (8 May, 2023) Caroline: Hello!',
    }],
    parts: { rr: 0.90, cos: 0.82, c1: true },
  }], { maxTokens: 500, plan: locomoPlan, currentQuestion: 'What did Caroline paint?', zone: 'UTC' });
  assert.match(locomoPrevExplicit.text, /\n  ‹Caroline: Hello!/u);
  assert.doesNotMatch(locomoPrevExplicit.text, /‹Caroline:.*Caroline:/u);
  assert.doesNotMatch(locomoPrevExplicit.text, /\[D1:1\]/u);

  // Also works when raw.speaker is absent and inferred after stripping [D1:1] (8 May, 2023).
  const locomoPrevInferred = fmt.formatBoundedInjection([{
    id: 'loc:2',
    mem_id: 702,
    kind: 'fact',
    subject: 'Art',
    tier: 'A',
    text: 'Melanie asked about Caroline sunset painting.',
    observed_at: tsMay8,
    speaker: 'Melanie',
    provenance: 'd',
    sibling_context: [{
      role: 'prev',
      text: '[D1:1] (8 May, 2023) Caroline: Hello!',
    }],
    parts: { rr: 0.90, cos: 0.82, c1: true },
  }], { maxTokens: 500, plan: locomoPlan, currentQuestion: 'What did Caroline paint?', zone: 'UTC' });
  assert.match(locomoPrevInferred.text, /\n  ‹Caroline: Hello!/u);
  assert.doesNotMatch(locomoPrevInferred.text, /‹Caroline:.*Caroline:/u);
});

test('dsh-auto-recall: Wave 0 latent bug fixes and mirrored contract parity', async () => {
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));
  const { createPrivacy } = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'privacy.js'));
  const credentials = await importFile(path.join(AUTO_RECALL_DIR, 'lib', '_shared', 'credentials.js'));
  const ownerDateMod = await importFile(path.join(AUTO_RECALL_DIR, 'lib', '_shared', 'owner-date.js'));
  const markers = await importFile(path.join(AUTO_RECALL_DIR, 'lib', '_shared', 'markers.js'));
  const render = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'search-render.js'));
  const format = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'injection-format.js'));

  // 1. evidence.js actor strip: ASCII actor "Al" preserves "always"/"also" while stripping standalone "Al"/"Al's"/"Al’s".
  const actorQuery = "What does Al always also keep in Al's locker and Al’s bag?";
  const stripped = evidence.stripActorMentions(actorQuery, ['Al']);
  assert.match(stripped, /\balways\b/u);
  assert.match(stripped, /\balso\b/u);
  assert.doesNotMatch(stripped, /(?<![A-Za-z0-9_])Al(?:'s|’s)?(?![A-Za-z0-9_])/iu);
  assert.equal(evidence.stripActorMentions('小明周末去公园看展', ['小明']).trim(), '周末去公园看展');

  // Also verify gradeRecallItems with queried_actors: ['Al'] preserves non-actor words containing "al" (e.g. "always"/"also").
  const alItem = {
    id: 'chunk:al-always',
    mem_id: 801,
    subject: 'Habits',
    heading: 'Session 1',
    text: 'Al always keeps green tea and also packs almonds for hiking.',
    retrieval_rank: 1,
    routes: ['vector', 'fts'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.72,
      cos: 0.64,
      fts: 0.45,
      rr_evidence: {
        best: 0.72,
        best_other_source: 0.60,
        vetoed_count: 1,
        vetoed_best_rr: 0.55,
        queried_actors: ['Al'],
        predicate_cov: 0.60,
      },
    },
  };
  const alGraded = evidence.gradeRecallItems(
    [alItem],
    'What does Al always also bring?',
    'What does Al always also bring?',
    { intent: 3 },
  );
  assert.equal(alGraded.items.length, 1);
  assert.equal(alGraded.items[0].tier, 'A');

  // Verify topicQuery inside gradeRecallItems -> structuredSupport does not corrupt words containing the actor substring.
  const structuredBoundaryItem = {
    id: 'chunk:or-port',
    mem_id: 802,
    subject: '配电柜',
    heading_full: '机房 > 配电柜',
    text: '柜内负载占比 > 80%',
    retrieval_rank: 1,
    routes: ['vector'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.70,
      cos: 0.56,
      fts: 0.0,
      rr_evidence: {
        best: 0.70,
        best_other_source: 0.65,
        vetoed_count: 1,
        vetoed_best_rr: 0.55,
        queried_actors: ['Or'],
        predicate_cov: 0.40,
      },
    },
  };
  const structuredBoundaryGraded = evidence.gradeRecallItems(
    [structuredBoundaryItem],
    'Or 的 柜内负载 port 限值？',
    'Or 的 柜内负载 port 限值？',
    { intent: 3 },
  );
  assert.equal(structuredBoundaryGraded.items.length, 1);
  assert.equal(structuredBoundaryGraded.items[0].tier, 'A');

  // 2. privacy.js filterAllowedRecallItems drops item.zone === 'work' when exposure.suppressWork === true.
  const privacy = createPrivacy({
    ctx: {},
    runtimeConfig: { privateKeywords: [] },
    isV2: () => true,
  });
  const workAndDaily = [
    {
      id: 'chunk:work-1',
      mem_id: 810,
      status: 'live',
      privacy: 'normal',
      zone: 'work',
      source: 'work/notes/D1:1',
      text: 'Quarterly sprint release checklist.',
    },
    {
      id: 'chunk:daily-1',
      mem_id: 811,
      status: 'live',
      privacy: 'normal',
      zone: 'daily',
      source: 'daily/chat/D1:1',
      text: 'Went to the botanical garden on Sunday.',
    },
  ];
  const suppressedWork = privacy.filterAllowedRecallItems(workAndDaily, false, { suppressWork: true });
  assert.deepEqual(suppressedWork.map((it) => it.id), ['chunk:daily-1']);
  const allowedWork = privacy.filterAllowedRecallItems(workAndDaily, false, { suppressWork: false });
  assert.deepEqual(allowedWork.map((it) => it.id), ['chunk:work-1', 'chunk:daily-1']);

  // 3. credentials.js containsCredential detects Google AIza keys cleanly with boundary enforcement.
  const syntheticGoogleKey = 'AIza' + 'SyB9kLmN2pQrStUvWxYz0123456789';
  assert.equal(credentials.containsCredential(`maps key ${syntheticGoogleKey}`), true);
  assert.equal(credentials.containsCredential(`prefix${syntheticGoogleKey}`), false);
  assert.equal(credentials.containsCredential('AIzaShort123'), false);

  // 4. Byte-identical contract parity across runtime, dsh-auto-recall, and dsh-continuity.
  const runtimeContracts = path.join(REPO_ROOT, 'runtime', 'sandbox_v2', '_contracts');
  const autoRecallContracts = path.join(AUTO_RECALL_DIR, 'lib', '_contracts');
  const continuityContracts = path.join(REPO_ROOT, 'plugins', 'dsh-continuity', 'src', '_contracts');
  for (const name of ['credentials.json', 'owner-date.json', 'markers.json']) {
    const canonical = fs.readFileSync(path.join(runtimeContracts, name));
    const autoCopy = fs.readFileSync(path.join(autoRecallContracts, name));
    assert.deepEqual(autoCopy, canonical, `auto-recall contract drift: ${name}`);
    const contPath = path.join(continuityContracts, name);
    if (name !== 'markers.json' || fs.existsSync(contPath)) {
      const contCopy = fs.readFileSync(contPath);
      assert.deepEqual(contCopy, canonical, `continuity contract drift: ${name}`);
    }
  }

  // 5. owner-date.js anchorRelativeDays anchors Chinese 今日/明日/大后天 and does NOT anchor English "yesterday".
  assert.deepEqual(
    ownerDateMod.anchorRelativeDays('今日开会', '2026-06-10', 'UTC'),
    { text: '今日(06-10)开会', targetDate: '2026-06-10' },
  );
  assert.deepEqual(
    ownerDateMod.anchorRelativeDays('明日出发', '2026-06-10', 'UTC'),
    { text: '明日(06-11)出发', targetDate: '2026-06-11' },
  );
  assert.deepEqual(
    ownerDateMod.anchorRelativeDays('大后天答辩', '2026-06-10', 'UTC'),
    { text: '大后天(06-13)答辩', targetDate: '2026-06-13' },
  );
  assert.deepEqual(
    ownerDateMod.anchorRelativeDays('We met yesterday at noon.', '2026-06-10', 'UTC'),
    { text: 'We met yesterday at noon.', targetDate: null },
  );
  assert.deepEqual(
    ownerDateMod.anchorRelativeDays('今日(2026-06-10)开会', '2026-06-10', 'UTC'),
    { text: '今日(2026-06-10)开会', targetDate: '2026-06-10' },
  );

  // 6. markers.js SSOT helpers & search-render captionTag protection + zero exported /g or /y RegExps.
  assert.equal(markers.stripTurnTail('locomo/conv_00/s01/D1:2'), 'locomo/conv_00/s01');
  assert.deepEqual(
    markers.extractPhotoTags('Intro [Photo: celadon mug] and [Image: ceramic studio kiln shelf]'),
    ['[Photo: celadon mug]', '[Image: ceramic studio kiln shelf]'],
  );
  assert.deepEqual(markers.extractPhotoTags('[note: remember to buy milk]'), []);
  assert.deepEqual(markers.extractPhotoTags('[Photo: beach sunset]'), ['[Photo: beach sunset]']);
  assert.deepEqual(markers.extractPhotoTags('[photo: beach sunset]'), ['[photo: beach sunset]']);
  assert.deepEqual(markers.extractPhotoTags('[Image: mountain lake]'), ['[Image: mountain lake]']);
  assert.equal(markers.stripSpeakerPrefix('[D1:2] (8 May, 2023) Caroline: Hello!', 'Caroline'), 'Hello!');
  assert.equal(markers.stripSpeakerPrefix('[D1:2] (8 May, 2023) Caroline: Hello!'), 'Hello!');
  assert.equal(markers.stripSpeakerPrefix('(昨天) 小明: 买了咖啡', '小明'), '买了咖啡');
  assert.equal(markers.stripSpeakerPrefix('(May) Alice: Hello!', 'Alice'), 'Hello!');
  assert.equal(markers.stripSpeakerPrefix('[2023-05-08] Alice: Hello!', 'Alice'), 'Hello!');
  assert.equal(markers.stripSpeakerPrefix('(May) Alice: Hello!'), 'Hello!');
  assert.equal(markers.stripSpeakerPrefix('[2023-05-08] Alice: Hello!'), 'Hello!');
  assert.equal(markers.stripSpeakerPrefix('https://example.com/a'), 'https://example.com/a');
  const winSamplePath = 'C:/' + 'Users/test/file.txt';
  assert.equal(markers.stripSpeakerPrefix(winSamplePath), winSamplePath);
  assert.equal(markers.stripSpeakerPrefix('mailto:alice@example.com'), 'mailto:alice@example.com');
  assert.equal(markers.stripSpeakerPrefix('error:timeout happened'), 'error:timeout happened');
  assert.equal(typeof markers.photoTagPattern(), 'string');
  assert.equal(typeof markers.captionTagPattern(), 'string');
  for (const mod of [markers, evidence, render]) {
    for (const [key, val] of Object.entries(mod)) {
      if (val instanceof RegExp) {
        assert.equal(val.global, false, `Exported RegExp ${key} must not have /g`);
        assert.equal(val.sticky, false, `Exported RegExp ${key} must not have /y`);
      }
    }
  }
  const captionFiller = Array.from({ length: 24 }, (_, i) => `Detail sentence ${i + 1} talks about ceramic clay texture in the studio.`).join(' ');
  const captionRes = render.boundedSearch({
    status: 'found',
    requestId: 'req-caption',
    evidence: [
      { id: 'cap:1', text: `Caroline likes pottery at the studio. ${captionFiller} [Image: handcrafted stoneware bowl on table]`, rank: 1, tier: 'A', excerpt: false },
      { id: 'cap:2', text: 'Caroline likes pottery and paints bowls on weekends.', rank: 2, tier: 'A', excerpt: false },
    ],
  }, true, { currentTerms: ['pottery'] });
  assert.deepEqual(captionRes.survivingIds, ['cap:2']);

  // Lowercase [note: ...] is NOT treated as a protected captionTag, so trimming succeeds cleanly.
  const lowercaseNoteRes = render.boundedSearch({
    status: 'found',
    requestId: 'req-lowercase-note',
    evidence: [
      { id: 'note:1', text: `Caroline likes pottery at the studio. ${captionFiller} [note: remember to buy milk]`, rank: 1, tier: 'A', excerpt: false },
    ],
  }, true, { currentTerms: ['pottery'] });
  assert.deepEqual(lowercaseNoteRes.survivingIds, ['note:1']);
  assert.equal(lowercaseNoteRes.value.evidence[0].excerpt, true);

  // P1-4: Multi-sentence [Photo: ...] caption tags must NEVER be sliced in half by safeOmission.
  const multiSentencePhoto = `Caroline visited the studio. ${captionFiller} [Photo: a blue glazed stoneware mug. Resting on a wooden kiln shelf in morning light]`;
  const slicedPhotoRes = render.boundedSearch({
    status: 'found',
    requestId: 'req-sliced-photo',
    evidence: [
      { id: 'slice:1', text: multiSentencePhoto, rank: 1, tier: 'A', excerpt: false },
      { id: 'slice:2', text: 'Caroline likes stoneware mugs.', rank: 2, tier: 'A', excerpt: false },
    ],
  }, true, { currentTerms: ['stoneware', 'kiln'] });
  for (const ev of slicedPhotoRes.value.evidence || []) {
    if (ev.text.includes('[Photo:') || ev.text.includes('morning light]')) {
      assert.match(ev.text, /\[Photo:[^\]]+\]/u, 'Photo tag must never be truncated in half');
      assert.ok(ev.text.includes('blue glazed stoneware mug') && ev.text.includes('morning light]'));
    }
  }

  // P2-1: Chinese prev-turn speaker extraction with full-width colon & optional bracket prefix.
  const zhPrevFmt = format.formatBoundedInjection(
    [
      {
        id: 'chunk:zh-prev-1',
        mem_id: 950,
        kind: 'episode',
        subject: '植物园',
        text: '我们约好周六去植物园拍照。',
        tier: 'A',
        zone: 'daily',
        privacy: 'normal',
        observed_at: '2026-06-08T10:00:00Z',
        sibling_context: [
          { role: 'prev', text: '[D1:1] (昨天) 小明：你周末想去哪里玩？', zone: 'daily', privacy: 'normal' },
        ],
        parts: { rr: 0.90, cos: 0.82, c1: true },
      },
    ],
    {
      maxTokens: 500,
      plan: { mode: 'active', intent: 3 },
      currentQuestion: '周末植物园怎么安排的？',
      zone: 'Asia/Shanghai',
    },
  );
  assert.match(zhPrevFmt.text, /\n  ‹小明: 你周末想去哪里玩？/u);
  assert.doesNotMatch(zhPrevFmt.text, /‹小明:.*小明：/u);
});

test('dsh-auto-recall: Wave 1B active-tool {actor, offset} pagination (#15-JS) and drop_filter hint (#16-subset)', async () => {
  const activeToolMod = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'active-tool.js'));
  const { createPrivacy } = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'privacy.js'));
  const { fingerprint } = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'message.js'));
  const limits = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'limits.js'));
  const render = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'search-render.js'));
  const qwen = await importFile(path.join(AUTO_RECALL_DIR, 'lib', 'qwen-tokens.js'));

  // Zero exported /g or /y RegExp in Wave 1B modules.
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));
  for (const mod of [activeToolMod, render, evidence]) {
    for (const [key, val] of Object.entries(mod)) {
      if (val instanceof RegExp) {
        assert.equal(val.global, false, `Exported RegExp ${key} must not have /g`);
        assert.equal(val.sticky, false, `Exported RegExp ${key} must not have /y`);
      }
    }
  }

  function makeHarness(onRecall) {
    let tool = null;
    const calls = [];
    const runtimeConfig = {
      enabled: true,
      activeRecallEnabled: true,
      activeTokenBudgetEnabled: true,
      paused: false,
      privateMode: false,
      shadow: false,
      allowPrivateRecall: false,
      retrieval_profile: 'c1',
      privateKeywords: ['secret-diary-token'],
    };
    const ctx = {
      get: () => undefined,
      tools: { register(def) { tool = def; } },
    };
    const privacy = createPrivacy({ ctx, runtimeConfig, isV2: () => true });
    const counters = { privacyRevision: 1 };
    const turnRequests = new WeakMap();
    const recallByTurn = new WeakMap();
    const worker = {
      getState: () => 'READY',
      getForgetEpoch: () => 7,
      isForgetFrozen: () => false,
      call: async (method, payload) => {
        calls.push({ method, payload });
        return onRecall(payload);
      },
    };
    const sync = activeToolMod.createActiveTool({
      adoption: { stage() {} },
      ctx,
      config: {},
      runtimeConfig,
      counters,
      turnRequests,
      recallByTurn,
      getWorker: () => worker,
      isQqOrigin: () => false,
      resolveMoodExposure: privacy.resolveMoodExposure,
      matchesPrivateKeyword: privacy.matchesPrivateKeyword,
      filterAllowedRecallItems: privacy.filterAllowedRecallItems,
      containsCredential: privacy.containsCredential,
      pushTrace: () => {},
    });
    sync();
    const mkTurn = (turnId, content, autoRecall = null) => {
      const turn = { id: turnId, role: 'user', source: { kind: 'user' }, content };
      const session = {
        id: 'sess-w1b',
        replaceGeneration: 1,
        deriveMessages: () => [turn],
      };
      const fp = fingerprint(turn);
      const exposure = privacy.resolveMoodExposure(session.id, { readOnly: true });
      const recall = autoRecall
        ? {
          ...autoRecall,
          fp,
          forgetEpoch: 7,
          authVersion: exposure.authVersion,
          recallCacheKey: exposure.recallCacheKey,
        }
        : null;
      if (recall) recallByTurn.set(turn, recall);
      turnRequests.set(session, {
        turnId,
        generation: 1,
        sessionId: session.id,
        fp,
        revision: counters.privacyRevision,
        ended: false,
        streamObserved: true,
        recall,
      });
      return { session, sessionId: session.id, replaceGeneration: 1 };
    };
    return { tool, calls, mkTurn };
  }

  const mkChunk = (id, speaker, text, rr = 0.88) => ({
    id,
    mem_id: Number(id.replace(/\D/g, '')) || 1,
    status: 'live',
    privacy: 'normal',
    zone: 'daily',
    source: `sessions/${id}.md`,
    subject: speaker || 'Studio',
    heading: 'Session Notes',
    heading_full: 'Studio > Session Notes',
    speaker,
    observed_at: Date.parse('2023-05-18T12:00:00Z') / 1000,
    provenance: 'd',
    text,
    retrieval_rank: 1,
    routes: ['vector', 'fts'],
    parts: {
      c1: true,
      rr,
      cos: 0.78,
      fts: 0.60,
      rr_evidence: { best: rr, best_other_source: 0.40, pool_size: 6 },
    },
  });

  // 1. Schema check for actor (max 48 chars matching Python worker) & offset (additionalProperties: false, required: ['query']).
  const schemaHarness = makeHarness(async () => ({ recall_state: 'complete', forgetEpoch: 7, items: [] }));
  const { parameters } = schemaHarness.tool;
  const expectedActorMax = Math.min(limits.ACTIVE_FILTER_CHARS, 48);
  assert.equal(expectedActorMax, 48);
  assert.equal(parameters.additionalProperties, false);
  assert.deepEqual(parameters.required, ['query']);
  assert.equal(schemaHarness.tool.host, 'independent');
  for (const [field, limit] of Object.entries({ query: limits.ACTIVE_QUERY_CHARS, source: limits.ACTIVE_FILTER_CHARS,
    section: limits.ACTIVE_FILTER_CHARS, actor: expectedActorMax, offset: 24 })) {
    const schema = parameters.properties[field];
    assert.deepEqual(Object.keys(schema).sort(), ['description', 'type']);
    assert.equal(schema.type, field === 'offset' ? 'integer' : 'string');
    assert.ok(schema.description.includes(`${field === 'offset' ? 0 : 1}-${limit}`));
  }

  // 2. Invalid actor (incl. 49-char > 48 cap) / offset rejection -> status: 'invalid_query' (0 RPC calls).
  const invalidCases = [
    { query: 'a'.repeat(limits.ACTIVE_QUERY_CHARS + 1) },
    { query: 'pottery', source: 'a'.repeat(limits.ACTIVE_FILTER_CHARS + 1) },
    { query: 'pottery', section: 'a'.repeat(limits.ACTIVE_FILTER_CHARS + 1) },
    { query: 'pottery', actor: '' },
    { query: 'pottery', actor: '   ' },
    { query: 'pottery', actor: 42 },
    { query: 'pottery', actor: 'Caro\0line' },
    { query: 'pottery', actor: 'a'.repeat(49) },
    { query: 'pottery', offset: -1 },
    { query: 'pottery', offset: 25 },
    { query: 'pottery', offset: 1.5 },
    { query: 'pottery', offset: '5' },
    { query: 'pottery', offset: NaN },
    { query: 'pottery', offset: null },
  ];
  for (const args of invalidCases) {
    const exec = schemaHarness.mkTurn('u-invalid', 'What pottery notes exist?');
    const res = await schemaHarness.tool.execute(args, exec);
    assert.deepEqual(res, { status: 'invalid_query' }, `Expected invalid_query for ${JSON.stringify(args)}`);
  }
  assert.equal(schemaHarness.calls.length, 0);

  // 3. Privacy & credential check on actor -> status: 'blocked' (never hits worker).
  for (const badActor of ['secret-diary-token', 'sk-live1234567890abcdef']) {
    const exec = schemaHarness.mkTurn('u-priv', 'What pottery notes exist?');
    const res = await schemaHarness.tool.execute({ query: 'pottery', actor: badActor }, exec);
    assert.deepEqual(res, { status: 'blocked' });
  }
  assert.equal(schemaHarness.calls.length, 0);

  // 4. S1_CONTEXT_SUFFICIENT bypass for actor and offset > 0, plus forwarding & pagination fields.
  const s1Harness = makeHarness(async (payload) => {
    if (payload.offset === 5) {
      return {
        recall_state: 'complete',
        forgetEpoch: 7,
        has_more: true,
        next_offset: 6,
        items: [mkChunk('c:201', 'Caroline', 'Caroline threw a celadon pottery bowl in the second session.')],
      };
    }
    return {
      recall_state: 'complete',
      forgetEpoch: 7,
      has_more: true,
      next_offset: 2,
      items: [
        mkChunk('c:101', 'Caroline', 'Caroline glazes stoneware pottery mugs every Saturday.'),
        mkChunk('c:102', 'Melanie', 'Melanie visited the pottery museum in spring.'),
      ],
    };
  });
  const s1Auto = {
    hintState: 'S1',
    items: [{
      id: 'auto:1',
      tier: 'A',
      excerpt: false,
      answersCurrentTurn: true,
      text: 'Caroline pottery studio meets on Saturdays.',
    }],
  };
  const s1Exec = s1Harness.mkTurn('u-s1', 'Tell me about Caroline pottery.', s1Auto);
  // Unfiltered unpaginated hits S1_CONTEXT_SUFFICIENT.
  const blockedByS1 = await s1Harness.tool.execute({ query: 'pottery' }, s1Exec);
  assert.deepEqual(blockedByS1, { status: 'already_loaded', code: 'S1_CONTEXT_SUFFICIENT' });
  assert.equal(s1Harness.calls.length, 0);

  // Actor filter bypasses S1, forwards actor_filter (omitting offset), filters out Melanie via inScope, emits hasMore/nextOffset.
  const actorRes = await s1Harness.tool.execute({ query: 'pottery', actor: 'Caroline' }, s1Exec);
  assert.equal(actorRes.status, 'found');
  assert.equal(actorRes.evidence.length, 1);
  assert.equal(actorRes.evidence[0].id, 'c:101');
  assert.equal(actorRes.hasMore, true);
  assert.equal(actorRes.nextOffset, 2);
  assert.equal(actorRes.offset, undefined);
  assert.equal(actorRes.hint, undefined);
  assert.equal(s1Harness.calls[0].payload.actor_filter, 'Caroline');
  assert.equal(Object.hasOwn(s1Harness.calls[0].payload, 'offset'), false);

  // offset > 0 bypasses S1, uses distinct cacheKey, forwards offset (omitting actor_filter), emits offset/hasMore/nextOffset.
  const page2Res = await s1Harness.tool.execute({ query: 'pottery', offset: 5 }, s1Exec);
  assert.equal(page2Res.status, 'found');
  assert.equal(page2Res.evidence.length, 1);
  assert.equal(page2Res.evidence[0].id, 'c:201');
  assert.equal(page2Res.hasMore, true);
  assert.equal(page2Res.nextOffset, 6);
  assert.equal(page2Res.offset, 5);
  assert.equal(s1Harness.calls[1].payload.offset, 5);
  assert.equal(Object.hasOwn(s1Harness.calls[1].payload, 'actor_filter'), false);

  // Repeated identical {actor, offset} call hits turn cache without another worker RPC.
  const cachedPage2 = await s1Harness.tool.execute({ query: 'pottery', offset: 5 }, s1Exec);
  assert.equal(cachedPage2.status, 'found');
  assert.equal(s1Harness.calls.length, 2);

  // 4b. P1-6: k:8 -> ACTIVE_RESULT_LIMIT(5) truncation recalculates exact nextOffset: 5 (never skips items 6..8).
  const k8Harness = makeHarness(async () => ({
    recall_state: 'complete',
    forgetEpoch: 7,
    has_more: true,
    next_offset: 8,
    items: Array.from({ length: 8 }, (_, i) => mkChunk(
      `c:${301 + i}`,
      'Caroline',
      `Session ${i + 1}: Caroline recorded pottery kiln glaze test #${i + 1}.`,
      0.92 - i * 0.01,
    )),
  }));
  const k8Res = await k8Harness.tool.execute(
    { query: 'pottery glaze' },
    k8Harness.mkTurn('u-k8', 'Show all pottery glaze tests.'),
  );
  assert.equal(k8Res.status, 'found');
  assert.equal(k8Res.evidence.length, 5);
  assert.equal(k8Res.hasMore, true);
  assert.equal(k8Res.nextOffset, 5);
  const k8Rendered = render.renderBoundedSearchResult(k8Res, true);
  assert.ok(Buffer.byteLength(k8Rendered) <= 2048);
  assert.ok(qwen.estimateTokens(k8Rendered) <= 680);

  // Also when worker has_more is false but returned 8 valid items truncated to 5 by JS limit -> still emits nextOffset: 5.
  const k8NoMoreHarness = makeHarness(async () => ({
    recall_state: 'complete',
    forgetEpoch: 7,
    has_more: false,
    items: Array.from({ length: 8 }, (_, i) => mkChunk(
      `c:${321 + i}`,
      'Caroline',
      `Note ${i + 1}: Caroline tested stoneware pottery clay batch #${i + 1}.`,
      0.90 - i * 0.01,
    )),
  }));
  const k8NoMoreRes = await k8NoMoreHarness.tool.execute(
    { query: 'stoneware pottery' },
    k8NoMoreHarness.mkTurn('u-k8-nm', 'Show stoneware pottery clay batches.'),
  );
  assert.equal(k8NoMoreRes.status, 'found');
  assert.equal(k8NoMoreRes.evidence.length, 5);
  assert.equal(k8NoMoreRes.hasMore, true);
  assert.equal(k8NoMoreRes.nextOffset, 5);

  // 4b2. P1-New: when worker skipped over-budget items and returned next_offset > offset + items.length, preserve worker next_offset.
  const skipBudgetHarness = makeHarness(async () => ({
    recall_state: 'complete',
    forgetEpoch: 7,
    has_more: true,
    next_offset: 7,
    items: [mkChunk('c:106', 'Caroline', 'Caroline completed stoneware pottery kiln glazing session six.')],
  }));
  const skipBudgetRes = await skipBudgetHarness.tool.execute(
    { query: 'stoneware pottery', offset: 5 },
    skipBudgetHarness.mkTurn('u-skip-budget', 'Show next stoneware pottery page.'),
  );
  assert.equal(skipBudgetRes.status, 'found');
  assert.equal(skipBudgetRes.evidence.length, 1);
  assert.equal(skipBudgetRes.hasMore, true);
  assert.equal(skipBudgetRes.nextOffset, 7);
  assert.equal(skipBudgetRes.offset, 5);

  // 4b3. P2-A: single protected [photo:...] item near 1360 B survives when adding hasMore/nextOffset would exceed LIMIT (no oscillation to no_match).
  const nearLimitBody = `陶艺窑炉烧制记录：${'青瓷茶碗釉色曲线温度实测记录数据，'.repeat(20)}釉色实测补录：[photo: 龙泉粉青茶碗出窑实拍图]`;
  assert.ok(nearLimitBody.length < 900);
  const oscHarness = makeHarness(async () => ({
    recall_state: 'complete',
    forgetEpoch: 7,
    has_more: true,
    next_offset: 1,
    items: [mkChunk('c:601', 'Caroline', nearLimitBody, 0.92)],
  }));
  const oscRes = await oscHarness.tool.execute(
    { query: '青瓷茶碗' },
    oscHarness.mkTurn('u-osc', '青瓷茶碗的烧制记录是什么？'),
  );
  const oscRendered = render.renderBoundedSearchResult(oscRes, true);
  assert.equal(oscRes.status, 'found');
  assert.deepEqual(oscRes.evidence.map((e) => e.id), ['c:601']);
  assert.equal(oscRes.hasMore, undefined);
  assert.ok(Buffer.byteLength(oscRendered) <= 1360);
  assert.ok(
    Buffer.byteLength(oscRendered) > 1330,
    `Expected near-LIMIT payload (> 1330 B) to exercise +30 B overflow guard, got ${Buffer.byteLength(oscRendered)} B`,
  );

  // 4c. P2-2: unfiltered offset > 0 keeps focusNames anchor enforcement, and actorMatcher aligns first-token speaker parity.
  const scopeHarness = makeHarness(async () => ({
    recall_state: 'complete',
    forgetEpoch: 7,
    has_more: false,
    items: [
      {
        ...mkChunk('c:401', 'Caroline', 'Updated svg-effects.md gaussian blur filter settings.'),
        source: 'docs/svg-effects.md',
        heading_full: 'svg-effects.md > Blur',
      },
      {
        ...mkChunk('c:402', 'Caroline', 'Unrelated pottery studio weekend schedule notes.'),
        source: 'notes/pottery.md',
        heading_full: 'Studio > Schedule',
      },
    ],
  }));
  const focusOffsetRes = await scopeHarness.tool.execute(
    { query: 'svg-effects.md filter', offset: 1 },
    scopeHarness.mkTurn('u-focus-off', 'Check svg-effects.md filter details.'),
  );
  assert.equal(focusOffsetRes.status, 'found');
  assert.deepEqual(focusOffsetRes.evidence.map((e) => e.id), ['c:401']);

  const firstTokenHarness = makeHarness(async () => ({
    recall_state: 'complete',
    forgetEpoch: 7,
    has_more: false,
    items: [
      mkChunk('c:501', 'Caroline', 'Painted a celadon tea bowl at the ceramic studio.'),
      mkChunk('c:502', 'Caroline Smith', 'Fired stoneware mugs at the ceramic studio on Sunday.'),
      mkChunk('c:503', 'Caroline Jones', 'Bought acrylic brushes at the ceramic studio.'),
    ],
  }));
  const fullToFirst = await firstTokenHarness.tool.execute(
    { query: 'studio', actor: 'Caroline Smith' },
    firstTokenHarness.mkTurn('u-ft-1', 'What did Caroline Smith do at the studio?'),
  );
  assert.equal(fullToFirst.status, 'found');
  assert.deepEqual(fullToFirst.evidence.map((e) => e.id).sort(), ['c:501', 'c:502']);
  const firstToFull = await firstTokenHarness.tool.execute(
    { query: 'studio', actor: 'Caroline' },
    firstTokenHarness.mkTurn('u-ft-2', 'What did Caroline do at the studio?'),
  );
  assert.equal(firstToFull.status, 'found');
  assert.deepEqual(firstToFull.evidence.map((e) => e.id).sort(), ['c:501', 'c:502', 'c:503']);

  // 5. #16-subset & P1-6: hint: { retry: 'drop_filter' } emitted ONLY on filtered no_match, NEVER paired with hasMore/nextOffset.
  const hintHarness = makeHarness(async (payload) => {
    if (payload.query.includes('deadline')) {
      return { recall_state: 'deadline', forgetEpoch: 7, items: [] };
    }
    return { recall_state: 'complete', forgetEpoch: 7, has_more: true, next_offset: 3, items: [] };
  });
  for (const filteredArgs of [
    { query: 'pottery kiln', actor: 'Caroline' },
    { query: 'pottery kiln', source: 'studio.md' },
    { query: 'pottery kiln', section: '6.4' },
  ]) {
    const exec = hintHarness.mkTurn(`u-hint-${Object.keys(filteredArgs)[1]}`, 'Where is the pottery kiln?');
    const res = await hintHarness.tool.execute(filteredArgs, exec);
    assert.equal(res.status, 'no_match');
    assert.deepEqual(res.hint, { retry: 'drop_filter' });
    assert.equal(res.hasMore, undefined);
    assert.equal(res.nextOffset, undefined);
  }
  // Unfiltered no_match (offset=0 and offset=5 without source/section/actor) MUST NOT emit hint.
  const unfilt0 = await hintHarness.tool.execute(
    { query: 'pottery kiln' },
    hintHarness.mkTurn('u-unfilt-0', 'Where is the pottery kiln?'),
  );
  assert.equal(unfilt0.status, 'no_match');
  assert.equal(unfilt0.hint, undefined);

  const unfiltPage = await hintHarness.tool.execute(
    { query: 'pottery kiln', offset: 5 },
    hintHarness.mkTurn('u-unfilt-5', 'Where is the pottery kiln?'),
  );
  assert.equal(unfiltPage.status, 'no_match');
  assert.equal(unfiltPage.offset, 5);
  assert.equal(unfiltPage.hint, undefined);

  // Filtered deadline timeout MUST NOT emit drop_filter hint.
  const timeoutRes = await hintHarness.tool.execute(
    { query: 'deadline kiln', actor: 'Caroline' },
    hintHarness.mkTurn('u-timeout', 'Where is the deadline kiln?'),
  );
  assert.equal(timeoutRes.hint, undefined);

  // 6. search-render: byte-identical unpaginated output, pagination budget caps (1360/2048 B & 480/680 tok), and hint cap.
  const baseSingle = {
    status: 'found',
    requestId: 'req-legacy',
    evidence: [{
      id: 'leg:1',
      source: 'notes/pottery.md',
      heading: 'Kiln',
      text: 'Stoneware glaze fires cleanly at cone 6.',
      rank: 1,
      tier: 'A',
      excerpt: false,
    }],
  };
  const legacyRendered = render.boundedSearch(baseSingle, true);
  const expectedUnpaginated = JSON.stringify({
    status: 'found',
    requestId: 'req-legacy',
    evidence: [{
      id: 'leg:1',
      source: 'notes/pottery.md',
      heading: 'Kiln',
      text: 'Stoneware glaze fires cleanly at cone 6.',
      rank: 1,
      tier: 'A',
      excerpt: false,
    }],
    note: 'old→new;rel-date=row;h/q/i≠fact;wrong-speaker/omitted→unverified;list all',
  });
  assert.equal(legacyRendered.rendered, expectedUnpaginated);
  // Explicitly falsy pagination fields (hasMore: false, offset: 0) produce the exact same byte-identical output.
  assert.equal(
    render.boundedSearch({ ...baseSingle, hasMore: false, nextOffset: 5, offset: 0 }, true).rendered,
    expectedUnpaginated,
  );

  // Paginated <= 3 large items stay strictly within 1360 B / 480 tok while preserving hasMore/nextOffset/offset.
  const paged3 = render.boundedSearch({
    status: 'found',
    requestId: 'req-p3',
    hasMore: true,
    nextOffset: 8,
    offset: 5,
    evidence: [1, 2, 3].map((n) => ({
      id: `p3:${n}`,
      source: `sessions/s${n}.md`,
      heading: `Session ${n}`,
      text: `Entry ${n}: ` + 'stoneware glaze firing notes '.repeat(14),
      rank: n,
      tier: 'A',
      excerpt: false,
    })),
  }, true);
  assert.ok(paged3.value.evidence.length <= 3);
  assert.equal(paged3.value.hasMore, true);
  assert.equal(paged3.value.nextOffset, 8);
  assert.equal(paged3.value.offset, 5);
  assert.ok(Buffer.byteLength(paged3.rendered) <= 1360);
  assert.ok(qwen.estimateTokens(paged3.rendered) <= 480);
  assert.equal(render.renderBoundedSearchResult(paged3.value, true), paged3.rendered);

  // Paginated 4-5 items stay strictly within 2048 B / 680 tok while preserving hasMore/nextOffset.
  const paged5 = render.boundedSearch({
    status: 'found',
    requestId: 'req-p5',
    hasMore: true,
    nextOffset: 5,
    evidence: [1, 2, 3, 4, 5].map((n) => ({
      id: `p5:${n}`,
      source: `sessions/s${n}.md`,
      heading: `Session ${n}`,
      text: `Hop ${n}: detailed studio pottery observation about stoneware bowls, kiln schedules, and glaze color tests for session ${n}.`,
      rank: n,
      tier: 'A',
      excerpt: false,
    })),
  }, true);
  assert.ok(paged5.value.evidence.length >= 4 && paged5.value.evidence.length <= 5);
  assert.equal(paged5.value.hasMore, true);
  assert.equal(paged5.value.nextOffset, 5);
  assert.equal(paged5.value.offset, undefined);
  assert.ok(Buffer.byteLength(paged5.rendered) <= 2048);
  assert.ok(qwen.estimateTokens(paged5.rendered) <= 680);
  assert.equal(render.renderBoundedSearchResult(paged5.value, true), paged5.rendered);

  // Hint is preserved on no_match, NEVER paired with contradictory hasMore/nextOffset, omitted on found, and bounded by LIMIT.
  const hintNoMatch = render.boundedSearch({
    status: 'no_match',
    requestId: 'req-h1',
    evidence: [],
    hasMore: true,
    nextOffset: 5,
    hint: { retry: 'drop_filter' },
  }, true);
  assert.deepEqual(hintNoMatch.value.hint, { retry: 'drop_filter' });
  assert.equal(hintNoMatch.value.hasMore, undefined);
  assert.equal(hintNoMatch.value.nextOffset, undefined);
  assert.ok(Buffer.byteLength(hintNoMatch.rendered) <= 1360);
  assert.equal(render.renderBoundedSearchResult(hintNoMatch.value, true), hintNoMatch.rendered);

  const hintOnFound = render.boundedSearch({
    ...baseSingle,
    hint: { retry: 'drop_filter' },
  }, true);
  assert.equal(hintOnFound.value.hint, undefined);

  const hintOversizedReq = render.boundedSearch({
    status: 'no_match',
    requestId: 'r'.repeat(1310),
    evidence: [],
    hint: { retry: 'drop_filter' },
  }, false);
  assert.equal(hintOversizedReq.value.hint, undefined);
  assert.ok(Buffer.byteLength(hintOversizedReq.rendered) <= 1360);
});

test('dsh-auto-recall: Wave 1B evidence premise_flags gating (#14-JS)', async () => {
  const evidence = await importFile(path.join(AUTO_RECALL_DIR, 'evidence.js'));
  const query = 'When did Caroline attend the pottery workshop?';
  const mkItem = (rr, premiseFlags, overrides = {}) => ({
    id: `chunk:pf-${rr}-${premiseFlags.join('_') || 'clean'}`,
    mem_id: 980,
    kind: 'fact',
    subject: 'Pottery',
    heading: 'Session 3',
    text: 'Caroline attended the pottery workshop on Tuesday afternoon.',
    retrieval_rank: 1,
    routes: ['vector', 'fts'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr,
      cos: 0.72,
      fts: 0.55,
      rr_evidence: {
        best: rr,
        best_other_source: 0.40,
        pool_size: 6,
        premise_flags: premiseFlags,
      },
    },
    ...overrides,
  });

  // 1. Clean premise_flags: [] passes straight through as Tier A rrFastPass.
  const clean = evidence.gradeRecallItems([mkItem(0.70, [])], query, query, { intent: 3 });
  assert.equal(clean.items.length, 1);
  assert.equal(clean.items[0].tier, 'A');
  assert.equal(clean.items[0].rrFastPass, true);

  // 2. Hard premise conflicts: temporal_conflict, digit_conflict, unmatched_proper_entity.
  for (const flag of ['temporal_conflict', 'digit_conflict', 'unmatched_proper_entity']) {
    // rr < 0.72 rejected with premise_conflict.
    const low = evidence.gradeRecallItems([mkItem(0.71, [flag])], query, query, { intent: 3 });
    assert.equal(low.items.length, 0, `${flag} at rr=0.71 should be rejected`);
    assert.equal(low.rejectedReasons.premise_conflict, 1);

    // Strong exact correction survives rr < 0.72 (blocks rrFastPass, still Tier A via correction).
    const corr = evidence.gradeRecallItems(
      [mkItem(0.68, [flag], { kind: 'correction' })],
      query,
      query,
      { intent: 3 },
    );
    assert.equal(corr.items.length, 1, `strong exact correction should survive ${flag}`);
    assert.equal(corr.items[0].tier, 'A');
    assert.equal(corr.items[0].rrFastPass, undefined);

    // 0.72 <= rr < 0.85 survives rejection but blocks rrFastPass (downgrades to Tier B).
    const mid = evidence.gradeRecallItems([mkItem(0.84, [flag])], query, query, { intent: 3 });
    assert.equal(mid.items.length, 1, `${flag} at rr=0.84 should downgrade to Tier B`);
    assert.equal(mid.items[0].tier, 'B');
    assert.equal(mid.items[0].rrFastPass, undefined);

    // rr >= 0.85 allows rrFastPass -> Tier A.
    const high = evidence.gradeRecallItems([mkItem(0.85, [flag])], query, query, { intent: 3 });
    assert.equal(high.items.length, 1, `${flag} at rr=0.85 should admit Tier A`);
    assert.equal(high.items[0].tier, 'A');
    assert.equal(high.items[0].rrFastPass, true);
  }

  // 2b. P2-1: boundary, paraphrased correction, and verifiedLiteral are exempt from premise_conflict rejection.
  const boundaryExempt = evidence.gradeRecallItems(
    [mkItem(0.58, ['temporal_conflict'], { kind: 'boundary' })],
    query,
    query,
    { intent: 3 },
  );
  assert.equal(boundaryExempt.items.length, 1);
  assert.equal(boundaryExempt.items[0].tier, 'B');
  assert.equal(boundaryExempt.rejectedReasons.premise_conflict, undefined);

  const paraphrasedCorr = evidence.gradeRecallItems(
    [mkItem(0.58, ['unmatched_proper_entity'], { kind: 'correction', retrieval_rank: 5 })],
    query,
    query,
    { intent: 3 },
  );
  assert.equal(paraphrasedCorr.items.length, 1);
  assert.equal(paraphrasedCorr.items[0].tier, 'B');
  assert.equal(paraphrasedCorr.rejectedReasons.premise_conflict, undefined);

  const literalQuery = 'Set port=16379 for staging?';
  const verifiedLitExempt = evidence.gradeRecallItems(
    [{
      id: 'chunk:pf-lit',
      mem_id: 982,
      kind: 'fact',
      subject: 'Staging Proxy',
      heading: 'Config',
      text: 'Use port=16379 for the staging listener.',
      fts_rank: 1,
      retrieval_rank: 1,
      routes: ['fts'],
      zone: 'work',
      privacy: 'normal',
      parts: {
        c1: true,
        literal: true,
        rr: 0.35,
        cos: 0.45,
        fts: 0.80,
        rr_evidence: {
          best: 0.35,
          best_other_source: 0.20,
          margin: 3.2,
          premise_flags: ['digit_conflict'],
        },
      },
    }],
    literalQuery,
    literalQuery,
    { intent: 3 },
  );
  assert.equal(verifiedLitExempt.items.length, 1);
  assert.equal(verifiedLitExempt.items[0].tier, 'A');
  assert.equal(verifiedLitExempt.rejectedReasons.premise_conflict, undefined);

  // 3. polarity_conflict: rr < 0.65 suppresses rrFastPass & Tier C; rr >= 0.65 passes cleanly.
  const tierCPolarityBase = {
    id: 'chunk:pol-tierc',
    mem_id: 981,
    kind: 'fact',
    subject: 'Studio Schedule',
    heading: 'Notes',
    text: 'The ceramic kiln runs on weekends.',
    retrieval_rank: 1,
    routes: ['vector'],
    zone: 'daily',
    privacy: 'normal',
    parts: {
      c1: true,
      rr: 0.60,
      cos: 0.52,
      fts: 0.0,
      rr_evidence: {
        best: 0.60,
        best_other_source: 0.55,
        pool_size: 6,
        premise_flags: ['polarity_conflict'],
      },
    },
  };
  const polLowTierC = evidence.gradeRecallItems([tierCPolarityBase], query, query, { intent: 3 });
  assert.equal(polLowTierC.items.length, 0);

  const polHighTierC = evidence.gradeRecallItems(
    [{ ...tierCPolarityBase, parts: { ...tierCPolarityBase.parts, rr: 0.65 } }],
    query,
    query,
    { intent: 3 },
  );
  assert.equal(polHighTierC.items.length, 1);
  assert.equal(polHighTierC.items[0].tier, 'C');

  const polMidTopic = evidence.gradeRecallItems([mkItem(0.64, ['polarity_conflict'])], query, query, { intent: 3 });
  assert.equal(polMidTopic.items.length, 1);
  assert.equal(polMidTopic.items[0].tier, 'B');
  assert.equal(polMidTopic.items[0].rrFastPass, undefined);

  const polHighTopic = evidence.gradeRecallItems([mkItem(0.65, ['polarity_conflict'])], query, query, { intent: 3 });
  assert.equal(polHighTopic.items.length, 1);
  assert.equal(polHighTopic.items[0].tier, 'A');
  assert.equal(polHighTopic.items[0].rrFastPass, true);

  // 4. activeLookup: true is completely exempt from premise_flags gating.
  const activeExempt = evidence.gradeRecallItems(
    [mkItem(0.68, ['temporal_conflict', 'digit_conflict', 'unmatched_proper_entity', 'polarity_conflict'])],
    query,
    query,
    { intent: 3, activeLookup: true },
  );
  assert.equal(activeExempt.items.length, 1);
  assert.equal(activeExempt.items[0].tier, 'A');
  assert.equal(activeExempt.items[0].rrFastPass, true);
});
