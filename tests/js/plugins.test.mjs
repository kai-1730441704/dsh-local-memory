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
  assert.ok(code.length > 50_000);
  assert.match(code, /dsh-mem-panel-v1-[0-9a-f]{8}/);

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
  const fakeReact = {
    createElement: (...args) => ({ args }),
    createContext: (v) => ({ Provider: () => null, Consumer: () => null, _currentValue: v }),
    useContext: () => ({}),
    forwardRef: (fn) => fn,
    memo: (fn) => fn,
    useState: (v) => [typeof v === 'function' ? v() : v, () => {}],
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
  registeredModule.factory((id) => {
    if (id === 'react') return fakeReact;
    if (id === 'react/jsx-runtime') return fakeJsx;
    throw new Error(`Unexpected external require: ${id}`);
  }, moduleObj.exports, moduleObj);
  const plugin = moduleObj.exports.default || moduleObj.exports;
  assert.equal(typeof plugin.apply, 'function');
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
