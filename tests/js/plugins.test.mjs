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
