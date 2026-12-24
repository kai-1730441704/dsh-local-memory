import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const PANEL_ENTRY = path.join(REPO_ROOT, 'plugins', 'dsh-memory-panel', 'index.js');
const AUTO_RECALL_ENTRY = path.join(REPO_ROOT, 'plugins', 'dsh-auto-recall', 'index.js');
const CONTINUITY_ENTRY = path.join(REPO_ROOT, 'plugins', 'dsh-continuity', 'src', 'index.js');
const CONTINUITY_JOURNAL_ENTRY = path.join(REPO_ROOT, 'plugins', 'dsh-continuity', 'src', 'continuity', 'journal.js');
const CONTINUITY_PRIVACY_ENTRY = path.join(REPO_ROOT, 'plugins', 'dsh-continuity', 'src', 'continuity', 'privacy.js');

const MODEL_ROOT = String(process.env.DSH_E2E_MODEL_ROOT || '').trim();
const LIVE_GPU = Boolean(MODEL_ROOT);
const OWNER_TOKEN = `owner-${crypto.randomBytes(12).toString('hex')}`;
const GUEST_TOKEN = `guest-${crypto.randomBytes(12).toString('hex')}`;

function importFile(absPath) {
  return import(pathToFileURL(absPath).href);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitUntil(predicate, { timeoutMs = 15_000, intervalMs = 50, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      const value = await predicate();
      if (value) return value;
    } catch (err) {
      lastError = err;
    }
    await sleep(intervalMs);
  }
  const detail = lastError ? ` (last error: ${lastError.message})` : '';
  throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label}${detail}`);
}

/**
 * Minimal Cordis-compatible host harness backed by a real node:http loopback server.
 */
async function createCordisHost() {
  const services = new Map();
  const injectors = [];
  const listeners = new Map();
  const effects = [];
  const prefixRoutes = [];
  const tools = new Map();
  const logs = [];
  let disposed = false;

  const connection = {
    admit(req) {
      const auth = String(req.headers.authorization || '');
      if (auth === `Bearer ${OWNER_TOKEN}`) {
        return { peer: { principal: { kind: 'owner', id: 'e2e-owner' } } };
      }
      if (auth === `Bearer ${GUEST_TOKEN}`) {
        return { peer: { principal: { kind: 'guest', id: 'e2e-guest' } } };
      }
      return { rejection: 401 };
    },
  };

  const server = http.createServer((req, res) => {
    const pathname = (req.url || '').split('?', 1)[0];
    const match = prefixRoutes.find(
      (route) => pathname === route.path || pathname.startsWith(`${route.path}/`),
    );
    if (!match) {
      res.writeHead(404, { 'content-type': 'text/plain' });
      res.end('route not found');
      return;
    }
    // Pass peer as undefined so dsh-memory-panel exercises its real connection.admit(req) owner check.
    Promise.resolve(match.handler(req, res, undefined)).catch((err) => {
      if (!res.headersSent && !res.destroyed) {
        res.writeHead(500, { 'content-type': 'text/plain' });
        res.end(err?.message || 'internal error');
      }
    });
  });

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve();
    });
  });
  const address = server.address();
  assert.ok(address && typeof address === 'object', 'HTTP loopback server must bind an ephemeral port');
  const baseUrl = `http://127.0.0.1:${address.port}`;

  const webServer = {
    register(route) {
      assert.equal(route.kind, 'prefix');
      prefixRoutes.push(route);
      return () => {
        const idx = prefixRoutes.indexOf(route);
        if (idx >= 0) prefixRoutes.splice(idx, 1);
      };
    },
  };

  const toolsService = {
    register(def) {
      tools.set(def.name, def);
      return () => {
        if (tools.get(def.name) === def) tools.delete(def.name);
      };
    },
  };

  function makeScope(parentEffects = effects) {
    const scopeEffects = [];
    const scopeListeners = [];

    const raw = {
      logger(tag) {
        return {
          info: (...args) => logs.push({ level: 'info', tag, args }),
          warn: (...args) => logs.push({ level: 'warn', tag, args }),
          error: (...args) => logs.push({ level: 'error', tag, args }),
          debug: (...args) => logs.push({ level: 'debug', tag, args }),
        };
      },
      get(key) {
        return services.get(key);
      },
      provide(key, value) {
        services.set(key, value);
        flushInjectors();
      },
      inject(deps, callback) {
        const entry = { deps: [...deps], callback, active: false, scope: null };
        injectors.push(entry);
        tryActivate(entry);
        return () => {
          const idx = injectors.indexOf(entry);
          if (idx >= 0) injectors.splice(idx, 1);
          if (entry.scope) void entry.scope.dispose();
        };
      },
      effect(setup) {
        let active = true;
        const cleanup = setup();
        const dispose = async () => {
          if (!active) return;
          active = false;
          if (typeof cleanup === 'function') await cleanup();
          else if (typeof cleanup?.dispose === 'function') await cleanup.dispose();
        };
        scopeEffects.push(dispose);
        if (parentEffects !== scopeEffects) parentEffects.push(dispose);
        return dispose;
      },
      on(event, handler, options) {
        if (!listeners.has(event)) listeners.set(event, []);
        const list = listeners.get(event);
        if (options?.prepend) list.unshift(handler);
        else list.push(handler);
        const off = () => {
          const current = listeners.get(event);
          if (!current) return;
          const idx = current.indexOf(handler);
          if (idx >= 0) current.splice(idx, 1);
        };
        scopeListeners.push(off);
        return off;
      },
      off(event, handler) {
        const list = listeners.get(event);
        if (!list) return;
        const idx = list.indexOf(handler);
        if (idx >= 0) list.splice(idx, 1);
      },
    };

    const proxy = new Proxy(raw, {
      get(target, prop, receiver) {
        if (prop in target) return Reflect.get(target, prop, receiver);
        if (typeof prop === 'string' && services.has(prop)) return services.get(prop);
        return undefined;
      },
    });

    const disposeScope = async () => {
      for (const off of scopeListeners.splice(0).reverse()) off();
      for (const fn of scopeEffects.splice(0).reverse()) await fn();
    };
    return { ctx: proxy, dispose: disposeScope };
  }

  function tryActivate(entry) {
    if (entry.active || disposed) return;
    if (!entry.deps.every((dep) => services.has(dep))) return;
    entry.active = true;
    entry.scope = makeScope();
    const res = entry.callback(entry.scope.ctx);
    if (typeof res === 'function') {
      entry.scope.ctx.effect(() => res);
    }
  }

  function flushInjectors() {
    for (const entry of [...injectors]) tryActivate(entry);
  }

  const root = makeScope(effects);
  root.ctx.provide('connection', connection);
  root.ctx.provide('connection.authentication', { enabled: true });
  root.ctx.provide('webServer', webServer);
  root.ctx.provide('tools', toolsService);
  root.ctx.provide('agents', {});

  async function runPreStep(payload) {
    const handlers = [...(listeners.get('agent/pre-step') || [])];
    const dispatch = async (index) => {
      if (index >= handlers.length) return payload.decision;
      return handlers[index](payload, () => dispatch(index + 1));
    };
    return dispatch(0);
  }

  function runLlmStream(options, terminalFactory) {
    const handlers = [...(listeners.get('llm/stream') || [])];
    let deliveredOptions = options;
    const dispatch = (index, currentOptions) => {
      if (currentOptions !== undefined) deliveredOptions = currentOptions;
      if (index >= handlers.length) return terminalFactory(deliveredOptions);
      return handlers[index](deliveredOptions, (nextOpts) => dispatch(index + 1, nextOpts));
    };
    return {
      stream: dispatch(0, options),
      getDeliveredOptions: () => deliveredOptions,
    };
  }

  function emit(event, ...args) {
    for (const handler of [...(listeners.get(event) || [])]) {
      handler(...args);
    }
  }

  async function dispose() {
    if (disposed) return;
    disposed = true;
    emit('dispose');
    for (const fn of effects.splice(0).reverse()) {
      await fn();
    }
    await root.dispose();
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(() => resolve()));
  }

  return {
    ctx: root.ctx,
    baseUrl,
    tools,
    logs,
    prefixRoutes,
    runPreStep,
    runLlmStream,
    emit,
    dispose,
  };
}

async function postPanelRpc(baseUrl, endpoint, payload = {}, { token = OWNER_TOKEN, method = endpoint } = {}) {
  const rpcId = `rpc-${crypto.randomUUID()}`;
  const headers = { 'content-type': 'application/json' };
  if (token) headers.authorization = `Bearer ${token}`;
  const body = JSON.stringify({ type: 'client-request', rpcId, method, payload });

  return new Promise((resolve, reject) => {
    const req = http.request(
      `${baseUrl}/dsh-mem/${endpoint}`,
      { method: 'POST', headers },
      (res) => {
        const chunks = [];
        res.on('data', (chunk) => chunks.push(chunk));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try {
            json = JSON.parse(text);
          } catch {
            // Non-JSON rejection body (401/403/404/415)
          }
          resolve({ status: res.statusCode, headers: res.headers, text, json, rpcId });
        });
      },
    );
    req.on('error', reject);
    req.end(body);
  });
}

async function rpcOk(baseUrl, endpoint, payload = {}) {
  const res = await postPanelRpc(baseUrl, endpoint, payload);
  assert.equal(res.status, 200, `RPC ${endpoint} HTTP status ${res.status}: ${res.text}`);
  assert.equal(res.json?.type, 'server-response');
  assert.equal(res.json?.rpcId, res.rpcId);
  assert.equal(
    res.json?.result?.ok,
    true,
    `RPC ${endpoint} failed: ${JSON.stringify(res.json?.result)}`,
  );
  return res.json.result.value;
}

function connectSse(baseUrl, { token = OWNER_TOKEN } = {}) {
  const events = [];
  const waiters = [];
  let buffer = '';
  let req = null;
  let res = null;

  function dispatchFrame(rawFrame) {
    const lines = rawFrame.split(/\r?\n/);
    let event = 'message';
    const dataLines = [];
    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    const rawData = dataLines.join('\n');
    let data = rawData;
    try {
      data = JSON.parse(rawData);
    } catch {
      // Keep raw string if non-JSON
    }
    const item = { event, data };
    events.push(item);
    for (let i = waiters.length - 1; i >= 0; i -= 1) {
      const waiter = waiters[i];
      if (waiter.predicate(item)) {
        waiters.splice(i, 1);
        clearTimeout(waiter.timer);
        waiter.resolve(item);
      }
    }
  }

  const connected = new Promise((resolve, reject) => {
    const headers = token ? { authorization: `Bearer ${token}` } : {};
    req = http.request(`${baseUrl}/dsh-mem/events`, { method: 'GET', headers }, (incoming) => {
      res = incoming;
      res.setEncoding('utf8');
      res.on('data', (chunk) => {
        buffer += chunk;
        let idx = buffer.indexOf('\n\n');
        while (idx >= 0) {
          const frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          dispatchFrame(frame);
          idx = buffer.indexOf('\n\n');
        }
      });
      resolve({ status: res.statusCode, headers: res.headers });
    });
    req.on('error', reject);
    req.end();
  });

  function waitForEvent(predicate, timeoutMs = 8000, label = 'SSE event') {
    const existing = events.find(predicate);
    if (existing) return Promise.resolve(existing);
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        const idx = waiters.findIndex((w) => w.resolve === resolve);
        if (idx >= 0) waiters.splice(idx, 1);
        reject(new Error(`Timed out waiting for ${label}; received: ${JSON.stringify(events)}`));
      }, timeoutMs);
      waiters.push({ predicate, resolve, reject, timer });
    });
  }

  function close() {
    for (const waiter of waiters.splice(0)) clearTimeout(waiter.timer);
    try { res?.destroy(); } catch {}
    try { req?.destroy(); } catch {}
  }

  return { connected, events, waitForEvent, close };
}

function querySqliteReadOnly(dbPath, sql, params = []) {
  const db = new DatabaseSync(dbPath, { readOnly: true });
  try {
    return db.prepare(sql).all(...params);
  } finally {
    db.close();
  }
}

function messageText(msg) {
  if (!msg) return '';
  if (typeof msg.content === 'string') return msg.content;
  if (Array.isArray(msg.content)) {
    return msg.content.map((part) => (typeof part === 'string' ? part : part?.text || '')).join('\n');
  }
  return '';
}

test('full-stack real-process E2E: panel HTTP/SSE + worker_v2 + auto-recall + governance + privacy + clean teardown', async () => {
  const panelMod = await importFile(PANEL_ENTRY);
  const autoRecallMod = await importFile(AUTO_RECALL_ENTRY);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-mem-e2e-'));
  const dbPath = path.join(tmpDir, 'mem_v2.sqlite');
  const hotDir = path.join(tmpDir, 'runtime');
  const diagDir = path.join(tmpDir, 'diag-locks');
  const recallLogPath = path.join(tmpDir, 'auto-recall.jsonl');
  fs.mkdirSync(hotDir, { recursive: true });

  const initialMemoryMd = [
    '## Core Policy',
    'Always run the automated test suite before merging to main.',
    '',
    '§',
    '',
    '## Tooling',
    'Prefer ripgrep for fast workspace search.',
    '',
  ].join('\n');
  const memoryMdPath = path.join(hotDir, 'MEMORY.md');
  fs.writeFileSync(memoryMdPath, initialMemoryMd, 'utf8');

  const host = await createCordisHost();
  let sse = null;
  let hostDisposed = false;

  try {
    // Mount real dsh-memory-panel (spawns real runtime/sandbox_v2/worker_v2.py).
    const panelConfig = {
      dbPath,
      hotDir,
      diagDir,
      logPath: recallLogPath,
      sandbox: true,
      retrieval_profile: 'c1_live',
      cloudEnabled: false,
      prewarmModels: LIVE_GPU,
      gpu_allowed: LIVE_GPU,
      ...(LIVE_GPU ? { modelAssetRoot: path.resolve(MODEL_ROOT) } : {}),
    };
    const panelApi = panelMod.apply(host.ctx, panelConfig);

    // Mount real dsh-auto-recall wired to the real dshMemoryWorker service from dsh-memory-panel.
    const autoRecallApi = autoRecallMod.apply(host.ctx, {
      enabled: true,
      activeRecallEnabled: true,
      retrieval_profile: 'c1_live',
      hotDir,
      logPath: recallLogPath,
      cloudEnabled: false,
    });

    const workerService = host.ctx.get('dshMemoryWorker');
    assert.ok(workerService, 'dsh-memory-panel must provide dshMemoryWorker service');
    assert.equal(workerService, panelApi.worker);
    assert.equal(host.ctx.get('dshAutoRecall'), autoRecallApi);

    // Observe real recall.confirm RPC traffic flowing from dsh-auto-recall -> dshMemoryWorker -> worker_v2.py.
    const confirmCalls = [];
    const originalCall = workerService.call.bind(workerService);
    workerService.call = async (method, params = {}, timeoutMs) => {
      const result = await originalCall(method, params, timeoutMs);
      if (method === 'recall.confirm') {
        confirmCalls.push({ params, result });
      }
      return result;
    };

    // -------------------------------------------------------------------------
    // 1. Boot & HTTP JSON-RPC + Owner Auth + SSE
    // -------------------------------------------------------------------------
    assert.ok(
      host.prefixRoutes.some((r) => r.path === '/dsh-mem'),
      'dsh-memory-panel must register /dsh-mem prefix route on real webServer',
    );

    const readyOverview = await waitUntil(
      async () => {
        const res = await postPanelRpc(host.baseUrl, 'overview', {});
        const val = res.json?.result?.value;
        if (
          res.status === 200
          && res.json?.result?.ok === true
          && val?.state === 'READY'
          && val?.audit?.ok === true
          && val?.shielded === false
          && !workerService.isForgetFrozen()
        ) {
          return val;
        }
        return null;
      },
      { timeoutMs: LIVE_GPU ? 90_000 : 20_000, intervalMs: 100, label: 'worker_v2 READY overview' },
    );
    assert.equal(readyOverview.audit.ok, true);
    assert.equal(readyOverview.state, 'READY');
    assert.equal(readyOverview.supportsV2, true);
    assert.equal(workerService.getState(), 'READY');

    // In LIVE_GPU mode, wait for the real background prewarm thread to bring BOTH
    // Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B online at L0 before exercising recall.
    let liveEmbedPid = null;
    let liveRerankPid = null;
    if (LIVE_GPU) {
      const liveHealth = await waitUntil(
        async () => {
          const h = await workerService.call('health.status', {}, 5000);
          const lm = h?.local_models;
          if (lm?.embed?.status === 'ready' && lm?.reranker?.status === 'ready' && lm?.level === 'L0') {
            return lm;
          }
          return null;
        },
        { timeoutMs: 90_000, intervalMs: 500, label: 'dual-0.6B L0 GPU models ready' },
      );
      liveEmbedPid = Number(liveHealth.embed.managed_pid);
      liveRerankPid = Number(liveHealth.reranker.managed_pid);
      assert.ok(Number.isSafeInteger(liveEmbedPid) && liveEmbedPid > 0, 'embed llama-server PID must be live');
      assert.ok(Number.isSafeInteger(liveRerankPid) && liveRerankPid > 0, 'reranker_service.py PID must be live');
    }

    // Verify connection owner check rejects missing token (401) and non-owner principal (403).
    const unauth = await postPanelRpc(host.baseUrl, 'overview', {}, { token: '' });
    assert.equal(unauth.status, 401);
    const forbidden = await postPanelRpc(host.baseUrl, 'overview', {}, { token: GUEST_TOKEN });
    assert.equal(forbidden.status, 403);

    // Verify effective_config reports profile match across panel, auto-recall, and worker_v2.py.
    const effective = await rpcOk(host.baseUrl, 'effective_config', {});
    assert.equal(effective.retrievalProfile, 'c1_live');
    assert.equal(effective.workerProfile, 'c1_live');
    assert.equal(effective.profileMatched, true);

    // Connect real SSE GET /dsh-mem/events client and verify headers + initial ready event.
    sse = connectSse(host.baseUrl);
    const sseResp = await sse.connected;
    assert.equal(sseResp.status, 200);
    assert.match(String(sseResp.headers['content-type'] || ''), /^text\/event-stream\b/i);
    assert.match(String(sseResp.headers['cache-control'] || ''), /no-cache/i);
    const readyEvt = await sse.waitForEvent((e) => e.event === 'ready', 5000, 'SSE ready event');
    assert.deepEqual(readyEvt.data, { ok: true });

    // -------------------------------------------------------------------------
    // 2. Write & Hot-Layer Governance (fact + correction + hot.propose/apply/rollback)
    // -------------------------------------------------------------------------
    const pgText = 'Primary analytics service runs on PostgreSQL-5432 with streaming WAL archiving enabled.';
    const factCreated = await rpcOk(host.baseUrl, 'edit', {
      subject: 'PostgreSQL-5432',
      text: pgText,
      kind: 'fact',
      importance: 4,
    });
    assert.equal(factCreated.ok, true);
    assert.equal(factCreated.mode, 'direct');
    const factMemId = Number(factCreated.id);
    assert.ok(Number.isSafeInteger(factMemId) && factMemId > 0);

    const redisText = 'Session cache cluster uses Redis-6379 with RDB snapshots every 300 seconds.';
    const redisCreated = await rpcOk(host.baseUrl, 'edit', {
      subject: 'Redis-6379',
      text: redisText,
      kind: 'fact',
      importance: 4,
    });
    const redisMemId = Number(redisCreated.id);
    assert.ok(Number.isSafeInteger(redisMemId) && redisMemId > 0);

    const correctionText = 'Never execute schema drops on PostgreSQL-5432 without verifying a fresh backup archive.';
    const corrCreated = await rpcOk(host.baseUrl, 'edit', {
      target_type: 'correction',
      kind: 'correction',
      subject: 'Migration Safety',
      text: correctionText,
      importance: 5,
    });
    assert.equal(corrCreated.ok, true);
    const corrMemId = Number(corrCreated.id);
    assert.ok(Number.isSafeInteger(corrMemId) && corrMemId > 0);

    // Verify all written records are persisted in real SQLite.
    const persistedRows = querySqliteReadOnly(
      dbPath,
      'SELECT id, kind, subject, retention_tier, status FROM memories WHERE id IN (?, ?, ?) ORDER BY id',
      [factMemId, redisMemId, corrMemId],
    );
    assert.equal(persistedRows.length, 3);
    const factRow = persistedRows.find((r) => r.id === factMemId);
    const corrRow = persistedRows.find((r) => r.id === corrMemId);
    assert.equal(factRow.kind, 'fact');
    assert.equal(factRow.status, 'live');
    assert.equal(corrRow.kind, 'correction');
    assert.equal(corrRow.retention_tier, 'L_pinned');

    if (LIVE_GPU) {
      await waitUntil(
        () => {
          const rows = querySqliteReadOnly(
            dbPath,
            "SELECT DISTINCT c.mem_id FROM vectors v JOIN chunks c ON c.id = v.chunk_id WHERE c.mem_id IN (?, ?) AND v.backend = 'local-0.6b-raw-v1'",
            [factMemId, redisMemId],
          );
          return rows.length === 2;
        },
        { timeoutMs: 30_000, intervalMs: 150, label: 'background 0.6B vector sync for new memories' },
      );
    }

    // Propose MEMORY.md edit -> apply -> verify file on disk -> rollback -> verify exact file restored.
    const updatedMemoryMd = `${initialMemoryMd}\n§\n\n## Database\nAnalytics uses PostgreSQL-5432.\n`;
    const proposalRes = await rpcOk(host.baseUrl, 'hot_propose', {
      target_file: 'MEMORY.md',
      new_text: updatedMemoryMd,
      reason: 'Document PostgreSQL-5432 in MEMORY.md',
    });
    assert.equal(proposalRes.ok, true);
    const proposalId = proposalRes.proposal.id;
    assert.ok(proposalId);

    const proposalsBeforeApply = await rpcOk(host.baseUrl, 'hot_proposals', { status: 'pending' });
    assert.ok(proposalsBeforeApply.proposals.some((p) => p.id === proposalId));

    const applyRes = await rpcOk(host.baseUrl, 'hot_apply', {
      proposal_id: proposalId,
      confirm_correction: false,
      index_generation: proposalRes.index_generation,
    });
    assert.equal(applyRes.ok, true);
    assert.equal(fs.readFileSync(memoryMdPath, 'utf8'), updatedMemoryMd);

    const oplogRes = await rpcOk(host.baseUrl, 'oplog', { limit: 20 });
    const hotOp = oplogRes.entries.find((op) => op.op === 'hot_patch');
    assert.ok(hotOp, 'hot_apply must create a hot_patch oplog entry');

    const rollbackRes = await rpcOk(host.baseUrl, 'rollback', {
      oplog_id: hotOp.id,
      confirm_correction: false,
      index_generation: oplogRes.index_generation,
    });
    assert.equal(rollbackRes.ok, true);
    assert.equal(fs.readFileSync(memoryMdPath, 'utf8'), initialMemoryMd);

    // -------------------------------------------------------------------------
    // 3. Auto-Recall agent/pre-step + Stream-Abort Non-Reinforcement vs Stream-Complete Confirmation
    // -------------------------------------------------------------------------
    const dynamicsBefore = querySqliteReadOnly(
      dbPath,
      'SELECT passive_hit_count, passive_hit_day, half_life_days FROM memory_dynamics WHERE mem_id = ?',
      [factMemId],
    )[0];
    assert.equal(dynamicsBefore.passive_hit_count, 0);
    assert.equal(dynamicsBefore.passive_hit_day, null);

    const session1Messages = [];
    const session1 = {
      id: 'e2e-recall-session',
      surface: { replaceGeneration: 1 },
      deriveMessages: () => session1Messages.slice(),
    };

    // Turn 1: matching query -> real worker_v2.py recall -> injected into llm/stream messages -> ABORTED stream.
    const turn1User = {
      id: 'turn-1-user',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'What port does PostgreSQL-5432 analytics service use?' }],
      timestamp: Date.now(),
    };
    session1Messages.push(turn1User);

    await host.runPreStep({
      session: session1,
      sessionId: session1.id,
      turn: 1,
      step: 1,
      messages: [turn1User],
      decision: { messages: [turn1User], sessionId: session1.id },
    });

    let capturedAbortMessages = null;
    const abortedRun = host.runLlmStream(
      { sessionId: session1.id, messages: [turn1User] },
      (deliveredOpts) => {
        capturedAbortMessages = deliveredOpts.messages;
        return (async function* () {
          yield { type: 'text-delta', delta: 'Partial answer before disconnect' };
          yield { type: 'error', error: new Error('client disconnected') };
        })();
      },
    );
    for await (const _chunk of abortedRun.stream) {
      // consume stream to error event
    }

    assert.ok(Array.isArray(capturedAbortMessages), 'llm/stream must forward messages');
    const injectedTurn1 = capturedAbortMessages.find((m) => m?.source?.kind === 'auto-recall');
    assert.ok(
      injectedTurn1,
      `dsh-auto-recall must inject structured auto-recall message from real worker_v2.py; traces=${JSON.stringify(autoRecallApi.getRecentTraces())}`,
    );
    assert.match(messageText(injectedTurn1), /<!--\s*dsh-memory:auto-recall\s*-->/);
    assert.match(messageText(injectedTurn1), /PostgreSQL-5432/);
    if (LIVE_GPU) {
      const l0Trace = autoRecallApi.getRecentTraces().find((t) => t.gate === 'recalled' && t.injected > 0);
      assert.ok(
        l0Trace,
        `LIVE_GPU mode must record a recall trace with injected items; traces=${JSON.stringify(autoRecallApi.getRecentTraces())}`,
      );
      assert.equal(l0Trace.level, 'L0', `Expected real L0 dual-0.6B recall trace, got: ${JSON.stringify(l0Trace)}`);
      assert.ok(typeof l0Trace.embedMs === 'number', `Expected real embedMs in L0 trace, got: ${JSON.stringify(l0Trace)}`);
      assert.ok(typeof l0Trace.rerankMs === 'number', `Expected real rerankMs in L0 trace, got: ${JSON.stringify(l0Trace)}`);
    }

    // Give any stray async confirm a moment to run, then verify ZERO reinforcement on aborted stream.
    await sleep(150);
    assert.equal(confirmCalls.length, 0, 'aborted stream must NEVER call recall.confirm');
    const dynamicsAfterAbort = querySqliteReadOnly(
      dbPath,
      'SELECT passive_hit_count, passive_hit_day, half_life_days FROM memory_dynamics WHERE mem_id = ?',
      [factMemId],
    )[0];
    assert.equal(dynamicsAfterAbort.passive_hit_count, 0);
    assert.equal(dynamicsAfterAbort.passive_hit_day, null);

    // End Turn 1 before starting Turn 2.
    host.emit('session/event', session1, { type: 'turn/end', turn: 1, data: { reason: 'aborted', aborted: true } }, false);

    // Turn 2: matching query -> completed text stream -> recall.confirm MUST succeed & reinforce SQLite!
    const turn2User = {
      id: 'turn-2-user',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'Confirm the PostgreSQL-5432 analytics archiving setup please?' }],
      timestamp: Date.now() + 1000,
    };
    session1Messages.push(turn2User);

    await host.runPreStep({
      session: session1,
      sessionId: session1.id,
      turn: 2,
      step: 1,
      messages: [turn1User, turn2User],
      decision: { messages: [turn1User, turn2User], sessionId: session1.id },
    });

    let capturedCompleteMessages = null;
    const completedRun = host.runLlmStream(
      { sessionId: session1.id, messages: [turn1User, turn2User] },
      (deliveredOpts) => {
        capturedCompleteMessages = deliveredOpts.messages;
        return (async function* () {
          yield { type: 'text-delta', delta: 'The primary analytics service uses PostgreSQL-5432 with streaming WAL archiving.' };
          yield { type: 'finish', reason: 'completed' };
        })();
      },
    );
    for await (const _chunk of completedRun.stream) {
      // consume full completed stream
    }

    const injectedTurn2 = capturedCompleteMessages.find((m) => m?.source?.kind === 'auto-recall');
    assert.ok(injectedTurn2, 'Turn 2 must inject structured auto-recall');
    assert.match(messageText(injectedTurn2), /PostgreSQL-5432/);

    // Wait for async fire-and-forget recall.confirm RPC + SQLite reinforcement.
    await waitUntil(() => confirmCalls.length >= 1, {
      timeoutMs: 5000,
      intervalMs: 25,
      label: 'recall.confirm RPC after completed stream',
    });
    assert.equal(confirmCalls.length, 1);
    assert.equal(confirmCalls[0].result?.confirmed, true, `recall.confirm result: ${JSON.stringify(confirmCalls[0].result)}`);
    assert.ok(confirmCalls[0].params.mem_ids.includes(factMemId));

    const dynamicsAfterConfirm = querySqliteReadOnly(
      dbPath,
      'SELECT passive_hit_count, passive_hit_day, half_life_days FROM memory_dynamics WHERE mem_id = ?',
      [factMemId],
    )[0];
    assert.equal(dynamicsAfterConfirm.passive_hit_count, 1);
    assert.ok(dynamicsAfterConfirm.passive_hit_day, 'passive_hit_day must be recorded after recall.confirm');
    assert.ok(
      dynamicsAfterConfirm.half_life_days > dynamicsBefore.half_life_days,
      'half_life_days must increase after confirmed delivery reinforcement',
    );

    // -------------------------------------------------------------------------
    // 4. Active Tool dsh_memory_search + Permanent Erasure + Stale Tool Scrubbing
    // -------------------------------------------------------------------------
    const searchTool = host.tools.get('dsh_memory_search');
    assert.ok(searchTool, 'dsh-auto-recall must register real dsh_memory_search tool');

    const session2Messages = [];
    const session2 = {
      id: 'e2e-active-tool-session',
      surface: { replaceGeneration: 1 },
      deriveMessages: () => session2Messages.slice(),
    };

    // Use a neutral turn so L0 semantic auto-recall does not already pre-inject Redis-6379
    // before the model invokes dsh_memory_search (which deduplicates already-injected IDs).
    const toolTurnUser = {
      id: 'tool-turn-1',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'Let us verify our deployment checklist item by item.' }],
      timestamp: Date.now() + 2000,
    };
    session2Messages.push(toolTurnUser);

    // Run pre-step first so active-tool binds to the live turn request.
    await host.runPreStep({
      session: session2,
      sessionId: session2.id,
      turn: 1,
      step: 1,
      messages: [toolTurnUser],
      decision: { messages: [toolTurnUser], sessionId: session2.id },
    });

    const toolCallId = 'tc-redis-lookup-1';
    const toolResult = await searchTool.execute(
      { query: 'Redis-6379' },
      { session: session2, sessionId: session2.id, turn: 1, callId: toolCallId },
    );
    assert.equal(toolResult.status, 'found', `dsh_memory_search returned: ${JSON.stringify(toolResult)}`);
    assert.ok(Array.isArray(toolResult.evidence) && toolResult.evidence.length >= 1);
    assert.ok(
      toolResult.evidence.some((ev) => String(ev.text || '').includes('Redis-6379')),
      'dsh_memory_search must return live Redis-6379 match from real worker_v2.py',
    );

    const renderedBlocks = searchTool.output.render({ query: 'Redis-6379' }, toolResult);
    const renderedToolText = renderedBlocks.map((b) => b.text).join('\n');
    assert.match(renderedToolText, /Redis-6379/);

    // Record the assistant tool-call + tool-result messages in conversation history.
    const assistantToolCallMsg = {
      id: 'tool-turn-1-call',
      role: 'assistant',
      content: [{ type: 'tool-call', id: toolCallId, toolName: 'dsh_memory_search', input: { query: 'Redis-6379' } }],
    };
    const toolResultMsg = {
      id: 'tool-turn-1-result',
      role: 'tool',
      toolName: 'dsh_memory_search',
      toolCallId,
      content: [
        {
          type: 'tool-result',
          toolName: 'dsh_memory_search',
          toolCallId,
          output: { type: 'text', value: renderedToolText },
        },
      ],
    };
    const assistantReplyMsg = {
      id: 'tool-turn-1-reply',
      role: 'assistant',
      content: [{ type: 'text', text: 'The cache cluster runs on Redis-6379.' }],
    };

    // Before forget, the active dsh_memory_search result in the current turn is preserved & confirmed.
    let preForgetMessages = null;
    const preForgetStream = host.runLlmStream(
      { sessionId: session2.id, messages: [toolTurnUser, assistantToolCallMsg, toolResultMsg] },
      (deliveredOpts) => {
        preForgetMessages = deliveredOpts.messages;
        return (async function* () {
          yield { type: 'text-delta', delta: 'The cache cluster runs on Redis-6379.' };
          yield { type: 'finish', reason: 'completed' };
        })();
      },
    );
    for await (const _chunk of preForgetStream.stream) {
      // consume stream
    }
    const liveToolMsg = preForgetMessages.find((m) => m.role === 'tool' && m.toolCallId === toolCallId);
    assert.ok(liveToolMsg, 'current-turn tool result must be preserved prior to forget');
    assert.match(
      String(liveToolMsg.content.find((b) => b.type === 'tool-result')?.output?.value || ''),
      /Redis-6379/,
    );
    await waitUntil(() => confirmCalls.some((c) => c.params.mem_ids?.includes(redisMemId)), {
      timeoutMs: 5000,
      intervalMs: 25,
      label: 'active dsh_memory_search recall.confirm',
    });
    const activeConfirm = confirmCalls.find((c) => c.params.mem_ids?.includes(redisMemId));
    assert.equal(activeConfirm.result?.confirmed, true);

    session2Messages.push(assistantToolCallMsg, toolResultMsg, assistantReplyMsg);
    host.emit('session/event', session2, { type: 'turn/end', turn: 1, data: { reason: 'completed' } }, false);

    // Permanent erasure: retire_preview -> forget via panel HTTP RPC.
    const epochBeforeForget = workerService.getForgetEpoch();
    const overviewForGen = await rpcOk(host.baseUrl, 'overview', {});
    const preview = await rpcOk(host.baseUrl, 'retire_preview', {
      target_type: 'memory',
      target_key: String(redisMemId),
      index_generation: overviewForGen.index_generation,
    });
    assert.ok(preview.target_revision, 'retire_preview must return target_revision');

    const forgetRes = await rpcOk(host.baseUrl, 'forget', {
      target_type: 'memory',
      target_key: String(redisMemId),
      target_revision: preview.target_revision,
      index_generation: preview.index_generation,
    });
    assert.equal(forgetRes.forgetEpoch, epochBeforeForget + 1);
    assert.equal(workerService.getForgetEpoch(), epochBeforeForget + 1);

    // Verify SSE broadcast forget event to the real connected client.
    const forgetSse = await sse.waitForEvent(
      (e) => e.event === 'mood' && e.data?.reason === 'forget' && e.data?.forgetEpoch === epochBeforeForget + 1,
      5000,
      'SSE forget broadcast',
    );
    assert.equal(forgetSse.data.forgetEpoch, epochBeforeForget + 1);

    // Verify search returns 0 hits for the forgotten memory.
    const searchAfterForget = await rpcOk(host.baseUrl, 'search', { q: 'Redis-6379' });
    assert.equal(searchAfterForget.items.length, 0);

    // Verify re-creating identical text fails with permanently_forgotten.
    const recreateRes = await postPanelRpc(host.baseUrl, 'edit', {
      subject: 'Redis-6379',
      text: redisText,
      kind: 'fact',
    });
    assert.equal(recreateRes.status, 200);
    assert.equal(recreateRes.json?.result?.ok, false);
    assert.match(String(recreateRes.json?.result?.error?.message || ''), /permanently_forgotten/);

    // Subsequent turn (agent/pre-step + llm/stream) scrubs the earlier dsh_memory_search tool message!
    const followUpUser = {
      id: 'tool-turn-2',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'What else should we check about the cluster?' }],
      timestamp: Date.now() + 4000,
    };
    session2Messages.push(followUpUser);

    await host.runPreStep({
      session: session2,
      sessionId: session2.id,
      turn: 2,
      step: 1,
      messages: session2Messages.slice(),
      decision: { messages: session2Messages.slice(), sessionId: session2.id },
    });

    let scrubbedMessages = null;
    const scrubRun = host.runLlmStream(
      { sessionId: session2.id, messages: session2Messages.slice() },
      (deliveredOpts) => {
        scrubbedMessages = deliveredOpts.messages;
        return (async function* () {
          yield { type: 'text-delta', delta: 'Let us review the remaining cluster configuration.' };
          yield { type: 'finish', reason: 'completed' };
        })();
      },
    );
    for await (const _chunk of scrubRun.stream) {
      // consume stream
    }

    assert.ok(Array.isArray(scrubbedMessages));
    const scrubbedToolMsg = scrubbedMessages.find((m) => m.role === 'tool' && m.toolCallId === toolCallId);
    assert.ok(scrubbedToolMsg, 'earlier tool message must remain structurally present');
    const scrubbedBlock = scrubbedToolMsg.content.find((b) => b.type === 'tool-result');
    assert.equal(scrubbedBlock?.output?.value, '[memory result expired]');
    assert.ok(!JSON.stringify(scrubbedToolMsg).includes('Redis-6379'), 'forgotten plaintext must be completely scrubbed');

    // Verify recall_traces endpoint exposes traces while public and hides them when private.
    const publicTraces = await rpcOk(host.baseUrl, 'recall_traces', {});
    assert.ok(Array.isArray(publicTraces.traces) && publicTraces.traces.length >= 1);

    // -------------------------------------------------------------------------
    // 5. Privacy / No-Trace Isolation
    // -------------------------------------------------------------------------
    // Create a pending proposal first so redaction proves non-empty data is actually hidden.
    await rpcOk(host.baseUrl, 'hot_propose', {
      target_file: 'MEMORY.md',
      new_text: `${initialMemoryMd}\n§\n\n## Pending\nTemporary draft note.\n`,
      reason: 'Verify privateMode redaction hides pending proposals',
    });
    const unredactedProps = await rpcOk(host.baseUrl, 'hot_proposals', { status: 'pending' });
    assert.ok(unredactedProps.proposals.length >= 1);

    const privOn = await rpcOk(host.baseUrl, 'auto_recall_config', { privateMode: true });
    assert.equal(privOn.config.privateMode, true);

    await sse.waitForEvent(
      (e) => e.event === 'mood' && e.data?.reason === 'private_mode' && e.data?.privateMode === true,
      5000,
      'SSE private_mode event',
    );

    const redactedProps = await rpcOk(host.baseUrl, 'hot_proposals', { status: 'pending' });
    assert.deepEqual(redactedProps.proposals, []);
    assert.equal(redactedProps.redacted, true);

    const redactedOplog = await rpcOk(host.baseUrl, 'oplog', { limit: 20 });
    assert.deepEqual(redactedOplog.entries, []);
    assert.equal(redactedOplog.redacted, true);

    const redactedSearch = await rpcOk(host.baseUrl, 'search', { q: 'PostgreSQL-5432' });
    assert.deepEqual(redactedSearch.items, []);
    assert.equal(redactedSearch.redacted, true);

    const redactedTraces = await rpcOk(host.baseUrl, 'recall_traces', {});
    assert.deepEqual(redactedTraces.traces, []);

    // Run agent/pre-step + llm/stream while privateMode=true -> must skip recall completely.
    const privSessionMsgs = [];
    const privSession = {
      id: 'e2e-private-session',
      replaceGeneration: 1,
      deriveMessages: () => privSessionMsgs.slice(),
    };
    const privUser = {
      id: 'priv-turn-1',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'What port does PostgreSQL-5432 analytics service use?' }],
      timestamp: Date.now() + 6000,
    };
    privSessionMsgs.push(privUser);

    await host.runPreStep({
      session: privSession,
      sessionId: privSession.id,
      turn: 1,
      step: 1,
      messages: [privUser],
      decision: { messages: [privUser], sessionId: privSession.id },
    });

    let privateStreamMessages = null;
    const privateRun = host.runLlmStream(
      { sessionId: privSession.id, messages: [privUser] },
      (deliveredOpts) => {
        privateStreamMessages = deliveredOpts.messages;
        return (async function* () {
          yield { type: 'text-delta', delta: 'Private mode reply.' };
          yield { type: 'finish', reason: 'completed' };
        })();
      },
    );
    for await (const _chunk of privateRun.stream) {
      // consume stream
    }
    assert.equal(
      privateStreamMessages.some((m) => m?.source?.kind === 'auto-recall'),
      false,
      'privateMode=true must skip recall injection completely',
    );

    // Also verify noTraceMode isolation (no recall injection, no trace recorded, worker writes skipped).
    const noTraceOn = await rpcOk(host.baseUrl, 'auto_recall_config', { privateMode: false, noTraceMode: true });
    assert.equal(noTraceOn.config.noTraceMode, true);
    const tracesBeforeNoTrace = autoRecallApi.getRecentTraces().length;

    const noTraceProps = await rpcOk(host.baseUrl, 'hot_proposals', { status: 'pending' });
    assert.deepEqual(noTraceProps.proposals, []);
    assert.equal(noTraceProps.redacted, true);

    const noTraceTurnSkip = await workerService.call('memory.turn', {
      session_id: 'e2e-notrace-session',
      turn_id: 'nt-1',
      text: 'Do not trace PostgreSQL-5432 notes',
      source_kind: 'user',
    });
    assert.equal(noTraceTurnSkip.skipped, 'no_trace_mode');
    assert.equal(autoRecallApi.getRecentTraces().length, tracesBeforeNoTrace);

    // -------------------------------------------------------------------------
    // 6. Clean Teardown (worker exit + Windows temp dir removal with ZERO EBUSY/EPERM)
    // -------------------------------------------------------------------------
    sse.close();
    sse = null;

    const disposeStart = Date.now();
    await host.dispose();
    const disposeMs = Date.now() - disposeStart;
    hostDisposed = true;
    // Worker must exit gracefully on stdin EOF (allow slightly longer when terminating GPU llama-server children).
    const maxDisposeMs = LIVE_GPU ? 12_000 : 5_000;
    assert.ok(disposeMs < maxDisposeMs, `Expected graceful worker exit < ${maxDisposeMs}ms, took ${disposeMs}ms`);

    if (LIVE_GPU) {
      // Verify zero orphan GPU child subprocesses (llama-server & reranker_service.py) remain after clean teardown.
      for (const [label, pid] of [['embed llama-server', liveEmbedPid], ['reranker_service.py', liveRerankPid]]) {
        await waitUntil(
          () => {
            try {
              process.kill(pid, 0);
              return false;
            } catch (err) {
              return err?.code === 'ESRCH';
            }
          },
          { timeoutMs: 5_000, intervalMs: 100, label: `${label} PID ${pid} terminated` },
        );
      }
    }

    await assert.rejects(
      () => workerService.call('health.status', {}),
      /disposed|unavailable/i,
    );

    // Diagnostic lock files must be cleaned up on dispose.
    if (fs.existsSync(diagDir)) {
      const remainingLocks = fs.readdirSync(diagDir).filter((f) => f.endsWith('.lock'));
      assert.deepEqual(remainingLocks, []);
    }

    // Must remove cleanly on the first attempt with zero file handle leaks on Windows.
    fs.rmSync(tmpDir, { recursive: true, force: true });
    assert.equal(fs.existsSync(tmpDir), false);
  } finally {
    sse?.close();
    if (!hostDisposed) {
      try { await host.dispose(); } catch {}
    }
    if (fs.existsSync(tmpDir)) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
});

test('full-stack E2E: reverse plugin load order (dsh-auto-recall before dsh-memory-panel)', async () => {
  const panelMod = await importFile(PANEL_ENTRY);
  const autoRecallMod = await importFile(AUTO_RECALL_ENTRY);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-mem-e2e-order-'));
  const dbPath = path.join(tmpDir, 'mem_v2.sqlite');
  const hotDir = path.join(tmpDir, 'runtime');
  const diagDir = path.join(tmpDir, 'diag-locks');
  fs.mkdirSync(hotDir, { recursive: true });

  const host = await createCordisHost();
  let hostDisposed = false;
  try {
    // Mount dsh-auto-recall FIRST, then dsh-memory-panel.
    autoRecallMod.apply(host.ctx, {
      enabled: true,
      activeRecallEnabled: true,
      retrieval_profile: 'c1_live',
      hotDir,
      cloudEnabled: false,
    });
    panelMod.apply(host.ctx, {
      dbPath,
      hotDir,
      diagDir,
      sandbox: true,
      retrieval_profile: 'c1_live',
      cloudEnabled: false,
      prewarmModels: false,
      gpu_allowed: false,
    });

    const workerService = host.ctx.get('dshMemoryWorker');
    await waitUntil(
      async () => {
        const res = await postPanelRpc(host.baseUrl, 'overview', {});
        const val = res.json?.result?.value;
        return res.status === 200 && val?.state === 'READY' && val?.audit?.ok === true && !workerService.isForgetFrozen()
          ? val
          : null;
      },
      { timeoutMs: LIVE_GPU ? 90_000 : 20_000, intervalMs: 100, label: 'reverse-order worker READY' },
    );

    await rpcOk(host.baseUrl, 'edit', {
      subject: 'Kafka-9092',
      text: 'Event streaming pipeline connects to Kafka-9092 broker cluster.',
      kind: 'fact',
    });

    const userMsg = {
      id: 'rev-u1',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'Which broker port does Kafka-9092 use?' }],
      timestamp: Date.now(),
    };
    const session = {
      id: 'e2e-reverse-order',
      surface: { replaceGeneration: 0 },
      deriveMessages: () => [userMsg],
    };

    await host.runPreStep({
      session,
      sessionId: session.id,
      turn: 1,
      step: 1,
      messages: [userMsg],
      decision: { messages: [userMsg], sessionId: session.id },
    });

    let delivered = null;
    const run = host.runLlmStream(
      { sessionId: session.id, messages: [userMsg] },
      (opts) => {
        delivered = opts.messages;
        return (async function* () {
          yield { type: 'text-delta', delta: 'Kafka-9092 broker cluster.' };
          yield { type: 'finish', reason: 'completed' };
        })();
      },
    );
    for await (const _chunk of run.stream) {
      // consume stream
    }
    const recalled = delivered.find((m) => m?.source?.kind === 'auto-recall');
    assert.ok(recalled, 'deferred dshMemoryWorker injection must wire recall when auto-recall loads first');
    assert.match(messageText(recalled), /Kafka-9092/);

    await host.dispose();
    hostDisposed = true;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    assert.equal(fs.existsSync(tmpDir), false);
  } finally {
    if (!hostDisposed) {
      try { await host.dispose(); } catch {}
    }
    if (fs.existsSync(tmpDir)) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
});

test('3-plugin real-process E2E: dsh-memory-panel + dsh-auto-recall + dsh-continuity (flush, Loom compaction, capsule & forget-epoch masking)', async () => {
  const panelMod = await importFile(PANEL_ENTRY);
  const autoRecallMod = await importFile(AUTO_RECALL_ENTRY);
  const continuityMod = await importFile(CONTINUITY_ENTRY);
  const { COMPACTION_INSTRUCTION } = await importFile(CONTINUITY_JOURNAL_ENTRY);
  const { MASK: CONTINUITY_MASK } = await importFile(CONTINUITY_PRIVACY_ENTRY);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-mem-3plugin-e2e-'));
  const dbPath = path.join(tmpDir, 'mem_v2.sqlite');
  const hotDir = path.join(tmpDir, 'runtime');
  const diagDir = path.join(tmpDir, 'diag-locks');
  const continuityDir = path.join(tmpDir, 'continuity-data');
  fs.mkdirSync(hotDir, { recursive: true });
  fs.mkdirSync(continuityDir, { recursive: true });

  const host = await createCordisHost();
  let hostDisposed = false;
  let continuityPlugin = null;

  try {
    // Wire host services required by dsh-continuity (sessions, agents, systemPrompt, llm, tokenMeter).
    const sessionsMap = new Map();
    const agentsMap = new Map();
    const promptContexts = [];
    let currentTokens = 10_000;
    let streamTerminal = () => (async function* () {
      yield { type: 'finish', reason: { kind: 'stop' } };
    })();

    host.ctx.provide('sessions', {
      get: (id) => sessionsMap.get(id),
      flush: async () => true,
    });
    host.ctx.provide('agents', {
      get: (id) => agentsMap.get(id),
    });
    host.ctx.provide('systemPrompt', {
      context(entry) {
        promptContexts.push(entry);
        return () => {
          const idx = promptContexts.indexOf(entry);
          if (idx >= 0) promptContexts.splice(idx, 1);
        };
      },
    });
    host.ctx.provide('llm', {
      stream: (opts) => host.runLlmStream(opts, (delivered) => streamTerminal(delivered)).stream,
      resolveModelInfo: async () => ({
        context: { contextWindow: 100_000 },
        defaultMaxTokens: 10_000,
      }),
    });
    host.ctx.provide('tokenMeter', {
      measure: () => ({ totalTokens: currentTokens }),
    });

    // Mount all 3 real plugins against a single real worker_v2.py process.
    panelMod.apply(host.ctx, {
      dbPath,
      hotDir,
      diagDir,
      sandbox: true,
      retrieval_profile: 'c1_live',
      cloudEnabled: false,
      prewarmModels: false,
      gpu_allowed: false,
    });
    autoRecallMod.apply(host.ctx, {
      enabled: true,
      activeRecallEnabled: true,
      retrieval_profile: 'c1_live',
      hotDir,
      cloudEnabled: false,
    });
    continuityPlugin = continuityMod.apply(
      host.ctx,
      {
        mode: 'conservative',
        dataDir: continuityDir,
        ownerTimeZone: 'Asia/Shanghai',
        idleToolPruneEnabled: false,
      },
      {
        isAgentLoopRequest: (opts) => opts?.loop === true,
        createUserMessage: ({ content, source }) => ({ role: 'user', source, content }),
        defineTool: (tool) => tool,
        onAlert: () => {},
      },
    );
    await continuityPlugin.ready;

    const workerService = host.ctx.get('dshMemoryWorker');
    const continuityApi = host.ctx.get('dshContinuity');
    assert.ok(workerService, 'dshMemoryWorker must be provided');
    assert.ok(continuityApi, 'dshContinuity must be provided');
    assert.ok(
      promptContexts.some((c) => c.name === 'dsh-continuity:capsule'),
      'dsh-continuity must register capsule systemPrompt context',
    );
    assert.ok(
      promptContexts.some((c) => c.name === 'dsh-continuity:compaction-authority'),
      'dsh-continuity must register compaction-authority systemPrompt context',
    );

    await waitUntil(
      async () => {
        const res = await postPanelRpc(host.baseUrl, 'overview', {});
        const val = res.json?.result?.value;
        return res.status === 200 && val?.state === 'READY' && val?.audit?.ok === true && !workerService.isForgetFrozen()
          ? val
          : null;
      },
      { timeoutMs: 20_000, intervalMs: 100, label: '3-plugin worker READY' },
    );

    // Seed one fact into real worker_v2.py so we can verify auto-recall & permanent forget-epoch cascade.
    const createdFact = await rpcOk(host.baseUrl, 'edit', {
      subject: 'NATS-4222',
      text: 'Internal telemetry bus publishes metrics to NATS-4222 cluster.',
      kind: 'fact',
    });
    const factId = Number(createdFact.id);
    assert.ok(Number.isSafeInteger(factId) && factId > 0);

    // Create a tracked session with work + daily conversational context.
    const sid = 'e2e-3plugin-session';
    const events = [];
    const surfaceNodes = [];
    const session = {
      id: sid,
      header: {},
      events,
      surface: {
        replaceGeneration: 0,
        contentGeneration: 0,
        get nodes() { return surfaceNodes; },
      },
      get seq() { return events.length; },
      deriveMessages() {
        return surfaceNodes
          .map((seq) => events[seq]?.data)
          .filter((msg) => msg && typeof msg === 'object' && msg.role);
      },
    };
    const agent = { session, id: sid, options: { provider: 'local-llm', model: 'local' } };
    sessionsMap.set(sid, session);
    agentsMap.set(sid, agent);

    const appendEvent = (type, data, meta = {}) => {
      const ev = { type, seq: events.length, data, timestamp: Date.now(), ...meta };
      events.push(ev);
      if (meta.replaced) {
        session.surface.replaceGeneration++;
        surfaceNodes.length = 0;
      }
      if (type === 'user/message' || type === 'assistant/message') {
        surfaceNodes.push(ev.seq);
      }
      host.emit('session/event', session, ev);
      return ev;
    };

    host.emit('agent/created', { agent, source: 'startup' });
    assert.equal(continuityApi.hasPendingCapsule(sid), true);
    continuityPlugin.store.acknowledge(sid, 1, 0, Date.now());
    assert.equal(continuityApi.hasPendingCapsule(sid), false);

    // Turn 1: attested user message with both a commitment and an engineering file path (>= 600 tokens so Loom activates).
    const userMsg1 = {
      id: 'u-3p-1',
      role: 'user',
      source: { kind: 'user' },
      content: [{
        type: 'text',
        text: '我们约好今天在 D:/workspace/server.ts 排查完接口后，明天记得一起复查部署清单。' + '另外我们顺便把网关超时参数和健康检查探针逐项确认清楚。'.repeat(55),
      }],
      timestamp: Date.now(),
    };
    appendEvent('turn/start', { turn: 1 });
    appendEvent('working-directory/change', { cwd: 'D:/workspace' });
    appendEvent('todo/write', { todos: [{ text: '复查 server.ts 部署清单', status: 'in_progress' }] });
    appendEvent('user/message', userMsg1);
    appendEvent('assistant/message', {
      id: 'a-3p-1',
      role: 'assistant',
      source: { kind: 'assistant' },
      content: [{ type: 'text', text: '好的，已经记下 D:/workspace/server.ts 和明天的部署清单复查。' }],
    });
    appendEvent('turn/end', { turn: 1 });

    // Verify real worker_v2.py received continuity.sync_snapshot and persisted to SQLite!
    const snapshotRows = await waitUntil(
      () => {
        const rows = querySqliteReadOnly(
          dbPath,
          'SELECT session_id, source_seq, revision, snapshot_json FROM continuity_snapshots WHERE session_id = ?',
          [sid],
        );
        return rows.length > 0 ? rows : null;
      },
      { timeoutMs: 8_000, intervalMs: 50, label: 'worker_v2 continuity_snapshots sync' },
    );
    assert.equal(snapshotRows[0].session_id, sid);

    // Trigger hard compaction pressure via agent/pre-step -> real continuity.pre_compact_flush!
    currentTokens = 90_000;
    await host.runPreStep({
      agent,
      session,
      sessionId: sid,
      turn: 2,
      step: 1,
      messages: session.deriveMessages(),
      decision: { messages: session.deriveMessages(), sessionId: sid },
    });

    const flushRows = await waitUntil(
      () => {
        const rows = querySqliteReadOnly(
          dbPath,
          'SELECT session_id, window_id, source_seq_to, checkpoint_json FROM continuity_flushes WHERE session_id = ?',
          [sid],
        );
        return rows.length > 0 ? rows : null;
      },
      { timeoutMs: 8_000, intervalMs: 50, label: 'worker_v2 continuity_flushes pre_compact_flush' },
    );
    assert.equal(flushRows[0].session_id, sid);

    // Verify continuity.fetch_enrichment returns the real flushed commitment directly from worker_v2.py.
    const enrichment = await workerService.call('continuity.fetch_enrichment', {
      session_id: sid,
      kind: 'compaction',
      zone: 'normal',
      max_items: 5,
    });
    assert.ok(Array.isArray(enrichment.commitments));
    assert.ok(Array.isArray(enrichment.memories));
    assert.ok(
      enrichment.commitments.length >= 1,
      `standalone continuity.fetch_enrichment must return flushed commitments; got: ${JSON.stringify(enrichment)}`,
    );
    assert.ok(
      enrichment.commitments.some((item) => String(item.text || '').includes('复查部署清单')),
      `flushed commitment text must round-trip via fetch_enrichment; got: ${JSON.stringify(enrichment.commitments)}`,
    );

    // Real llm/stream compaction interception: pass attested session.deriveMessages() so
    // evidenceContext() maps u1 directly to real session.events and validates §ops: add u1!
    const compactOpts = Object.freeze({
      sessionId: sid,
      loop: false,
      purpose: 'compaction',
      provider: 'local-llm',
      model: 'local',
      messages: Object.freeze([
        ...session.deriveMessages(),
        { role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: COMPACTION_INSTRUCTION }] },
      ]),
      signal: new AbortController().signal,
    });

    streamTerminal = () => (async function* () {
      const modelOut = '【此刻】正在排查 server.ts 接口并准备部署复查。\n【近事】等待完成最终清单核对。\n§ops:\nadd u1: 明天记得一起复查部署清单';
      yield { type: 'block-start', index: 0, blockType: 'text' };
      yield { type: 'text-delta', index: 0, text: modelOut };
      yield { type: 'block-end', index: 0, block: { type: 'text', text: modelOut } };
      yield { type: 'usage', usage: { inputTokens: 1500, cacheReadTokens: 1200, outputTokens: 40 } };
      yield { type: 'finish', reason: { kind: 'stop' } };
    })();

    let compactedText = '';
    for await (const chunk of host.ctx.get('llm').stream(compactOpts)) {
      if (chunk.type === 'text-delta') compactedText += chunk.text;
    }
    assert.match(compactedText, /【此刻】/);
    assert.match(compactedText, /\[起\d\d-\d\d\|↻0\].*复查部署清单/);
    assert.doesNotMatch(compactedText, /§ops:|\bu1\b/, 'Loom control trailer must never leak into summary prose');

    // Commit compacted checkpoint replacement -> verify recovery capsule is triggered,
    // continuityPlugin.enrich() populates non-empty enrichment in standalone 3-plugin mode, and capsule renders work fold!
    const checkpointMsg = {
      id: 'cp-3p-1',
      role: 'user',
      source: { kind: 'compact-checkpoint' },
      content: [{ type: 'text', text: `<compacted-summary>\n${compactedText}\n</compacted-summary>` }],
    };
    appendEvent('user/message', checkpointMsg, { replaced: true });
    assert.equal(continuityApi.hasPendingCapsule(sid), true);

    const expectedGen = continuityPlugin.store.trigger(sid)?.pending_gen;
    assert.ok(expectedGen >= 2, `expected new pending_gen after replacement, got ${expectedGen}`);
    const populatedEnrichment = await waitUntil(
      () => {
        const enr = continuityPlugin.live.get(sid)?.enrichment;
        return enr?.gen === expectedGen ? enr.result : null;
      },
      { timeoutMs: 5_000, intervalMs: 25, label: 'dsh-continuity standalone enrich() result' },
    );
    assert.ok(
      Array.isArray(populatedEnrichment.commitments) && populatedEnrichment.commitments.length >= 1,
      `continuityPlugin.enrich() must populate non-empty commitments in standalone 3-plugin mode; got: ${JSON.stringify(populatedEnrichment)}`,
    );
    assert.ok(
      populatedEnrichment.commitments.some((item) => String(item.text || '').includes('复查部署清单')),
      `continuityPlugin.enrich() commitments must include flushed commitment; got: ${JSON.stringify(populatedEnrichment.commitments)}`,
    );

    const capsuleCtx = promptContexts.find((c) => c.name === 'dsh-continuity:capsule');
    const renderedCapsule = capsuleCtx.text({ session, agent });
    assert.match(renderedCapsule, /<!--\s*dsh-memory:continuity-restore\b/);
    assert.match(renderedCapsule, /【工作折页】/);
    assert.match(renderedCapsule, /server\.ts/);

    // Verify dsh-auto-recall + dsh-continuity interop: public turn recalls NATS-4222, restricted turn is skipped!
    currentTokens = 2_000;
    const publicRecallMsg = {
      id: 'u-3p-pub',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: 'What cluster port does NATS-4222 telemetry bus use?' }],
      timestamp: Date.now() + 1000,
    };
    appendEvent('turn/start', { turn: 3 });
    appendEvent('user/message', publicRecallMsg);
    await host.runPreStep({
      agent,
      session,
      sessionId: sid,
      turn: 3,
      step: 1,
      messages: session.deriveMessages(),
      decision: { messages: session.deriveMessages(), sessionId: sid },
    });

    let deliveredWithContinuity = null;
    streamTerminal = (delivered) => {
      deliveredWithContinuity = delivered.messages;
      return (async function* () {
        yield { type: 'text-delta', index: 0, text: 'NATS-4222.' };
        yield { type: 'finish', reason: { kind: 'stop' } };
      })();
    };
    for await (const _chunk of host.ctx.get('llm').stream({
      sessionId: sid,
      loop: true,
      messages: session.deriveMessages(),
    })) {
      // consume stream
    }
    const autoRecalled = deliveredWithContinuity.find((m) => m?.source?.kind === 'auto-recall');
    assert.ok(autoRecalled, 'dsh-auto-recall must recall NATS-4222 while dsh-continuity is active');
    assert.match(messageText(autoRecalled), /NATS-4222/);
    appendEvent('turn/end', { turn: 3 });

    // Permanent erasure via dsh-memory-panel -> governance.js automatically cascades forgetEpoch to dsh-continuity!
    const preForgetOverview = await rpcOk(host.baseUrl, 'overview', {});
    const forgetPreview = await rpcOk(host.baseUrl, 'retire_preview', {
      target_type: 'memory',
      target_key: String(factId),
      index_generation: preForgetOverview.index_generation,
    });
    const forgetRes = await rpcOk(host.baseUrl, 'forget', {
      target_type: 'memory',
      target_key: String(factId),
      target_revision: forgetPreview.target_revision,
      index_generation: forgetPreview.index_generation,
    });
    assert.equal(forgetRes.ok, true);
    assert.ok(workerService.getForgetEpoch() >= 1);

    // Next main llm/stream request containing the pre-forget compact-checkpoint must mask the stale summary!
    let maskedMessages = null;
    streamTerminal = (delivered) => {
      maskedMessages = delivered.messages;
      return (async function* () {
        yield { type: 'text-delta', index: 0, text: 'Continuing cleanly after erasure.' };
        yield { type: 'finish', reason: { kind: 'stop' } };
      })();
    };
    for await (const _chunk of host.ctx.get('llm').stream({
      sessionId: sid,
      loop: true,
      messages: [checkpointMsg, publicRecallMsg],
    })) {
      // consume stream
    }
    const maskedCheckpoint = maskedMessages.find((m) => m?.source?.kind === 'compact-checkpoint');
    assert.ok(maskedCheckpoint, 'compact-checkpoint slot must remain structurally intact');
    assert.equal(
      messageText(maskedCheckpoint),
      CONTINUITY_MASK,
      'stale pre-forget compacted summary must be masked after memory.forget advances forgetEpoch',
    );

    // Clean teardown of all 3 plugins + worker_v2.py with zero Windows file handle leaks.
    await continuityPlugin.close();
    continuityPlugin = null;
    await host.dispose();
    hostDisposed = true;
    fs.rmSync(tmpDir, { recursive: true, force: true });
    assert.equal(fs.existsSync(tmpDir), false);
  } finally {
    if (continuityPlugin) {
      try { await continuityPlugin.close(); } catch {}
    }
    if (!hostDisposed) {
      try { await host.dispose(); } catch {}
    }
    if (fs.existsSync(tmpDir)) {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  }
});
