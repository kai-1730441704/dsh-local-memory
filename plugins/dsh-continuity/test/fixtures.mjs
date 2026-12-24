import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative } from 'node:path';
import { apply } from '../src/index.js';

export function temporaryDirectory(t, dispose = async () => {}) {
  const testDir = tmpdir();
  const dir = mkdtempSync(join(testDir, '.continuity-test-'));
  t.after(async () => {
    try { await dispose(); } finally {
      const subpath = relative(testDir, dir);
      assert.ok(subpath.startsWith('.continuity-test-') && !isAbsolute(subpath) && !subpath.includes('..'));
      rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 30 });
    }
  });
  return dir;
}

export function mockHost() {
  const hooks = new Map();
  const services = new Map();
  const sessions = new Map();
  const agents = new Map();
  const alerts = [];
  const prompt = [];
  const tools = new Map();
  const ctx = {
    get: (key) => services.get(key),
    provide: (key, value) => services.set(key, value),
    on(event, handler, options) {
      const item = { handler, options };
      const items = hooks.get(event) ?? [];
      hooks.set(event, items);
      if (options?.prepend) items.unshift(item);
      else items.push(item);
      return () => items.splice(items.indexOf(item), 1);
    },
    inject(keys, attach) {
      assert.ok(keys.every((key) => services.has(key)));
      const cleanup = [];
      attach({
        ...Object.fromEntries(keys.map((key) => [key, services.get(key)])),
        on: ctx.on,
        effect(setup) { cleanup.push(setup()); },
      });
      return { dispose() { for (const fn of cleanup) fn(); } };
    },
  };
  let flush = async () => true;
  const systemPrompt = { context(value) { prompt.push(value); return () => prompt.splice(prompt.indexOf(value), 1); } };
  const emit = (event, ...args) => Promise.all((hooks.get(event) ?? []).map(({ handler }) => handler(...args)));
  const waterfall = (event, payload, end) => {
    const handlers = (hooks.get(event) ?? []).map(({ handler }) => handler);
    const next = () => handlers.length ? handlers.shift()(payload, next) : end(payload);
    return next();
  };
  const llm = {
    stream: (options) => waterfall('llm/stream', options, () => response([{ type: 'finish', reason: { kind: 'stop' } }])),
    resolveModelInfo: async () => ({ context: { contextWindow: 1_000_000 }, defaultMaxTokens: 50_000 }),
  };
  for (const [key, value] of Object.entries({
    agents: { get: (id) => agents.get(id) },
    sessions: { get: (id) => sessions.get(id), flush: (session) => flush(session) },
    systemPrompt, llm,
    tools: { register(tool) { tools.set(tool.name, tool); return () => tools.delete(tool.name); } },
  })) ctx.provide(key, value);
  return {
    ctx, alerts, prompt, emit, waterfall, hooks, tools,
    setFlush(fn) { flush = fn; },
    setTokens(tokens) { ctx.provide('tokenMeter', { measure: () => ({ totalTokens: tokens }) }); },
    makeSession(id = 'one', header = {}, restored = []) {
      const events = [...restored];
      const session = { id, header, events, surface: { replaceGeneration: 0 }, get seq() { return events.length; } };
      const agent = { session, id, options: { provider: 'local-llm', model: 'local' } };
      sessions.set(id, session);
      agents.set(id, agent);
      return {
        session, agent,
        created: (source = 'startup') => emit('agent/created', { agent, source }),
        append(type, data, meta = {}) {
          const event = { type, seq: events.length, data, ...meta };
          events.push(event);
          if (meta.surfaceOp === 'replace' || meta.surfaceOp?.op === 'replace' || meta.replaced) ++session.surface.replaceGeneration;
          void emit('session/event', session, event);
          return event;
        },
        options(messages, extra = {}) {
          return Object.freeze({ sessionId: id, loop: true, provider: 'local-llm', model: 'local',
            messages: Object.freeze(messages), signal: new AbortController().signal, ...extra });
        },
      };
    },
  };
}

export function message(role, text, source = { kind: role }) {
  return Object.freeze({ role, source, content: Object.freeze([{ type: 'text', text }]) });
}

export async function* response(chunks) {
  yield* chunks;
}

export async function drain(stream) {
  for await (const chunk of stream) void chunk;
}

export async function fixture(t, config = {}, dependencies = {}) {
  const host = mockHost();
  let plugin;
  const dir = temporaryDirectory(t, () => plugin?.close());
  plugin = apply(host.ctx, { mode: 'conservative', dataDir: dir, ...config }, {
    isAgentLoopRequest: (options) => options.loop,
    createUserMessage: ({ content, source }) => message('user', content[0].text, source),
    defineTool: (tool) => tool,
    onAlert: (text) => host.alerts.push(text),
    ...dependencies,
  });
  await plugin.ready;
  return { ...host, dir, plugin, api: host.ctx.get('dshContinuity') };
}
