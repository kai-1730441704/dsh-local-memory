import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { ALLOWED_WORKING_ZONES, dialogue, dialogueText, isHumanMessage, language, publicRecord, safeText } from './sanitizer.js';
import { CONTINUITY_POLICY } from './policy-tuning.js';

export async function runtimeModule(name, root) {
  try {
    return await import(name);
  } catch (error) {
    if (error.code !== 'ERR_MODULE_NOT_FOUND' || !root) throw error;
    return createRequire(join(root, 'package.json'))(name);
  }
}

export const service = (ctx, key) => typeof ctx.get === 'function' ? ctx.get(key) : ctx[key];
export const rawService = (value) => value?.[Symbol.for('cordis.original')] ?? value;
export const scopeSessionId = (context) => context?.session?.id ?? context?.agent?.session?.id ?? context?.agent?.id
  ?? (typeof context?.scope === 'string' ? context.scope : context?.scope?.session?.id ?? context?.scope?.id);
export const sessionSubagent = (session, agent) => session?.header?.origin === 'subagent'
  || session?.header?.delegationDepth > 0 || agent?.delegationDepth > 0 || agent?.options?.delegationDepth > 0;

export function eventsSince(session, seq = 0) {
  return session.snapshotEvents?.(seq) ?? session.events?.slice(seq) ?? [];
}

export function eventFieldsMatch(event, predicate, message = eventMessage(event?.data)) {
  const raw = event?.data?.message;
  const matches = x => predicate(x) || predicate(x?.meta) || predicate(x?.source) || predicate(x?.meta?.source);
  return matches(event) || matches(event?.data) || matches(message)
    || Array.isArray(message?.content) && message.content.some(matches)
    || raw !== message && (matches(raw) || Array.isArray(raw?.content) && raw.content.some(matches));
}

export function protectedEvent(event) {
  return eventFieldsMatch(event, entry => entry?.noTraceMode === true || entry?.noTrace === true || entry?.no_trace_mode === true
    || entry?.no_trace === true || entry?.privateMode === true || entry?.private_mode === true || entry?.excluded === true);
}

// Hash only the new tail on a live checkpoint. A cold reader independently
// reconstructs the same prefix, substituting sequence numbers for protected events.
export function prefixStamp(record, through) {
  if (!record.prefix || record.prefix.seq > through) {
    record.prefix = { seq: -1, hash: createHash('sha256') };
  }
  const prefix = record.prefix;
  if (prefix.seq < through) {
    for (const event of eventsSince(record.session, prefix.seq + 1)) {
      if (event.seq > through) break;
      if (event.seq <= prefix.seq) continue;
      const value = record.excluded.has(event.seq) || protectedEvent(event) ? [event.seq] : [event.seq, event.type, event.time,
        event.data, replaceOp(event)];
      prefix.hash.update(JSON.stringify(value)).update('\n');
      prefix.seq = event.seq;
    }
  }
  return prefix.hash.copy().digest('hex');
}

export function replaceOp(event) {
  const meta = event.surfaceOp ?? event.surface?.op ?? event.meta?.surfaceOp ?? event.data?.surfaceOp;
  return typeof meta === 'string' ? meta : meta?.op;
}

export const eventMessage = (data) => data?.message ?? data;
export function assistantCompleted(data) {
  if (data?.interrupted || data?.aborted || data?.message?.aborted || data?.message?.interrupted) return false;
  const stream = data?.stream;
  const terminal = Array.isArray(stream) ? stream.findLast((entry) => (entry?.chunk ?? entry)?.type === 'finish') : stream;
  const finish = terminal?.chunk ?? terminal;
  return ![finish?.reason?.kind, finish?.finishReason, data?.finish?.reason?.kind, data?.finish, data?.stopReason]
    .some((reason) => ['error', 'aborted', 'max-tokens', 'interrupted'].includes(reason?.kind ?? reason));
}

export function compactionInfo(data = {}, event) {
  const range = data.shadowedRange ?? event?.surfaceOp;
  const start = range?.start ?? range?.startSeq;
  const end = range?.end ?? range?.endSeq;
  const shadowedRange = Number.isSafeInteger(start) && Number.isSafeInteger(end) ? { start, end } : undefined;
  return { compactionId: safeText(data.compactionId, 90), provider: safeText(data.provider, 80),
    model: safeText(data.model, 80), shadowedRange };
}

export function publicWorkingState(state = {}) {
  return {
    cwd: safeText(state.cwd, 150),
    channel: safeText(state.channel, 32) || 'web',
    focus: safeText(state.focus),
    lastUser: state.userLocalOnly ? '' : safeText(state.lastUser),
    lastAssistant: state.assistantLocalOnly ? '' : safeText(state.lastAssistant),
    constraints: (state.constraints ?? []).slice(-4).map((text) => safeText(text, 160)).filter(Boolean),
    paths: (state.paths ?? []).slice(-6).map((text) => safeText(text, 160)).filter(Boolean),
    todos: workingTodos(state.todos ?? []),
  };
}

export function workText(text) {
  return /(?:[A-Za-z]:[\\/]|(?:^|\s)(?:\/|\.{1,2}\/)\S+|\.(?:js|mjs|ts|py|css|html|json|sql|cpp|java|rs)\b|代码|编程|编译|调试|接口|数据库|工作目录|路由|项目|脚本|单测|报错|修复|部署|任务清单|\b(?:code|debug|build|patch|repository|router|project|commit|tests?|npm|git|sql|api|todo|directory|workspace)\b)/iu.test(text ?? '');
}

export const freshWork = (at, now) => Number.isFinite(at) && now >= at && now - at < CONTINUITY_POLICY.workFocusTtlMs;
export const DIALOGUE_TTL_MS = 48 * 60 * 60 * 1000;
export const freshDialogue = (at, now) => Number.isFinite(at) && now >= at && now - at < DIALOGUE_TTL_MS;

// The worker receives publicWorkingState only. Local restore additionally needs
// the complete last exchange, its provenance and the original work timestamps.
export function localWorkingState(state = {}, now = Date.now()) {
  const current = {
    ...publicWorkingState(state),
    lastUser: dialogueText(state.lastUser),
    lastAssistant: dialogueText(state.lastAssistant),
    workMode: state.workMode === true,
  };
  for (const key of ['lastWorkAt', 'cwdAt', 'focusAt', 'pathsAt', 'todosAt', 'lastUserAt', 'lastAssistantAt',
    'userLocalOnly', 'assistantLocalOnly', 'userWork', 'assistantWork', 'lastSpeaker']) {
    if (state[key] != null) current[key] = state[key];
  }
  expireWork(current, now);
  return current;
}

export function expireWork(state, now) {
  if (state.lastUserAt != null && !freshDialogue(state.lastUserAt, now)) {
    state.lastUser = '';
    delete state.lastUserAt;
    delete state.userLocalOnly;
    delete state.userWork;
  }
  if (state.lastAssistantAt != null && !freshDialogue(state.lastAssistantAt, now)) {
    state.lastAssistant = '';
    delete state.lastAssistantAt;
    delete state.assistantLocalOnly;
    delete state.assistantWork;
  }
  if (freshWork(state.lastWorkAt, now)) return;
  if (state.userWork || (!state.userLocalOnly && workText(state.lastUser))) {
    state.lastUser = '';
    delete state.lastUserAt;
  }
  if (state.assistantWork || (!state.assistantLocalOnly && workText(state.lastAssistant))) {
    state.lastAssistant = '';
    delete state.lastAssistantAt;
  }
  if (state.workMode || workText(state.focus) || !freshWork(state.focusAt, now)) {
    state.focus = '';
    delete state.focusAt;
  }
  state.cwd = '';
  state.paths = [];
  state.todos = [];
  state.constraints = (state.constraints ?? []).filter(text => !workText(text));
  state.workMode = false;
  for (const key of ['lastWorkAt', 'cwdAt', 'pathsAt', 'todosAt']) delete state[key];
}

function todoStatus(value) {
  if (['completed', 'done', 'closed', 'cancelled'].includes(value)) return 'done';
  return value === 'in_progress' ? value : 'pending';
}

function isAllowedMeta(entry) {
  if (!publicRecord(entry)) return false;
  if (entry?.zone != null && !ALLOWED_WORKING_ZONES.has(entry.zone)) return false;
  return true;
}

function workingTodos(todos) {
  return todos.flatMap((item) => {
    const allowed = isAllowedMeta(item) && isAllowedMeta(item?.meta) && isAllowedMeta(item?.source);
    const text = allowed && safeText(item?.text ?? item?.content ?? item?.description, 160);
    return text ? [{ text, status: todoStatus(item.status) }] : [];
  }).sort((a, b) => Number(a.status === 'done') - Number(b.status === 'done')).slice(0, 5);
}

const CONSTRAINT = /(?:^|[。.!?！？\n])\s*(?:必须|不要|禁止|只(?:能|允许)|请勿|务必|must\b|do not\b|never\b|only\b)/iu;
const COMMITMENT = /^(?:我(?:会|来|答应|保证)|我们(?:约好|说好)|i(?:'ll| will| promise to)\b|we agreed to\b)/iu;
const PATH_FIELD = /^(?:path|paths|file|files|filePath|file_path|target|source|directory|cwd|workdir)$/iu;
const cappedTail = (items, value, max) => [...items.filter((item) => item !== value), value].slice(-max);

function parseToolArgs(data) {
  const args = data.arguments ?? data.args;
  if (typeof args !== 'string') return args;
  if (args.length > 8192) return;
  try { return JSON.parse(args); } catch {}
}

export function foldWorkingEvent(record, event, { channel = 'web', now, privateMode, shielded = false }) {
  if (privateMode || protectedEvent(event)) return;
  const data = event.data ?? {};
  const state = record.state;
  const at = Number.isFinite(event.time) ? Math.min(now, event.time) : now;
  expireWork(state, at);
  const markWork = (key) => {
    state[key + 'At'] = state.lastWorkAt = at;
    state.workMode = true;
  };
  if (event.type === 'user/message' || event.type === 'assistant/message') {
    const message = eventMessage(data);
    const user = event.type === 'user/message';
    if (user ? !isHumanMessage(message, data) : !assistantCompleted(data)) return;
    const entry = dialogue(message, data, event);
    if (!entry) return;
    const { text } = entry;
    const cleaned = text.replace(/\p{Cf}/gu, '');
    if (!user && /^<no_op(?:\s*\/)?>/iu.test(cleaned.replace(/<(think|reasoning)\b[^>]*>[\s\S]*?(?:<\/\1>|$)/giu, '').trim())) return;
    const localOnly = shielded;
    const work = entry.work || workText(text) || (!user && state.workMode);
    state.lastSpeaker = user ? 'user' : 'assistant';
    if (user) {
      state.channel = safeText(channel, 32) || 'web';
      state.lastUser = text;
      state.lastUserAt = at;
      state.userLocalOnly = localOnly;
      state.userWork = work;
      state.workMode = work;
      state.focus = localOnly ? '' : safeText(text);
      if (work) markWork('focus');
      else if (state.focus) state.focusAt = at;
      else delete state.focusAt;
      if (!localOnly && CONSTRAINT.test(text)) state.constraints = cappedTail(state.constraints, state.focus, 4);
    } else {
      state.lastAssistant = text;
      state.lastAssistantAt = at;
      state.assistantLocalOnly = localOnly;
      state.assistantWork = work;
      if (work) state.lastWorkAt = at;
    }
    const lang = language(text);
    if (lang !== 'other' && (user || record.baseline === 'other')) record.baseline = lang;
    const window = record.window;
    window.updatedAt = at;
    const item = { text: localOnly ? text : safeText(text), zone: localOnly ? 'local' : 'normal', at, work };
    if (localOnly) window.summary = undefined;
    else if (user || !window.summary) window.summary = item;
    if ((user && COMMITMENT.test(text)) || data.commitment === true) {
      window.commitments = [
        { ...item, open: !['closed', 'done', 'fulfilled', 'cancelled'].includes(data.status) },
        ...window.commitments.filter((entry) => entry.text !== item.text),
      ].slice(0, 8);
    }
    return;
  }

  // Only explicit work metadata belongs in the path and task lists.
  if (![data, data.meta, data.source].every(isAllowedMeta)) return;
  if (event.type === 'working-directory/change') {
    const cwd = safeText(data.cwd, 150);
    if (cwd) { state.cwd = cwd; markWork('cwd'); }
    return;
  }
  const setTodos = (todos) => {
    if (!Array.isArray(todos)) return;
    state.todos = workingTodos(todos);
    markWork('todos');
  };
  if (event.type === 'todo/write') return setTodos(data.todos);
  if (event.type !== 'tool/call') return;
  const args = parseToolArgs(data);
  if (!args || ![args, args.meta, args.source].every(isAllowedMeta)) return;
  if (data.name === 'todo_write') {
    // Modern calls are proposals until todo/write. Keep the legacy call-only format.
    if (data.callId == null) setTodos(args.todos);
    return;
  }
  for (const [key, value] of Object.entries(args).slice(0, 30)) {
    if (!PATH_FIELD.test(key)) continue;
    for (const input of Array.isArray(value) ? value.slice(0, 6) : [value]) {
      const path = safeText(input, 160);
      if (path) {
        state.paths = cappedTail(state.paths, path, 6);
        markWork('paths');
      }
    }
  }
}
