import { isAbsolute } from 'node:path';
import { statSync } from 'node:fs';
import { dialogueText, messageText, normalItem, privateRecord, safeText } from './sanitizer.js';
import { freshWork, localWorkingState, workText } from './runtime.js';
import { CONTINUITY_POLICY } from './policy-tuning.js';

export const CAPSULE_NAME = 'dsh-continuity:capsule';
export const RECENT_MS = 48 * 60 * 60 * 1000;
export const WEDGED_WARNING = 'Compaction did not close. Reload this session to recover its compaction lock.';
const TOKENS_PER_CHARACTER = 0.67; // Same estimate as auto-recall.

export function estimateTokens(text) {
  return Math.ceil([...text].length * TOKENS_PER_CHARACTER);
}

export function capsuleMarker(gen, reason) {
  const kind = reason === 'new_session' ? 'startup-brief' : 'continuity-restore';
  return `<!-- dsh-memory:${kind} gen=${gen} reason=${reason} -->`;
}

// Context may have been assembled (or saved in host history) before a lock.
// Remove our own sections from both representations without touching user text.
export function veilContinuity(messages, current) {
  if (!Array.isArray(messages)) return messages;
  const marker = /<!--\s*dsh-memory:(?:startup-brief|continuity-restore)\b/iu;
  let changed = false;
  const result = messages.flatMap((msg) => {
    const source = msg?.source;
    if (source?.kind !== 'runtime-context' || msg === current) return [msg];
    const sections = Array.isArray(source.sections) ? source.sections : [];
    const keep = sections.filter((s) => s?.name !== CAPSULE_NAME && !marker.test(s?.text));
    if (source.plugin !== 'dsh-continuity' && keep.length === sections.length && !marker.test(messageText(msg))) return [msg];
    changed = true;
    if (source.plugin === 'dsh-continuity' || !keep.length) return [];
    const text = keep.map(s => s.text).filter(Boolean).join('\n\n');
    if (!text) return [];
    return [{ ...msg, ...('text' in msg && { text }), source: { ...source, sections: keep },
      content: typeof msg.content === 'string' ? text : [{ type: 'text', text }] }];
  });
  return changed ? result : messages;
}

export function staleCapsule(messages, rendered) {
  if (!Array.isArray(messages)) return false;
  return messages.some(msg => {
    if (msg?.source?.kind !== 'runtime-context') return false;
    const text = messageText(msg);
    const markers = text.match(/<!--\s*dsh-memory:(?:startup-brief|continuity-restore)\b/giu);
    return markers && (markers.length !== 1 || !rendered || !text.includes(rendered));
  });
}

export function requestHasCapsule(messages, gen, reason) {
  if (!Array.isArray(messages)) return false;
  const marker = capsuleMarker(gen, reason);
  // Unsectioned host contexts supersede earlier unsectioned ones. Named
  // sections and appended plugin contexts can coexist in any order.
  const latestHost = messages.findLast((m) => m?.source?.kind === 'runtime-context' && !m.source.plugin);
  return messages.some((context) => {
    if (context?.source?.kind !== 'runtime-context') return false;
    const sections = context.source.sections;
    if (!messageText(context).split('\n').includes(marker)) return false;
    if (!Array.isArray(sections)) return context === latestHost || context.source.plugin === 'dsh-continuity';
    return sections.some((section) => section?.name === CAPSULE_NAME
      && typeof section.text === 'string' && section.text.split('\n')[0] === marker);
  });
}

export function freshHandoff(path, now) {
  if (typeof path !== 'string' || !isAbsolute(path)) return '';
  try {
    const file = statSync(path);
    const age = now - file.mtimeMs;
    if (file.isFile() && age >= 0 && age < CONTINUITY_POLICY.workFocusTtlMs && Buffer.byteLength(path) <= 155 && safeText(path, 155)) return path;
  } catch {
    // Handoff is optional and can disappear between windows.
  }
  return '';
}

export function recentNormal(windows, enrichment, now, visible = () => true, legacySession) {
  const entries = (list) => Array.isArray(list) ? list.slice(0, 40) : [];
  const allowed = (item) => {
    const sourceId = item?.session_id ?? item?.sessionId ??
      (item?.binding_epoch == null && item?.profile_id == null && item?.identity_scope == null ? legacySession : null);
    return Boolean(sourceId && visible(sourceId));
  };
  const current = (item) => {
    const entry = normalItem(item, now);
    if (entry && (!(item.work || workText(entry.text)) || freshWork(entry.at, now))) return entry;
  };
  const local = windows.flatMap(window => entries(window.commitments)).map(current);
  const commitments = [...local, ...entries(enrichment?.commitments).filter(allowed).map(current)]
    .filter(Boolean).sort((a, b) => b.at - a.at);
  const latest = new Map();
  for (const entry of commitments) if (!latest.has(entry.text)) latest.set(entry.text, entry);
  const summaries = [...windows.map((window) => window.summary), ...entries(enrichment?.summaries ?? enrichment?.items).filter(allowed)]
    .map(current).filter(Boolean).sort((a, b) => b.at - a.at);
  return {
    commitments: [...latest.values()].filter((entry) => entry.open).slice(0, 5).map((entry) => entry.text),
    summary: summaries[0]?.text,
  };
}

const fitCharacters = (text, limit) => [...text].slice(0, limit).join('').trimEnd();
const capsuleText = (value, limit) => fitCharacters(safeText(value, limit * 4), limit);

function appendLines(first, lines, budgetTokens) {
  let text = first;
  const budgetChars = Math.floor(budgetTokens / TOKENS_PER_CHARACTER);
  for (const line of lines) {
    if (!line) continue;
    const next = `${text}\n${line}`;
    if (estimateTokens(next) <= budgetTokens) {
      text = next;
      continue;
    }
    const remaining = budgetChars - [...text].length - 1;
    if (remaining >= 18) text += '\n' + fitCharacters(line, remaining);
    break;
  }
  return text;
}

const DEFAULT_EN_ANCHOR = 'Use the identity anchor in the system prompt.';
const DEFAULT_ZH_ANCHOR = '沿用系统提示词中的角色身份与说话习惯。';

// Rebuild on demand from local data only. A newer task cannot extend the
// lifetime of an older directory or file list.
export function buildWorkFold(state, { now = Date.now(), workLocked = false, workText: request,
  privateMode = false, noTrace = false, shielded = false, restricted = false } = {}) {
  if (privateMode || noTrace || shielded || restricted || !state || privateRecord(state)
      || !freshWork(state.lastWorkAt, now)) return null;
  const work = localWorkingState(state, now);
  const current = request ?? (work.lastUser || work.focus);
  if (!workLocked && current !== true && !workText(current)) return null;
  const active = key => freshWork(work[key + 'At'] ?? work.lastWorkAt, now);
  const cwd = active('cwd') ? work.cwd : '';
  const paths = active('paths') ? work.paths : [];
  const todos = active('todos') ? work.todos.filter(t => t.status !== 'done').map(t => Object.freeze(t)) : [];
  if (!cwd && !paths.length && !todos.length) return null;
  return Object.freeze({ cwd, paths: Object.freeze(paths), todos: Object.freeze(todos) });
}

export function workLines(fold) {
  if (!fold) return [];
  return ['【工作折页】',
    fold.cwd && '目录「' + capsuleText(fold.cwd, 120) + '」',
    fold.paths.length && '文件「' + fold.paths.map(p => capsuleText(p, 75)).join('、') + '」',
    fold.todos.length && '待办「' + fold.todos.map(t => capsuleText(t.text, 60)).join('、') + '」'];
}

export function buildCapsule({ trigger, state, recent, identityAnchor, handoff, wedged, compactAlert, privateMode,
  shielded = false, workLocked = false, workText: request, baseline = 'other', now = Date.now() }) {
  if (shielded) privateMode = true;
  const notices = [
    wedged && WEDGED_WARNING,
    compactAlert && '<!-- dsh-memory:compact-alert --> Context is near the compaction threshold.',
  ].filter(Boolean);
  if (!trigger || trigger.pending_gen <= trigger.acknowledged_gen) return notices.join('\n');
  const { reason, pending_gen: gen } = trigger;
  const marker = capsuleMarker(gen, reason);
  const working = privateMode ? {} : state?.lastWorkAt != null ? localWorkingState(state, now) : state ?? {};
  const fold = buildWorkFold(working, { now, workLocked, workText: request, privateMode, shielded });
  const fork = reason === 'fork';
  const startup = reason === 'new_session';
  const balanced = CONTINUITY_POLICY.omitEnglishWorkFieldsInBalancedMode && !workLocked;
  const rawAnchor = capsuleText(identityAnchor, 110);
  const anchor = (!rawAnchor || rawAnchor === DEFAULT_EN_ANCHOR) && (baseline === 'chinese' || balanced)
    ? DEFAULT_ZH_ANCHOR
    : (rawAnchor || DEFAULT_EN_ANCHOR);
  if (balanced) {
    const promises = privateMode || fork ? [] : (recent?.commitments ?? [])
      .slice(0, 3).map(text => fitCharacters(workText(text) ? safeText(text) : dialogueText(text), 64)).filter(Boolean);
    const quote = (text) => fitCharacters(dialogueText(text), startup ? 126 : 280);
    const user = !working.userWork && quote(working.lastUser);
    const reply = !working.assistantWork && !fork && quote(working.lastAssistant);
    const summary = !privateMode && !fork && !user && !reply && (startup || !workText(recent?.summary)) && capsuleText(recent?.summary, 115);
    const focus = !startup && !user && capsuleText(working.focus, 95);
    const tasks = !startup && working.todos?.filter(todo => !['done', 'completed', 'closed', 'cancelled'].includes(todo.status))
      .slice(0, 5).map(todo => capsuleText(todo.text, 60)).filter(Boolean);
    // Preserve an imported English task list verbatim only in an empty session
    // with no dialogue or files. The surrounding note remains in Chinese.
    const taskOnly = request == null && !working.lastSpeaker && !working.lastUser && !working.lastAssistant && !focus && !working.paths?.length
      && (working.todosAt == null || freshWork(working.todosAt, now))
      && tasks?.length && tasks.every(task => /^[\x20-\x7e]+$/u.test(task));
    return appendLines(marker, [
      ...notices, anchor,
      startup && !privateMode && handoff && `交接便签在「${handoff}」`,
      working.lastSpeaker === 'user' && reply && `我刚说「${reply}」`,
      user && `用户说「${user}」`, working.lastSpeaker !== 'user' && reply && `我回「${reply}」`,
      summary && `刚才聊到${summary}`, promises.length && `还没兑现的约定有${promises.join('、')}`,
      focus && `刚才说到「${focus}」`,
      taskOnly && `待办清单上写着「Open todos: ${tasks.join(' / ')}」`,
      !fold && !taskOnly && working.lastWorkAt == null && workText(working.focus) && tasks?.length
        && `还没做完的是${tasks.join('、')}`,
      ...(!startup && !taskOnly ? workLines(fold) : []),
    ], startup ? 350 : fork ? 250 : 650);
  }
  if (reason === 'new_session') {
    const summary = !privateMode && !shielded && capsuleText(recent?.summary, 115);
    const commitments = (!privateMode && recent?.commitments || []).slice(0, 3).map((text) => capsuleText(text, 70)).filter(Boolean);
    const lines = [anchor, handoff && !privateMode && !shielded && `Handoff: ${handoff}`,
      commitments.length && `Open commitments: ${commitments.join(' / ')}`,
      summary && `Recent summary: ${summary}`, ...workLines(fold)];
    return appendLines(marker, lines, 350);
  }
  const commitments = !privateMode && recent?.commitments?.slice(0, 2).map((text) => capsuleText(text, 95)).filter(Boolean);
  const lines = [
    ...notices,
    anchor,
    working.focus && `Focus: ${capsuleText(working.focus, fork ? 95 : 140)}`,
    ...workLines(fold),
    ...(fork ? [] : [
      commitments?.length && `Open commitments: ${commitments.join(' / ')}`,
      !working.focus && !privateMode && !shielded && recent?.summary && `Recent summary: ${capsuleText(recent.summary, 120)}`,
      ...(working.constraints ?? []).slice(-4).map((text) => `Constraint: ${capsuleText(text, 100)}`),
      working.lastUser && working.lastUser !== working.focus && `User: ${capsuleText(working.lastUser, 100)}`,
      working.lastAssistant && `Assistant: ${capsuleText(working.lastAssistant, 110)}`,
    ]),
  ];
  return appendLines(marker, lines, fork ? 250 : 650);
}
