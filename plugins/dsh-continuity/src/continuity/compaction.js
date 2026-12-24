import { protectedEvent, service } from '../runtime.js';
import { messageText } from '../sanitizer.js';
import { createStreamAssembler } from '../_shared/stream-assembler.js';
import { COMPACTION_INSTRUCTION, directive, hasJournalControl, journal, ownerDate, prepareLoom, price } from './journal.js';
import { evidenceContext, summaryTag } from './evidence.js';
import { checkpoint, forgetVector, publicSlice, sameForgetVector, sealPrivacy, staleCheckpoint } from './privacy.js';
import { cacheRatio } from './metrics.js';
import { samplingBlocked } from './cache-audit.js';
import { canDisclose, matchesScope } from './exposure.js';

const NEUTRAL = '较早一段对话已压缩（隐私保护区间，未提取详情）。';
const redispatched = new WeakSet();
// Other hooks (notably adoption) may spread our options into another object.
const dispatchToken = Symbol('continuity.compaction');

async function* neutral() {
  yield { type: 'text-delta', index: 0, text: NEUTRAL };
  yield { type: 'finish', reason: { kind: 'stop' } };
}

function revokedDuringGeneration(plan, policy) {
  const { plugin, session } = plan;
  return plugin.closed || policy.excluded || policy.restricted || policy.bystanderFrozen || plan.journalEnabled && policy.recallDenied
    || plugin.isGroupRestrictedTurn(session.id) || plugin.live.get(session.id)?.protectedTurn
    || protectedEvent(plan.options) || protectedEvent(plan.clone);
}

function current(plan, policy) {
  try {
    const { stats, plugin } = plan;
    return !revokedDuringGeneration(plan, policy)
      && matchesScope(stats.scope, policy.scope) && sameForgetVector(stats, forgetVector(plugin, policy));
  } catch { return false; }
}

const blockPolicy = {
  allowBlockTypes: ['text', 'reasoning'], requireSafeIndex: true, ignorePostFinishDeltas: true,
};

function projectCompactionChunk(part) {
  if (part?.type === 'reasoning-delta' || (part?.type === 'block-start' && part.blockType === 'reasoning')) {
    return { type: 'text-delta', index: part.index, text: '' };
  }
  return part;
}

async function* processed(stream, plan) {
  const { stats, plugin, session } = plan;
  const chunks = [], end = [];
  let finish, failure, usage, revoked;
  const onBeforeChunk = () => {
    revoked = revokedDuringGeneration(plan, plugin.exposure(session.id));
    return !revoked;
  };
  let assembler = createStreamAssembler({ ...blockPolicy, onBeforeChunk });
  try {
    for await (const part of stream) {
      if (!plan.journalEnabled || failure) {
        if (!onBeforeChunk()) break;
      } else {
        try {
          assembler.push(projectCompactionChunk(part));
        } catch (error) {
          if (revoked) break;
          if (!['invalid-index', 'unsupported-block', 'invalid-text', 'unsupported-event', 'aborted', 'transport'].includes(error.code)) throw error;
          failure = ['aborted', 'transport'].includes(error.code) ? 'unsupported-event' : error.code;
          assembler = createStreamAssembler(blockPolicy);
          for (const accepted of chunks) assembler.push(projectCompactionChunk(accepted));
        }
      }
      chunks.push(part);
      if (!plan.journalEnabled) continue;
      switch (part?.type) {
        case 'usage':
          if (samplingBlocked(part) || samplingBlocked(part.usage)) stats.skipAudit = true;
          usage = part.usage;
          end.push(part);
          break;
        case 'finish': {
          if (finish) failure ??= 'duplicate-finish';
          finish = part;
          const kind = part.reason?.kind;
          if (kind !== 'stop') failure = ['error', 'aborted', 'max-tokens'].includes(kind) ? kind : 'unsupported-finish';
          end.push(part);
          break;
        }
      }
    }
  } catch (error) {
    stats.fallbackReason = plan.signal?.aborted ? 'aborted' : 'stream-error';
    throw error;
  }
  if (plan.signal?.aborted && (!finish || finish.reason?.kind === 'stop')) {
    stats.fallbackReason = 'aborted';
    throw plan.signal.reason ?? new DOMException('Aborted', 'AbortError');
  }
  const policy = plugin.exposure(session.id);
  // Buffer native fallbacks too. No provider chunk can escape before this check.
  if (revoked || !current(plan, policy)) {
    stats.skipAudit = stats.touched = true;
    stats.fallbackReason = 'private-short-circuit';
    stats.mode = 'private_short_circuit';
    yield* neutral();
    return;
  }
  if (!plan.journalEnabled) {
    yield* chunks;
    return;
  }
  // Do not count the same request again on compaction/summary, even if a
  // privacy gate closed during generation and reopened before the host event.
  stats.auditHandled = true;
  if (!stats.skipAudit && canDisclose(policy)) {
    stats.cacheReadRatio = cacheRatio(usage);
    plugin.guard(session.id, () => plugin.recordCacheUsage(session, 'compaction', usage, undefined, policy));
  } else {
    stats.skipAudit = true;
  }
  if (!finish) failure ??= 'missing-finish';
  const raw = assembler.text();
  if (!raw.trim()) failure ??= 'empty-text';
  if (failure) {
    stats.fallbackReason = failure;
    // Preserve native failures by identity unless replay would expose controls.
    const fragments = chunks.map(p => p?.block?.text ?? p?.text ?? p?.delta).filter(s => typeof s === 'string');
    if (!hasJournalControl(raw) && !hasJournalControl(fragments.join(''))) {
      yield* chunks;
      return;
    }
  }
  const result = journal(raw, plan.previous, plan.today, plan.meter, plan.publicTokens, plan.created, plan.loom, !failure);
  const { text: summary, ...metrics } = result;
  if (!failure) Object.assign(stats, metrics, { journalApplied: true, fallbackReason: null,
    summaryRatio: metrics.summaryRatio == null || !plan.regionTokens ? null : metrics.summaryRatio * plan.publicTokens / plan.regionTokens,
    summaryTag: summaryTag(plugin, session.id, summary) });
  yield { type: 'block-start', index: 0, blockType: 'text' };
  yield { type: 'text-delta', index: 0, text: summary };
  yield { type: 'block-end', index: 0, block: { type: 'text', text: summary } };
  yield* end;
}

function prepare(plugin, session, options, stats) {
  const { messages, sessionId: id } = options;
  if (protectedEvent(options) || !Array.isArray(messages)) return { neutral: true };
  if (plugin.forgetWritePending && !samplingBlocked(options) && !plugin.exposure(id, true).excluded) plugin.sealForgets();
  const policy = plugin.exposure(id);
  stats.skipAudit = !canDisclose(policy) || samplingBlocked(options);
  Object.assign(stats, forgetVector(plugin, policy));
  stats.epoch = Math.max(stats.workerForgetEpoch, stats.localForgetRevision);
  if (policy.excluded || plugin.isGroupRestrictedTurn(id) || plugin.live.get(id)?.protectedTurn) return { neutral: true };
  stats.scope = policy.scope;
  sealPrivacy(plugin, id);
  const system = messages[0]?.role === 'system' ? messages[0] : undefined;
  const index = messages.findLastIndex(m => m?.role === 'user'
    && messageText(m).trim() === COMPACTION_INSTRUCTION
    && (!Array.isArray(m.content) || m.content.length === 1));
  if (index < 0) {
    plugin.log('instruction_mismatch');
    plugin.store.instructionMismatch(id);
  }
  const region = messages.filter((m, i) => i !== index && !(system && i === 0));
  const meta = plugin.store.checkpointMeta(id);
  const stale = staleCheckpoint(session, stats, meta, policy.scope, region);
  const slice = publicSlice(plugin, session, region, system, stale, policy);
  if (slice.neutral) return { neutral: true };
  stats.touched = slice.touched;
  const journalEnabled = index >= 0 && !policy.workLocked && !policy.modeOff && !policy.bystanderFrozen
    && !policy.restricted && !policy.recallDenied;
  const plan = { plugin, session, stats, journalEnabled, options, signal: options.signal };
  if (!journalEnabled) stats.fallbackReason = index < 0 ? 'instruction-mismatch' : 'native-policy';
  if (!journalEnabled && !slice.changed) return plan;
  stats.mode = slice.changed ? 'public_slice' : 'clean';
  const meter = service(plugin.ctx, 'tokenMeter');
  const measure = items => items.reduce((sum, m) => sum + price(meter, m), 0);
  const regionTokens = measure(region);
  const publicTokens = slice.changed ? measure(slice.kept) : regionTokens;
  const zone = plugin.config.ownerTimeZone ?? process.env.DSH_OWNER_TIMEZONE;
  const now = plugin.now();
  const today = ownerDate(now, zone);
  const created = meta?.created_at && ownerDate(meta.created_at, zone);
  const previous = slice.kept.find(checkpoint);
  const loom = journalEnabled && publicTokens >= 600 ? prepareLoom(previous, today, created,
    evidenceContext(plugin, session, slice, policy, stats, meta, at => ownerDate(at, zone), now)) : undefined;
  const instruction = journalEnabled
    ? { role: 'user', content: [{ type: 'text', text: directive(publicTokens, today, loom) }] } : messages[index];
  let position = 0, kept = 0;
  const nextMessages = [];
  for (const [i, message] of messages.entries()) {
    if (i === index) nextMessages.push(instruction);
    else if (system && i === 0) nextMessages.push(message);
    else {
      // One surface message may contain several tool results and user prose.
      while (slice.positions[kept] === position) nextMessages.push(slice.kept[kept++]);
      ++position;
    }
  }
  const clone = { ...options, messages: nextMessages, [dispatchToken]: {} };
  redispatched.add(clone);
  redispatched.add(clone[dispatchToken]);
  return { ...plan, clone, regionTokens, publicTokens, today, created, meter, previous, loom };
}

export function compactStream(plugin, ctx, options, next) {
  if (redispatched.has(options) || redispatched.has(options[dispatchToken])) return next();
  const stats = { mode: 'native_fallback', touched: false, journalApplied: false, fallbackReason: null };
  let plan;
  try {
    const session = ctx.sessions.get(options.sessionId);
    if (plugin.canTrack(session)) {
      plugin.compactions.set(session, stats);
      plan = prepare(plugin, session, options, stats);
    }
  } catch {
    // Never let the generic observer guard send the original request on error.
    plugin.log('compaction_privacy_unverified');
    plan = { neutral: true };
  }
  if (plan?.neutral) {
    stats.skipAudit = true;
    stats.mode = 'private_short_circuit';
    stats.fallbackReason = 'private-short-circuit';
    stats.touched = true;
    return neutral();
  }
  if (!plan) return next();
  try {
    return processed(plan.clone ? ctx.llm.stream(plan.clone) : next(), plan);
  } catch (error) {
    stats.fallbackReason = options.signal?.aborted ? 'aborted' : 'stream-error';
    throw error;
  }
}
