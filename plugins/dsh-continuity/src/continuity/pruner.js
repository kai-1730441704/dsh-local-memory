import { service, replaceOp } from '../runtime.js';
import { messageText } from '../sanitizer.js';
import { derive, eventAt } from './privacy.js';
import { price } from './journal.js';

const residueCache = new WeakMap();
const meterIds = new WeakMap();
let nextMeter = 0;
const fallbackMeter = Object.freeze({});

export function toolResidue(session, meter, burst = 0) {
  const seq = session?.seq ?? session?.events?.length;
  const generation = session?.surface?.contentGeneration ?? 0;
  if (meter && !meterIds.has(meter)) meterIds.set(meter, ++nextMeter);
  const meterId = meter ? meterIds.get(meter) : 0;
  const cached = residueCache.get(session);
  if (cached && cached.seq === seq && cached.generation === generation && cached.burst === burst
      && cached.meterId === meterId) return cached.result;
  let chars = 0, reclaimable = 0, savedTokens = 0, tokens = 0;
  for (const seq of session?.surface?.nodes ?? []) {
    const event = eventAt(session, seq);
    if (!event || (!meter && event.type !== 'tool/result')) continue;
    const msg = derive(session, event);
    if (!msg) continue;
    const cost = meter ? price(meter, msg) : 0;
    tokens += cost;
    if (event.type !== 'tool/result' || event.data?.pruned) continue;
    const value = msg.result ?? msg.output;
    const text = Array.isArray(msg.content)
      ? msg.content.filter(b => b.type === 'text').map(b => b.text).join('')
      : messageText(msg) || value?.text || value?.value || value;
    if (typeof text !== 'string' || text.length <= 8192) continue;
    const size = Array.from(text).length;
    if (size <= 8192) continue;
    chars += size;
    reclaimable += size - 5160;
    savedTokens += cost * (size - 5160) / size;
  }
  if (meter?.measure && reclaimable) {
    const measured = meter.measure(session)?.totalTokens;
    if (Number.isFinite(measured)) tokens = measured;
  }
  const result = Object.freeze({ chars, reclaimable, savedTokens, tokens });
  if (session && Number.isSafeInteger(seq)) residueCache.set(session, { seq, generation, burst, meterId, result });
  return result;
}

function urgent(record) {
  const pressure = record.thresholds;
  return record.pressureStage >= 2 || record.overflowRecovery || pressure && pressure.currentTokens >= pressure.hardTokens;
}

function worthPruning(record, residue, hitRatio, age) {
  const turns = record.tools.turnsSinceLastTool;
  if (residue.reclaimable < 24_000 && !(residue.tokens >= 40_000 && residue.savedTokens >= 0.15 * residue.tokens)) return false;
  if (!(hitRatio > 0) || age >= 3600_000) return true;
  const saved = residue.savedTokens || Math.ceil(residue.reclaimable * 0.67);
  const history = Math.max(residue.tokens, saved);
  const rounds = Math.max(2, Math.min(12, turns + 2, Math.ceil((3600_000 - age) / 300_000)));
  // Estimate one prefix refill against future reads at a discounted hit cost.
  const refill = history * hitRatio;
  return saved * rounds * (1 - 0.9 * hitRatio) > refill;
}

export const prunerMethods = {
  observeTools(record, event, policy, now) {
    if (!this.config.idleToolPruneEnabled) return;
    const state = record.tools;
    if (state.replacing && event.type === 'tool/result' && replaceOp(event) === 'replace') state.landed++;
    if (policy.excluded || record.protectedTurn) return;
    if (event.type === 'turn/start') state.toolTurn = false;
    if (event.type === 'tool/result' && replaceOp(event) !== 'replace' && !state.replacing) {
      state.lastToolResultAt = now;
      state.turnsSinceLastTool = 0;
      state.prunedCurrentBurst = false;
      state.toolTurn = true;
      state.burst++;
    } else if (event.type === 'turn/end' && state.lastToolResultAt != null) {
      if (state.toolTurn || policy.workLocked) state.turnsSinceLastTool = 0;
      else state.turnsSinceLastTool++;
      state.toolTurn = false;
      queueMicrotask(() => this.guard(record.session.id, () => this.maybeIdlePrune(record.session)));
    }
  },

  async maybeIdlePrune(session) {
    const record = this.live.get(session?.id);
    if (!record || record.session !== session || !this.config.idleToolPruneEnabled) return false;
    const state = record.tools;
    const agent = this.agent(session.id);
    const eligible = () => {
      if (this.closed || this.live.get(session.id) !== record || !this.canTrack(session, agent)
          || this.agent(session.id) !== agent || agent?.status !== 'idle' || record.activeCompaction
          || state.lastToolResultAt == null || state.prunedCurrentBurst || record.protectedTurn
          || agent.inbox?.hasPending || agent.inbox?.length || agent.inbox?.pending?.length
          || agent.inbox?.nextTurn?.length || agent.inbox?.nextStep?.length
          || agent.currentTurn != null || session.openTurn || record.inTurn || record.restrictedTurn) return false;
      const policy = this.exposure(session.id);
      if (policy.hidden || policy.restricted || policy.recallDenied) return false;
      const age = this.now() - state.lastToolResultAt;
      if (urgent(record)) return toolResidue(session, undefined, state.burst).reclaimable > 0;
      // The host rewrites all eligible results, so protect the entire recent burst.
      if (state.turnsSinceLastTool < 6 && age < 900_000) return false;
      const r = toolResidue(session, service(this.ctx, 'tokenMeter') ?? fallbackMeter, state.burst);
      return worthPruning(record, r, this.cacheAudits.get(session)?.snapshot().recentMainHitRatio, age);
    };
    if (state.running || !eligible()) return false;
    state.running = true;
    const run = async () => {
      const pruner = service(this.ctx, 'toolResultPruner');
      if (!pruner?.pruneSession || !eligible()) return false;
      const burst = state.burst;
      let result;
      state.landed = 0;
      state.replacing = true;
      try { result = await pruner.pruneSession(session); }
      finally { state.replacing = false; }
      residueCache.delete(session);
      const replaced = Array.isArray(result?.pruned) ? result.pruned.length : result?.replacedCount ?? state.landed;
      if (!Number.isSafeInteger(replaced) || replaced <= 0 || this.exposure(session.id).excluded || record.forgotten) return false;
      if (await service(this.ctx, 'sessions')?.flush?.(session) === false) throw new Error('idle_prune_flush_failed');
      if (burst === state.burst) state.prunedCurrentBurst = true;
      state.idlePruneCount++;
      state.lastIdlePruneReplacements = replaced;
      state.idlePruneReplacementCount = (state.idlePruneReplacementCount ?? 0) + replaced;
      state.lastIdlePruneReclaimedChars = result?.charsRemoved ?? 0;
      if (state.lastIdlePruneReclaimedChars && !this.exposure(session.id).hidden) this.cacheAudits.get(session)?.mark('prune');
      return true;
    };
    try {
      return await (typeof agent.runMaintenance === 'function' ? agent.runMaintenance(run) : run());
    } finally { state.running = false; }
  },
};
