export const continuity = ctx => ctx.get ? ctx.get('dshContinuity') : ctx.dshContinuity;
const bridge = ctx => ctx.get ? ctx.get('dshQqBridge') : ctx.dshQqBridge;
export function protectedIds(ctx, sid, generation) {
  try {
    const c = continuity(ctx);
    if (!c?.getProtectedMessageIds) return generation != null || bridge(ctx)?.admitGroupResumeTurn ? null : undefined;
    const ids = c.getProtectedMessageIds(sid);
    return ids instanceof Set ? ids : null;
  } catch { return null; }
}
export function isQqGroupTurn(ctx, sid, req) {
  if (req?.groupKey) return true;
  const meta = { humanMessageId: req?.turnId, generation: req?.generation, turn: req?.turn };
  try {
    return bridge(ctx)?.isGroupRestrictedTurn?.(sid, meta) === true;
  } catch { return true; }
}
export function groupRestricted(ctx, sid, req) {
  if (req?.groupRestricted) return true;
  const meta = req?.groupKey ?? { humanMessageId: req?.turnId, generation: req?.generation, turn: req?.turn };
  try {
    return bridge(ctx)?.isGroupRestrictedTurn?.(sid, meta) === true
      || continuity(ctx)?.isGroupRestrictedTurn?.(sid, meta) === true;
  } catch { return true; }
}
export const messageIdOf = message => message?.id ?? message?.messageId;

export function matchesTurnEvent(req, session, event) {
  const data = event?.data;
  const turn = req?.turn ?? req?.groupKey?.turn;
  const number = data?.turn ?? event?.turn ?? data?.message?.turn ?? event?.turnId ?? data?.turnId;
  return (turn == null || number == null || number === turn)
    && (req?.generation == null || [data?.generation, data?.replaceGeneration, event?.generation, event?.replaceGeneration,
      session?.surface?.replaceGeneration ?? session?.replaceGeneration].every(n => n == null || n === req.generation));
}

// A missing legacy map is optional. A failed protected lookup denies the entire turn.
export function currentTurnRestricted(ctx, sid, req, id = req?.turnId, ids = protectedIds(ctx, sid, req?.generation)) {
  if (ids === null || groupRestricted(ctx, sid, req)) return true;
  if (!ids?.size) return false;
  const unavailable = value => !(value?.trim?.() || Number.isSafeInteger(value));
  return unavailable(id) || ids.has(String(id))
    || (req != null && (unavailable(req.turnId) || ids.has(String(req.turnId))));
}
export function admitGroup(ctx, { agent, messages, turn, step, signal }, session, human, lock) {
  const generation = session?.surface?.replaceGeneration;
  const humanId = messageIdOf(human);
  if (!Number.isSafeInteger(generation) || generation < 0 || signal?.aborted || !(humanId?.trim?.() || Number.isSafeInteger(humanId))) return;
  const cancel = new AbortController();
  try {
    const grant = bridge(ctx)?.admitGroupResumeTurn?.({ agent, session, messages, turn, step,
      signal: signal ? AbortSignal.any([signal, cancel.signal]) : cancel.signal });
    if (!grant?.groupRestricted && !grant?.admitted) return;
    const req = lock();
    const key = Object.freeze({ ...grant.turnKey });
    if (key.sessionId === session.id && key.humanMessageId === String(humanId) && key.generation === generation
        && key.turn === turn && Number.isSafeInteger(turn) && turn > 0 && Number.isSafeInteger(key.startSeq) && key.startSeq >= 0
        && key.rpcId?.trim?.() && key.rpcId === human.source?.rpcId && key.channel === (key.rpcId.startsWith('qq:') ? 'qq' : 'web')
        && key.bindingInstanceId?.trim?.() && Number.isSafeInteger(key.bindingEpoch) && key.bindingEpoch >= 0) {
      Object.assign(req, { groupKey: key, claimId: grant.claimId });
      if (continuity(ctx)?.restrictGroupTurn?.(key) === true && grant.admitted === true && grant.groupRestricted === true) return cancel;
    }
  } catch { lock(); }
  cancel.abort();
}
