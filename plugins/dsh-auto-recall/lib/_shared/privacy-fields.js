import fields from '../_contracts/privacy-fields.json' with { type: 'json' };

export function exposureFlags(...sources) {
  const objects = sources.flatMap(s => [s, s?.policy, s?.moodState, s?.moodRuntime, s?.mood_runtime]).filter(Boolean);
  const any = keys => objects.some(o => keys.some(k => Boolean(o[k])));
  const priv = any(fields.priv), noTrace = any(fields.noTrace);
  const workLocked = any(fields.workLocked) || objects.some(o => Number(o.tracks?.w_work ?? 0) >= .70);
  const bystanderFrozen = any(fields.bystanderFrozen);
  const modeOff = any(fields.modeOff) || objects.some(o => o.mode?.toLowerCase?.() === 'off');
  const shielded = workLocked || bystanderFrozen || modeOff || any(fields.shielded);
  return { priv, noTrace, workLocked, bystanderFrozen, modeOff, shielded };
}
