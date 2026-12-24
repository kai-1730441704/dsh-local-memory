import { createSseHub } from './_shared/http-transport.js';
import { protectedExposure } from './exposure.js';

export function createPanelEvents({ ctx }) {
  function getDshMood() {
    try {
      return ctx.get?.('dshMood') ?? ctx.dshMood ?? null;
    } catch {
      return null;
    }
  }

  const sseClients = createSseHub();
  const broadcastPanelEvent = (event, payload = {}) => {
    sseClients.broadcast(event, { ...payload, at: Date.now() });
  };

  let unsubMood = null;
  const detachMoodListener = () => {
    const unsubscribe = unsubMood;
    unsubMood = null;
    unsubscribe?.();
  };

  function listenForMood({ worker, syncPrivacy, syncProspectiveCache, getPanelExposure }) {
    const attachMoodListener = (targetCtx) => {
      const m = typeof targetCtx.get === 'function' ? targetCtx.get('dshMood') : targetCtx.dshMood;
      if (!m || unsubMood || typeof m.subscribe !== 'function') return;
      const unsubscribe = m.subscribe((evt) => {
        const sid = evt?.sessionId ?? evt?.session_id;
        const exp = sid && sid !== '*' ? getPanelExposure(sid) : null;
        if (sid) void syncPrivacy?.(sid);
        broadcastPanelEvent('mood', exp ? {
          ...evt,
          sessionId: sid,
          shielded: Boolean(evt.shielded || protectedExposure(exp)),
          workLocked: Boolean(evt.workLocked || exp.workLocked),
        } : evt);
      });
      unsubMood = unsubscribe;
      if (worker.getState() === 'READY') {
        void syncProspectiveCache?.();
      }
      targetCtx.effect?.(() => () => {
        if (unsubMood === unsubscribe) detachMoodListener();
      });
    };
    if (typeof ctx.inject === 'function') {
      ctx.inject(['dshMood'], attachMoodListener);
    } else {
      attachMoodListener(ctx);
    }
  }

  return { getDshMood, sseClients, broadcastPanelEvent, listenForMood, detachMoodListener };
}
