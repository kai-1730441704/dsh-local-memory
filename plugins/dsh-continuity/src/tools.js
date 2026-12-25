export function registerTools(tools, defineTool, continuity) {
  return tools.register(defineTool({
    name: 'continuity_manage',
    host: 'independent',
    description: 'Inspect continuity diagnostics or manage the current session checkpoint and drift metrics.',
    parameters: {
      action: { type: 'string', required: true,
        enum: ['state', 'diagnostics', 'preview', 'force_checkpoint', 'set_metrics'] },
      enabled: { type: 'boolean', description: 'Enable or disable drift metrics for this session.' },
    },
    output: {
      schema: { type: 'object', additionalProperties: false, properties: {
        ok: { type: 'boolean', required: true }, details: { type: 'string', required: true },
      } },
      render: (_args, value) => [{ type: 'text', text: value.details }],
    },
    async execute({ action, enabled }, { agent } = {}) {
      const session = agent?.session;
      const id = session?.id;
      if (!id || !continuity.canTrack(session, agent)) return { ok: false, details: 'A main session is required.' };
      let result;
      switch (action) {
        case 'state': result = continuity.getState(id); break;
        case 'diagnostics': result = continuity.getDiagnostics(id); break;
        case 'preview': result = continuity.renderCapsule({ session }); break;
        case 'force_checkpoint': result = continuity.forceCheckpoint(session); break;
        case 'set_metrics':
          if (continuity.exposure(id).excluded) return { ok: false, details: 'Metrics are disabled in private mode.' };
          if (typeof enabled !== 'boolean') return { ok: false, details: 'Set enabled to true or false.' };
          result = continuity.guard(id, () => {
            continuity.store.setMetrics(id, enabled);
            return { metricsEnabled: enabled };
          });
          if (!result) return { ok: false, details: 'Could not update continuity metrics.' };
          break;
        default: return { ok: false, details: 'Unknown continuity action.' };
      }
      return { ok: true, details: JSON.stringify(result ?? null) };
    },
  }));
}
