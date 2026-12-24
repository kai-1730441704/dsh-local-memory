export function sanitizeTraceItems(items, logRawText) {
  return (items || []).map((it) => {
    const base = {
      id: it.id ?? null,
      kind: it.kind || 'memory',
      source: it.privacy === 'private' ? '[REDACTED]' : it.source || it.target_type || 'memory',
      subject: it.privacy === 'private' ? '' : it.subject || '',
      score: typeof it.score === 'number' ? Number(it.score.toFixed(4)) : null,
      privacy: it.privacy || 'normal',
      can_retire:
        typeof it.can_retire === 'boolean'
          ? it.can_retire
          : !String(it.id || '').startsWith('hot:') &&
            it.target_type !== 'USER.md' &&
            it.target_type !== 'MEMORY.md',
      target_type: it.target_type || it.kind || 'memory',
      target_key: it.privacy === 'private' ? '[REDACTED]' : it.target_key || it.id || '',
      target_revision: it.target_revision ?? null,
      index_generation: it.index_generation ?? null,
      requires_correction_confirmation: Boolean(it.requires_correction_confirmation),
      tier: it.tier ?? null,
      ...(it.privacy !== 'private' && Number.isSafeInteger(it.renderedSibling?.chunk_id)
        ? { sibling_chunk_id: it.renderedSibling.chunk_id } : {}),
    };
    if (logRawText && it.text && it.privacy !== 'private') {
      base.text = String(it.text).slice(0, 200);
    }
    return base;
  });
}
