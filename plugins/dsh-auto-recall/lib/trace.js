import fs from 'node:fs/promises';
import path from 'node:path';
import { TRACE_RING_LIMIT } from './limits.js';

export function createTrace({ logPath, counters, traceRing, runtimeConfig }) {
  function appendLogLine(record) {
    if (!logPath) return;
    const line = `${JSON.stringify(record)}\n`;
    fs.mkdir(path.dirname(logPath), { recursive: true })
      .then(() => fs.appendFile(logPath, line, 'utf8'))
      .catch(() => {
        // Non-fatal logging failure
      });
  }

  function pushTrace(entry, { noTrace = false } = {}) {
    counters.traceSeq += 1;
    const record = {
      id: `tr_${counters.traceSeq}_${Date.now()}`,
      ts: Date.now(),
      ...entry,
      ...(noTrace && { query: (entry.gate === 'private_mode' || entry.gate === 'private_keyword') && !runtimeConfig.noTraceMode ? '[REDACTED]' : '[REDACTED_NO_TRACE]', items: [] }),
    };
    traceRing.unshift(record);
    if (traceRing.length > TRACE_RING_LIMIT) {
      traceRing.length = TRACE_RING_LIMIT;
    }
    // [P0-4] Never write auto-recall.jsonl disk trace while noTraceMode is active
    if (!runtimeConfig.noTraceMode && !noTrace) {
      appendLogLine(record);
    }
  }

  return pushTrace;
}
