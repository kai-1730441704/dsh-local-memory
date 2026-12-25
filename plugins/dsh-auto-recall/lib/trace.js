import fs from 'node:fs/promises';
import path from 'node:path';
import { containsCredential } from './_shared/credentials.js';
import { TRACE_RING_LIMIT } from './limits.js';

const structuralFields = [
  'requestId', 'turnId', 'channel', 'gate', 'level', 'elapsedMs', 'fallback', 'fallbackReason',
  'embedFallback', 'rerankFallback', 'injected', 'injectedCount', 'workerRequestId', 'active',
];
const maxFiles = 3;

function reasonCounts(reasons) {
  const counts = new Map();
  for (const [reason, count] of Object.entries(reasons)) {
    if (!Number.isSafeInteger(count) || count < 0) continue;
    const key = scrub(reason);
    counts.set(key, (counts.get(key) ?? 0) + count);
  }
  return Object.fromEntries(counts);
}

function scrub(value, seen = new WeakSet()) {
  if (typeof value === 'string') return containsCredential(value) ? '[REDACTED]' : value;
  if (!value || typeof value !== 'object') return typeof value === 'function' ? undefined : value;
  if (seen.has(value)) return undefined;
  seen.add(value);
  try {
    if (Array.isArray(value)) return value.map(item => scrub(item, seen));
    return Object.fromEntries(Object.entries(value).map(([key, item]) => {
      const sensitiveKey = containsCredential(key);
      const nextKey = sensitiveKey ? '[REDACTED]' : key;
      const sensitiveField = sensitiveKey
        || containsCredential(`${key}: dummyplaceholdervalue9999`, `${key} dummyplaceholdervalue9999`);
      if (sensitiveKey || (sensitiveField && item != null && item !== '' && typeof item !== 'boolean')) {
        return [nextKey, '[REDACTED]'];
      }
      return [nextKey, key === 'rejectedReasons' && item && typeof item === 'object' && !Array.isArray(item)
        ? reasonCounts(item) : scrub(item, seen)];
    }));
  } finally {
    seen.delete(value);
  }
}

function structuralTrace(entry, noTraceMode) {
  const privateGate = entry.gate === 'private_mode' || entry.gate === 'private_keyword';
  const fields = { query: privateGate && !noTraceMode ? '[REDACTED]' : '[REDACTED_NO_TRACE]', items: [] };
  for (const key of structuralFields) {
    const value = entry[key];
    if (value === null || ['string', 'boolean', 'number'].includes(typeof value)) fields[key] = scrub(value);
  }
  if (entry.rejectedReasons && typeof entry.rejectedReasons === 'object' && !Array.isArray(entry.rejectedReasons)) {
    fields.rejectedReasons = reasonCounts(entry.rejectedReasons);
  }
  return fields;
}

export function createTrace({ logPath, counters, traceRing, runtimeConfig, maxBytes = 5 * 1024 * 1024 }) {
  let queue = Promise.resolve();
  async function appendLogLine(line) {
    await fs.mkdir(path.dirname(logPath), { recursive: true });
    const stat = await fs.stat(logPath).catch(error => {
      if (error.code !== 'ENOENT') throw error;
    });
    if (stat?.size >= maxBytes) {
      for (let i = maxFiles; i > 0; i--) {
        const from = i === 1 ? logPath : `${logPath}.${i - 1}`;
        await fs.rename(from, `${logPath}.${i}`).catch(error => {
          if (error.code !== 'ENOENT') throw error;
        });
      }
    }
    await fs.appendFile(logPath, line, { mode: 0o600 });
    if (process.platform !== 'win32') await fs.chmod(logPath, 0o600).catch(() => {});
  }

  function pushTrace(entry, { noTrace = false } = {}) {
    counters.traceSeq += 1;
    noTrace ||= Boolean(runtimeConfig.noTraceMode || runtimeConfig.privateMode
      || entry?.gate === 'private_mode' || entry?.gate === 'private_keyword');
    const record = {
      id: `tr_${counters.traceSeq}_${Date.now()}`,
      ts: Date.now(),
      ...(noTrace ? structuralTrace(entry, runtimeConfig.noTraceMode) : scrub(entry)),
    };
    traceRing.unshift(record);
    if (traceRing.length > TRACE_RING_LIMIT) {
      traceRing.length = TRACE_RING_LIMIT;
    }
    if (noTrace || !logPath) return;
    // Snapshot before queuing so later mutations cannot alter the disk record.
    try {
      const line = `${JSON.stringify(record)}\n`;
      queue = queue.then(() => appendLogLine(line)).catch(() => {});
      return queue;
    } catch { /* A malformed trace must not interrupt recall. */ }
  }

  return pushTrace;
}
