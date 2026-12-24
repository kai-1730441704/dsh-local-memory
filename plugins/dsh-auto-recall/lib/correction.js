import { RECALL_POLICY } from './policy-tuning.js';
import { siblingEntries } from './hot-ranking.js';

export const CORRECTION_CUE = '[记忆纠偏] 用户刚指出先前记忆有误，请自然承认并以最新说法为准。';

export async function awaitCorrection(sendTurn, priorItems = []) {
  let timer;
  try {
    const reply = await Promise.race([
      sendTurn(),
      new Promise((resolve) => { timer = setTimeout(resolve, RECALL_POLICY.correctionTimeoutMs); }),
    ]);
    if (!Array.isArray(reply?.contested) || !priorItems.length) return reply;
    // The database already hides the contested row by the time we search.
    // Its previous excerpt can still identify a duplicate under another ID.
    const ids = new Set(reply.contested.map(memoryId));
    const excerpts = priorItems.filter((item) => ids.has(memoryId(item.mem_id ?? item.id))).map((item) => item.text);
    return { ...reply, quarantined_texts: [...(reply.quarantined_texts || []), ...excerpts] };
  } finally {
    clearTimeout(timer);
  }
}

const comparable = (s) => String(s || '').normalize('NFKC').toLowerCase().replace(/\s+/gu, '');
const memoryId = (id) => String(id ?? '').replace(/^(?:memory|mem):/u, '');

export function withoutContested(items, result) {
  // A timeout cannot establish which of the stale results are safe to show.
  if (!result || result.skipped || result.redacted || result.accepted === false) return [];
  const ids = new Set();
  const texts = new Set();
  for (const group of [result.contested, result.quarantined_ids, result.quarantined]) {
    if (!Array.isArray(group)) continue;
    for (const item of group) {
      const id = memoryId(item?.mem_id ?? item?.memory_id ?? item?.id ?? item);
      if (id) ids.add(id);
      if (item?.text) texts.add(comparable(item.text));
    }
  }
  for (const text of result.quarantined_texts || []) texts.add(comparable(text));
  const blocked = (item) => !item || item.quarantine_state === 'contested'
    || ids.has(memoryId(item.mem_id ?? item.memory_id ?? item.id));
  for (const item of items) {
    if (blocked(item) && item?.text) texts.add(comparable(item.text));
  }
  const permitted = (item) => {
    if (blocked(item)) return false;
    const content = comparable(item.text || item.snippet);
    for (const text of texts) {
      if (content && text && (content.includes(text) || text.includes(content))) return false;
    }
    return true;
  };
  return items.filter(permitted).map((item) => !item.sibling_context ? item : ({
    ...item, sibling_context: siblingEntries(item.sibling_context).filter(permitted),
  }));
}
