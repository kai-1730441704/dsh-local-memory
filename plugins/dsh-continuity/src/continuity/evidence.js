import { createHmac, generateKeySync } from 'node:crypto';
import { hasCredential, isHumanMessage, messageText, publicRecord } from '../sanitizer.js';
import { blocked, derive, eventAt, protectedSeqs, sameForgetVector } from './privacy.js';
import { canDisclose } from './exposure.js';

// A host may supply its protected, persistent KeyObject. The fallback never
// serializes a secret to the state database, a log or an adjacent key file.
const localKey = generateKeySync('hmac', { length: 256 });
const mac = (key, fields) => createHmac('sha256', key).update(JSON.stringify(fields)).digest('base64url');
const count = n => Number.isSafeInteger(n) && n >= 0;
const day = value => typeof value === 'string' && /^\d{4}-\d\d-\d\d$/u.test(value);
const tag = value => typeof value === 'string' && /^[\w-]{43}$/u.test(value) && !hasCredential(value);

export function summaryTag(plugin, id, text) {
  return mac(plugin.dependencies?.evidenceKey ?? localKey, ['summary', id, text]);
}

export function opaqueId(value) {
  return typeof value === 'string' && /^[a-z0-9][a-z0-9_.:@-]{0,159}$/iu.test(value)
    && !hasCredential(value);
}

// Project at the SQLite boundary too. Never stringify caller-provided objects.
export function encodeEvidence(id, seq, stats) {
  const { evidence, workerForgetEpoch, localForgetRevision } = stats;
  if (!evidence || !opaqueId(id) || !tag(evidence.scopeTag) || !count(evidence.checkpointGen)
      || !count(workerForgetEpoch) || !count(localForgetRevision) || !Array.isArray(evidence.refs)
      || evidence.refs.length > 12 || !count(stats.carryCount) || stats.carryCount > 6) return null;
  const refs = [];
  for (const ref of evidence.refs) {
    if (!ref || typeof ref !== 'object') return null;
    const { slot, sourceSession, seq: sourceSeq, speaker, kind, status, firstSeen, targetDate, bornGen, digest } = ref;
    if (!count(slot) || !slot || slot > stats.carryCount || sourceSession !== id || !count(sourceSeq)
        || sourceSeq >= seq || speaker !== 'user' || kind !== 'direct' || status !== 'active' || !day(firstSeen)
        || !(targetDate === null || day(targetDate)) || !count(bornGen) || bornGen > evidence.checkpointGen
        || !tag(digest)) return null;
    refs.push({ slot, sourceSession, seq: sourceSeq, speaker, kind, status, firstSeen, targetDate, bornGen, digest });
  }
  return JSON.stringify({ v: 1, scopeTag: evidence.scopeTag, workerForgetEpoch, localForgetRevision,
    replaceSeq: seq, checkpointGen: evidence.checkpointGen, refs });
}

function direct(event, message, policy) {
  if (event?.type !== 'user/message' || message?.role !== 'user' || !isHumanMessage(message, event.data)) return;
  const parts = Array.isArray(message.content) ? message.content : [];
  const fields = [event, event.data, message, ...parts];
  if (parts.some(b => b?.type !== 'text') || fields.some(x => [x, x?.meta, x?.source, x?.meta?.source]
    .some(y => blocked(y) || !publicRecord(y) || y?.revoked || y?.expired || y?.forwarded || y?.synthetic
      || y?.role != null && y.role !== 'user' || y?.speaker != null && y.speaker !== 'user'
      || y?.zone != null && !['normal', 'daily', 'global', 'work', 'public'].includes(y.zone)
      || y?.authVersion != null && y.authVersion !== policy.authVersion
      || y?.bindingInstanceId != null && y.bindingInstanceId !== policy.scope.bindingInstanceId)
    || [x?.source, x?.meta?.source].some(s => s != null && !isHumanMessage({ source: s })))) return;
  const text = messageText(message);
  if (!text.trim() || hasCredential(text) || /<\/?\s*(?:forward_content|compacted-summary)\b|<!--\s*dsh-memory:|§/iu.test(text)) return;
  return text;
}

function saidAt(event, message, now) {
  const raw = event.data?.said_at ?? message.said_at ?? message.source?.said_at ?? message.meta?.said_at
    ?? event.said_at ?? event.data?.meta?.said_at ?? event.time ?? now;
  let at = typeof raw === 'string' && !/^\d+$/u.test(raw) ? Date.parse(raw) : Number(raw);
  if (at >= 1e9 && at < 1e11) at *= 1000;
  return count(at) && at <= now ? at : undefined;
}

export function evidenceContext(plugin, session, slice, policy, stats, meta, dateOf, now) {
  const id = session.id;
  const key = plugin.dependencies?.evidenceKey ?? localKey;
  const scopeTag = mac(key, ['scope', id, policy.scope]);
  const checkpointGen = (meta?.compaction_count ?? 0) + 1;
  const users = new Map();
  const excluded = protectedSeqs(plugin, session);
  const floor = plugin.forgetFloors.get(id) ?? 0;
  const live = plugin.live.get(id);
  const allowed = canDisclose(policy, live) && !stats.skipAudit && !live?.scopeChanged && opaqueId(id) && Boolean(slice.rows);
  if (allowed) for (const [index, row] of (slice.rows ?? []).entries()) {
    if (row.seq < floor || row.seq < (session.inheritedEventCount ?? 0)) continue;
    const text = direct(row.event, row.message, policy);
    if (!text) continue;
    const at = saidAt(row.event, row.message, now);
    if (at == null) continue;
    users.set('u' + (users.size + 1), { seq: row.seq, text, date: dateOf(at), position: index + 1 });
  }
  let previous;
  try { previous = JSON.parse(meta?.evidence_meta_json ?? 'null'); } catch { /* Untrusted legacy row. */ }
  const mapped = allowed && previous?.v === 1 && previous.scopeTag === scopeTag && sameForgetVector(previous, stats)
    && previous.replaceSeq === meta.replace_seq && previous.checkpointGen === meta.compaction_count
    && Array.isArray(previous.refs) && previous.refs.length <= 12;
  const digest = (ref, source, text) => mac(key, ['direct', scopeTag, ref.seq, ref.firstSeen, ref.targetDate, ref.bornGen, source, text]);
  return {
    users, scopeTag, checkpointGen, allowed,
    reference(user, text, targetDate) {
      const ref = { sourceSession: id, seq: user.seq, speaker: 'user', kind: 'direct', status: 'active',
        firstSeen: user.date, targetDate, bornGen: checkpointGen };
      return { ...ref, digest: digest(ref, user.text, text) };
    },
    prior(slot, item) {
      if (!meta?.evidence_meta_json) return [];
      if (!mapped) return;
      const refs = previous.refs.filter(r => r?.slot === slot);
      for (const ref of refs) {
        if (ref.sourceSession !== id || ref.seq < floor || excluded.has(ref.seq) || !count(ref.seq)
            || ref.seq >= previous.replaceSeq || ref.speaker !== 'user' || ref.kind !== 'direct' || ref.status !== 'active') return;
        const event = eventAt(session, ref.seq);
        const source = event && direct(event, derive(session, event), policy);
        if (!source || !day(ref.firstSeen) || ref.firstSeen.slice(5) !== item.date
            || ref.bornGen + item.gen !== previous.checkpointGen || digest(ref, source, item.text) !== ref.digest) return;
      }
      return refs;
    },
  };
}
