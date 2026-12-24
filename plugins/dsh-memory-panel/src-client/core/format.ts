import type { RecordData } from './api';

export const prefersReducedMotion = () => {
  try {
    return Boolean(typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches);
  } catch {
    return false;
  }
};

export function formatKb(bytes: number) {
  return (Number(bytes || 0) / 1024).toFixed(1);
}

export function formatTime(ts: unknown) {
  if (ts == null || ts === '') return '-';
  let d;
  if (typeof ts === 'string' && !/^\d+(\.\d+)?$/.test(ts.trim())) {
    d = new Date(ts);
  } else {
    const num = Number(ts);
    if (!Number.isFinite(num)) return '-';
    const ms = num > 1e12 ? num : num * 1000;
    d = new Date(ms);
  }
  if (Number.isNaN(d.getTime())) return '-';
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function canItemRetire(item: RecordData) {
  if (!item) return false;
  if (typeof item.can_retire === 'boolean') return item.can_retire;
  const idStr = String(item.id || '');
  const ttype = String(item.target_type || '');
  if (idStr.startsWith('hot:')) return false;
  if (ttype === 'USER.md' || ttype === 'MEMORY.md' || ttype === 'hot') return false;
  return true;
}

export const isColdItem = (item: RecordData) => item?.archive_id != null || String(item?.id).startsWith('cold:');

export function memoryKindLabel(kind: string, debug: boolean) {
  if (debug) return kind;
  return ({
    episode: '情景事件',
    fact: '事实',
    chunk: '文档片段',
    preference: '偏好',
    boundary: '边界规则',
    promise: '约定事项',
    correction: '纠错规则',
    hot: '热层记忆',
    retired: '已退役',
  } as Record<string, string>)[kind] || '记忆';
}
