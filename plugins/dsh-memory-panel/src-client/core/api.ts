export type RecordData = Record<string, any>;
export interface Connection {
  rpc: { call(path: string, endpoint: string, payload: RecordData): Promise<RecordData> };
}
export type PanelApi = (endpoint: string, payload?: RecordData) => Promise<RecordData>;

export async function callMemoryPanelApi(connection: Connection, endpoint: string, payload: RecordData = {}): Promise<RecordData> {
  const res = await connection.rpc.call('/dsh-mem', endpoint, payload);
  if (res && typeof res === 'object' && 'ok' in res) {
    if (res.ok === true && 'value' in res) return res.value;
    if (res.ok === false) {
      const err: Error & { code?: string; details?: unknown } = new Error(res.error?.message || 'RPC Error');
      if (res.error?.code) err.code = res.error.details?.code ?? res.error.code;
      if (res.error?.details) err.details = res.error.details;
      throw err;
    }
  }
  return res;
}

export const shieldedReply = (data?: RecordData | null) => Boolean(data?.shielded || data?.workLocked || data?.redacted
  || data?.workLock || data?.workLockManual || data?.isWork || data?.veiled || data?.bystanderFrozen
  || data?.forgetFrozen || data?.noTrace || data?.noTraceMode || data?.autoRecall?.config?.noTraceMode);

export function readOverview(data: RecordData, sessionId: string) {
  const privateMode = data?.autoRecall?.config?.privateMode;
  if ((data?.session_id != null && data.session_id !== sessionId) ||
      (typeof privateMode !== 'boolean' && typeof data?.shielded !== 'boolean')) {
    throw new Error('无法确认隐私状态');
  }
  return { ...data, session_id: sessionId, privateMode: Boolean(data.privateMode || privateMode), shielded: shieldedReply(data) };
}

export function messageOf(error: unknown) {
  return error instanceof Error ? error.message : String((error as RecordData)?.message ?? error);
}
