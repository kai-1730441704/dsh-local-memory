import { readJsonBody, writeResponse } from './_shared/http-transport.js';
import { HTTP_STATUS_SYM } from './routes.js';

export function createRpcEnvelope({ dispatchRpc, buildDegradedOverview }) {
  function rpcErrorMessage(err) {
    try {
      return String(err?.message || err);
    } catch {
      return 'RPC Error';
    }
  }

  async function handleRpc(endpoint, payload) {
    try {
      return await dispatchRpc(endpoint, payload);
    } catch (err) {
      if (endpoint !== 'overview') throw err;

      const message = rpcErrorMessage(err);
      try {
        return await buildDegradedOverview(message);
      } catch {
        return { status: 'degraded', error: message };
      }
    }
  }

  const rpcPath = '/dsh-mem';
  const rpcBodyLimit = 4 * 1024 * 1024;

  async function invokeRpcEnvelope(endpoint, payload) {
    try {
      if (typeof endpoint === 'object' && endpoint !== null) {
        payload = endpoint.payload ?? endpoint;
        endpoint = endpoint.endpoint;
      }

      const value = await handleRpc(endpoint, payload);
      return { ok: true, value: value ?? null };
    } catch (err) {
      if (err?.httpStatus === 409 || err?.message === 'debug_frozen') {
        const frozen = { ok: false, error: 'debug_frozen' };
        Object.defineProperty(frozen, HTTP_STATUS_SYM, { value: 409 });
        return frozen;
      }
      return {
        ok: false,
        error: {
          code: 'dsh-mem/error',
          message: rpcErrorMessage(err),
          details: Number.isInteger(err?.code) ? { code: err.code } : {},
        },
      };
    }
  }

  async function readRpcBody(req) {
    const input = await readJsonBody(req, rpcBodyLimit);
    return input.status === 400 ? { status: 400, message: 'body is not JSON' } : input;
  }

  function badRpcRequest(message) {
    return {
      ok: false,
      error: {
        code: 'gateway/bad-request',
        message,
        details: { issues: [] },
      },
    };
  }

  return { rpcPath, invokeRpcEnvelope, writeRpcResponse: writeResponse, readRpcBody, badRpcRequest };
}
