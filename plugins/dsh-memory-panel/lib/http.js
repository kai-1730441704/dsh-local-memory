import { HTTP_STATUS_SYM } from './routes.js';
import { bindScopedEffect, createOwnerCheck, writeJson } from './_shared/http-transport.js';

export function createHttpBinding({
  ctx, state, sseClients, rpcPath, invokeRpcEnvelope, writeRpcResponse,
  readRpcBody, badRpcRequest,
}) {
  const ownerRejection = createOwnerCheck(ctx);
  async function handleHttpRpc(conn, req, res, peer) {
    function rejectRequest(status, message) {
      req.on('error', () => {});
      req.resume();
      writeRpcResponse(res, status, 'text/plain', message);
    }

    const rejection = ownerRejection(conn, req, peer);

    if (rejection != null) {
      const message = rejection === 503 ? 'authentication unavailable' : rejection === 401 ? 'unauthorized' : 'forbidden';
      rejectRequest(rejection, message);
      return;
    }

    const pathname = (req.url ?? '').split('?', 1)[0];
    const prefix = `${rpcPath}/`;
    const endpoint = pathname.startsWith(prefix) ? pathname.slice(prefix.length) : '';

    if (req.method === 'GET' && endpoint === 'events') {
      sseClients.add(res);
      return;
    }

    if (
      req.method !== 'POST' ||
      endpoint === '.' ||
      endpoint === '..' ||
      !/^[A-Za-z0-9_$.-]+$/.test(endpoint)
    ) {
      rejectRequest(404, 'not found');
      return;
    }

    const contentType = req.headers['content-type'];
    if (
      typeof contentType !== 'string' ||
      contentType.split(';', 1)[0].trim().toLowerCase() !== 'application/json'
    ) {
      rejectRequest(415, 'content type must be application/json');
      return;
    }

    const input = await readRpcBody(req);
    if (input.status != null) {
      writeRpcResponse(res, input.status, 'text/plain', input.message);
      return;
    }
    if (res.headersSent || res.destroyed) return;

    let body;
    try {
      body = JSON.parse(input.text);
    } catch {
      writeRpcResponse(res, 400, 'text/plain', 'body is not JSON');
      return;
    }

    const rpcId = typeof body?.rpcId === 'string' ? body.rpcId : 'invalid-request';
    let result;
    if (
      body === null ||
      typeof body !== 'object' ||
      Array.isArray(body) ||
      body.type !== 'client-request' ||
      typeof body.rpcId !== 'string' ||
      typeof body.method !== 'string'
    ) {
      result = badRpcRequest('invalid client-request message');
    } else if (body.method !== endpoint) {
      result = badRpcRequest(
        `method ${JSON.stringify(body.method)} does not match endpoint ${JSON.stringify(endpoint)}`
      );
    } else {
      result = await invokeRpcEnvelope(endpoint, body.payload);
    }

    const httpStatus = result?.[HTTP_STATUS_SYM] === 409 ? 409 : 200;
    writeJson(res, httpStatus, {
      type: 'server-response',
      rpcId,
      result,
    });
  }

  let rpcBinding = null;

  function releaseRpcBinding(binding) {
    if (!binding || rpcBinding !== binding) return;
    rpcBinding = null;
    try {
      return binding.dispose?.();
    } finally {
      binding.detach?.();
    }
  }

  function bindConnection(webCtx, probing = false) {
    if (state.disposed || rpcBinding) return;

    let webServer;
    let conn;
    try {
      webServer = webCtx.webServer;
      conn = webCtx.connection ?? webCtx.get?.('connection');
    } catch (err) {
      if (
        probing &&
        (err?.message === 'cannot get property "webServer" without inject' ||
          err?.message === 'cannot get property "connection" without inject')
      ) {
        return;
      }
      throw err;
    }
    if (conn == null) return;

    const http = typeof webServer?.register === 'function';
    if (!http && typeof conn.rpc?.handle !== 'function') return;
    const binding = {};
    rpcBinding = binding;
    const release = () => releaseRpcBinding(binding);
    try {
      binding.dispose = bindScopedEffect(webCtx, () => http
        ? webServer.register({
            kind: 'prefix',
            path: rpcPath,
            auth: 'required',
            handler: (req, res, peer) => handleHttpRpc(conn, req, res, peer),
          })
        : conn.rpc.handle(rpcPath, invokeRpcEnvelope));
      // Registration may synchronously trigger panel shutdown.
      if (rpcBinding !== binding) binding.dispose();
      else if (webCtx !== ctx && typeof webCtx.on === 'function') {
        // A child scope can disappear while the panel remains mounted.
        const off = webCtx.on('dispose', release);
        binding.detach = typeof off === 'function' ? off : () => webCtx.off?.('dispose', release);
      }
      return release;
    } catch (error) {
      release();
      throw error;
    }
  }

  return { bindConnection, release: () => releaseRpcBinding(rpcBinding) };
}
