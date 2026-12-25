export const parseBoolean = val => val === true || val === 'true' || val === 1;

export function service(ctx, key) {
  try {
    return ctx?.get?.(key) ?? ctx?.[key];
  } catch {
    return undefined;
  }
}

function checkPeer(peer) {
  const kind = peer?.principal?.kind;
  if (typeof kind !== 'string' || !kind) return 503;
  if (peer.signal?.aborted) return 401;
  return kind === 'owner' ? null : 403;
}

// A supplied webServer peer is authoritative. Legacy admission must also provide
// a principal on success. A rejection-only adapter can still report 401 or 403.
export function createOwnerCheck(ctx) {
  const bindings = new Set();
  for (const key of ['connection:authentication', 'connection.authentication']) {
    try {
      ctx?.inject?.(['connection', key], scope => {
        const binding = { scope };
        bindings.add(binding);
        return () => { bindings.delete(binding); };
      });
    } catch { /* The other DSH version may reject this key. */ }
  }

  return (conn, req, peer) => {
    try {
      if (peer !== undefined) return checkPeer(peer);
      const active = [...bindings].at(-1);
      const connection = active ? active.scope.connection : conn;
      const admit = typeof connection?.admit === 'function';
      const decision = admit ? connection.admit(req) : connection?.requestRejection?.(req);
      if (typeof decision?.then === 'function') {
        Promise.resolve(decision).catch(() => {});
        return 503;
      }
      const status = admit ? decision?.rejection : decision;
      if (status != null) return status === 401 || status === 403 ? status : 503;
      return admit ? checkPeer(decision?.peer) : 503;
    } catch {
      return 503;
    }
  };
}

// Return UTF-8 text so each RPC can retain its own JSON parsing and envelope errors.
export function readJsonBody(req, options = {}) {
  const limitBytes = typeof options === 'number' ? options : options.limitBytes ?? 64 * 1024;
  if (!Number.isSafeInteger(limitBytes) || limitBytes < 0) throw new RangeError('Invalid body limit');
  return new Promise(resolve => {
    const chunks = [];
    let bytes = 0;
    let settled = false;

    function settle(result) {
      if (settled) return;
      settled = true;
      req.off('data', onData);
      req.off('end', onEnd);
      req.off('aborted', onFailure);
      req.off('close', onClose);
      chunks.length = 0;
      resolve(result);
    }

    function onFailure() {
      settle({ status: 400, message: 'invalid request body' });
    }
    function onClose() {
      if (!settled) onFailure();
    }
    function onEnd() {
      settle({ text: Buffer.concat(chunks, bytes).toString('utf8') });
    }
    function onData(chunk) {
      const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      bytes += buffer.length;
      if (bytes > limitBytes) {
        settle({ status: 413, message: 'payload too large' });
        req.resume();
        return;
      }
      chunks.push(buffer);
    }

    // Aborts and draining an oversized body can both emit errors after settlement.
    req.on('error', onFailure);
    if (req.destroyed || req.aborted || req.readableEnded) return onFailure();
    req.once('aborted', onFailure);
    req.once('close', onClose);
    req.once('end', onEnd);
    req.on('data', onData);
  });
}

export function writeResponse(res, status, contentType, body, extraHeaders = {}) {
  if (res.headersSent || res.destroyed) return;
  const headers = Object.fromEntries(Object.entries(extraHeaders).map(([k, v]) => [k.toLowerCase(), v]));
  res.writeHead(status, {
    ...headers,
    'content-type': contentType,
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
  });
  res.end(body);
}

export function writeJson(res, status, data, extraHeaders = {}) {
  if (res.headersSent || res.destroyed) return;
  writeResponse(res, status, 'application/json; charset=utf-8', JSON.stringify(data), extraHeaders);
}

export function createSseHub({
  maxClients = 32, heartbeatMs = 15_000, maxBackpressureBytes = 64 * 1024, onClientCountChange,
} = {}) {
  for (const limit of [maxClients, heartbeatMs, maxBackpressureBytes]) {
    if (!Number.isSafeInteger(limit) || limit < 0) throw new RangeError('Invalid SSE limit');
  }
  const clients = new Map();
  let disposed = false;
  let timer;

  function changed() {
    if (!clients.size) {
      clearInterval(timer);
      timer = undefined;
    } else if (!timer && heartbeatMs) {
      timer = setInterval(() => send(': heartbeat\n\n'), heartbeatMs);
      timer.unref();
    }
    try {
      onClientCountChange?.(clients.size);
    } catch {
      // A failing observer must not interrupt removal of the remaining clients.
    }
  }

  function remove(client, action) {
    const { res, onClose, onError, onDrain } = client;
    if (clients.get(res) !== client) return;
    clients.delete(res);
    res.off('close', onClose);
    res.off('error', onError);
    res.off('drain', onDrain);
    client.pending = '';
    try {
      if (action && !res.destroyed) res[action]();
    } catch {
      // A disconnected response may already be closed.
    }
    changed();
  }

  function write(client, frame) {
    const { res } = client;
    if (res.destroyed || res.writableEnded) return remove(client);
    const buffered = res.writableLength ?? 0;
    if (buffered > maxBackpressureBytes) return remove(client, 'destroy');
    if (client.blocked) {
      client.bytes += Buffer.byteLength(frame);
      if (buffered + client.bytes > maxBackpressureBytes) return remove(client, 'destroy');
      client.pending += frame;
      return;
    }
    try {
      const accepted = res.write(frame);
      if (clients.get(res) !== client) return;
      if (res.writableLength > maxBackpressureBytes) return remove(client, 'destroy');
      if (accepted === false) {
        // write(false) already accepted this frame. Queue only subsequent frames.
        // Some response adapters don't expose the socket's pending byte count.
        client.bytes = res.writableLength ? 0 : Buffer.byteLength(frame);
        if (client.bytes > maxBackpressureBytes) return remove(client, 'destroy');
        client.blocked = true;
        res.once('drain', client.onDrain);
      }
    } catch {
      remove(client, 'destroy');
    }
  }

  function send(frame) {
    for (const client of clients.values()) write(client, frame);
  }

  function add(res) {
    if (res.headersSent || res.destroyed || res.writableEnded || clients.has(res)) return false;
    if (disposed || clients.size >= maxClients) {
      writeResponse(res, 503, 'text/plain; charset=utf-8', 'event stream unavailable');
      return false;
    }
    const client = {
      res, blocked: false, pending: '', bytes: 0,
      onClose: () => remove(client),
      onError: () => remove(client, 'destroy'),
      onDrain() {
        const pending = client.pending;
        client.blocked = false;
        client.pending = '';
        client.bytes = 0;
        if (pending) write(client, pending);
      },
    };
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      'x-accel-buffering': 'no',
      'x-content-type-options': 'nosniff',
      connection: 'keep-alive',
    });
    clients.set(res, client);
    res.once('close', client.onClose);
    res.once('error', client.onError);
    changed();
    if (clients.has(res)) write(client, 'event: ready\ndata: {"ok":true}\n\n');
    return clients.has(res);
  }

  function broadcast(event, data = {}) {
    if (disposed || !clients.size) return;
    if (typeof event !== 'string' || /[\r\n]/u.test(event) || event.includes('\0')) {
      throw new TypeError('Invalid SSE event name');
    }
    send(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
  }

  function dispose() {
    disposed = true;
    for (const client of clients.values()) remove(client, client.blocked ? 'destroy' : 'end');
  }

  return { add, broadcast, dispose, get size() { return clients.size; } };
}

// Cordis may run setup more than once. Each cleanup belongs to just one run.
export function bindScopedEffect(ctx, setup) {
  let active;
  let disposed = false;
  let detach;

  function activate() {
    if (disposed) return;
    active?.();
    if (disposed) return;
    let resource;
    function unregister() {
      if (typeof resource === 'function') return resource();
      if (typeof resource?.unregister === 'function') return resource.unregister();
      return resource?.dispose?.();
    }
    function cleanup() {
      if (active !== cleanup) return;
      active = undefined;
      return unregister();
    }
    active = cleanup;
    try {
      resource = setup(ctx);
    } catch (error) {
      if (active === cleanup) active = undefined;
      throw error;
    }
    // A registration can synchronously cause a reload or dispose its own scope.
    if (active !== cleanup) unregister();
    return cleanup;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    try {
      return active?.();
    } finally {
      if (typeof detach === 'function') detach();
    }
  }

  try {
    if (typeof ctx?.effect === 'function') {
      detach = ctx.effect(activate);
    } else {
      const subscription = ctx?.on?.('dispose', dispose);
      detach = typeof subscription === 'function' ? subscription : () => ctx?.off?.('dispose', dispose);
      activate();
    }
  } catch (error) {
    dispose();
    throw error;
  }
  return dispose;
}
