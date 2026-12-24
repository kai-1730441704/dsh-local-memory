import json

from .. import retrieval


def _dispatch_served(self, line):
    # P0-1: Intercept Host -> Worker reverse RPC responses ('host-*', no 'method') BEFORE _submit_request.
    try:
        parsed = json.loads(line, parse_constant=self._reject_json_constant, parse_float=self._parse_json_float)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return self._rpc_error(None, -32700, "Parse error")
    if (isinstance(parsed, dict) and isinstance(parsed.get("id"), str)
            and parsed["id"].startswith("host-") and "method" not in parsed):
        self._host_bridge.resolve_response(parsed)
        return None
    if parsed == []:
        return self._rpc_error(None, -32600, "Invalid Request")
    return self._submit_request(parsed)


def _submit_request(self, request):
    # Only standalone status probes may bypass ordinary request ordering.
    if (isinstance(request, dict) and request.get("jsonrpc") == "2.0"
            and request.get("method") == "privacy.status" and "id" in request
            and type(request["id"]) in (type(None), str, int, float)
            and isinstance(request.get("params", {}), dict)):
        if not self._privacy_slots.acquire(blocking=False):
            return self._rpc_error(request["id"], -32005, "worker queue busy")
        self._privacy_reads.submit(_complete_privacy, self, request, self._privacy_barrier)
        return None

    # Submit panel reads and inference in the same FIFO as writes so they
    # cannot jump ahead of an earlier mutation still waiting for dispatch.
    batch = isinstance(request, list)
    entries = request if batch else [request]
    barrier = any(isinstance(r, dict) and r.get("method") in (
        "privacy.sync", "memory.forget", "memory.permanent_forget", "memory.retire",
        "session.rollover_owner_refs", "recall.clear_prewarm") for r in entries)
    if barrier:
        retrieval.clear_prewarm_cache()
    if not self._serial_slots.acquire(blocking=False):
        errors = [self._rpc_error(r["id"], -32005, "worker queue busy")
                  for r in entries if isinstance(r, dict) and "id" in r]
        return (errors if batch else errors[0]) if errors else None
    # A purge may arrive while this request is still queued, even when the
    # queue is too full to accept the purge RPC itself.
    revision = retrieval.prewarm_revision()
    future = self._serial.submit(_complete_serial, self, request, revision)
    if barrier:
        # A reconciliation request after a *timed out* erase must not overtake it.
        self._privacy_barrier = future
    return None


def _complete_serial(self, request, revision):
    self._request_state.prewarm_revision = revision
    try:
        if isinstance(request, list) and all(_inference_request(r) for r in request):
            if self._inference_slots.acquire(blocking=False):
                self._inferences.submit(_complete_inference, self, request, revision)
                return
            reply = [self._rpc_error(r["id"], -32005, "recall queue busy") for r in request if "id" in r]
        elif isinstance(request, list):
            reply = [r for item in request if (r := self._dispatch_one(item)) is not None]
        elif _inference_request(request) and "id" not in request:
            if self._inference_slots.acquire(blocking=False):
                self._inferences.submit(_complete_inference, self, request, revision)
            return
        else:
            reply = _route_request(self, request, revision)
        if reply:
            self.write_response(reply)
    finally:
        del self._request_state.prewarm_revision
        self._serial_slots.release()


def _complete_privacy(self, request, barrier):
    try:
        if barrier is not None:
            try:
                barrier.result()
            except Exception:
                # A failed erase must never be acknowledged as a successful status read.
                self.write_response(self._rpc_error(request["id"], -32603, "Internal error"))
                return
        self.write_response(self._dispatch_one(request, detached_read=True))
    finally:
        self._privacy_slots.release()


def _inference_request(request):
    if not isinstance(request, dict) or not isinstance(request.get("params",{}),dict):
        return False
    params = request.get("params",{})
    return (request.get("method") in ("recall.query", "recall.prewarm") or
            request.get("method")=="memory.search" and params.get("semantic") is True
            and params.get("reactivate_archive_id") is None)


def _route_request(self, request, revision):
    # Full audits and unfiltered searches can take a second. Keep these
    # snapshot reads off the latency-sensitive recall and turn channel.
    if (isinstance(request, dict) and request.get("jsonrpc") == "2.0" and "id" in request
            and type(request["id"]) in (type(None), str, int, float)):
        method, params = request.get("method"), request.get("params", {})
        if _inference_request(request):
            if not self._inference_slots.acquire(blocking=False):
                return self._rpc_error(request["id"], -32005, "recall queue busy")
            self._inferences.submit(_complete_inference, self, request, revision)
            return None
        if isinstance(params, dict) and (method in ("effective_config","health.status","llm.queue_status") or (
            method == "memory.search" and params.get("reactivate_archive_id") is None
            and params.get("semantic") is not True
        )):
            if not self._panel_slots.acquire(blocking=False):
                return self._rpc_error(request["id"], -32005, "sandbox panel read queue busy")
            # Asset hashing and searches can occupy both panel threads for seconds.
            if method == "health.status" and not params:
                with self._health_queue_lock:
                    self._health_waiters.append(request["id"])
                    if len(self._health_waiters) == 1:
                        self._health_reads.submit(_complete_health, self, request)
            else:
                pool = self._health_reads if method == "health.status" else self._panel_reads
                pool.submit(self._complete_panel_read, request)
            return None
    return self._dispatch_one(request)


def _complete_health(self, request):
    # Detach before BEGIN. Later arrivals may follow a write and need a new snapshot.
    with self._health_queue_lock:
        ids, self._health_waiters = self._health_waiters, []
    try:
        reply = self._dispatch_one(request, detached_read=True)
        for rid in ids:
            self.write_response({**reply, "id": rid})
    finally:
        self._panel_slots.release(len(ids))


def _complete_panel_read(self, request):
    try:
        self.write_response(self._dispatch_one(request, detached_read=True))
    finally:
        self._panel_slots.release()


def _complete_inference(self, request, revision):
    self._request_state.prewarm_revision = revision
    try:
        if isinstance(request, list):
            response = [reply for item in request if (reply := self._dispatch_one(item)) is not None]
        else:
            response = self._dispatch_one(request)
        if response:
            self.write_response(response)
    finally:
        del self._request_state.prewarm_revision
        self._inference_slots.release()
