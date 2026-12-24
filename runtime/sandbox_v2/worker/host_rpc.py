import threading
from typing import NamedTuple


class HostCall(NamedTuple):
    request_id: str
    entry: dict


class HostRpcBridge:
    """P0-1: Bidirectional NDJSON reverse RPC bridge (Worker -> Host host.llm_complete)."""

    requires_authorization = True

    def __init__(self, worker):
        self._worker = worker
        self._lock = threading.Lock()
        self._seq = 0
        self._pending = {}
        self._closed = False

    def reset_open(self):
        with self._lock:
            self._closed = False

    def can_serve(self):
        with self._lock:
            closed = self._closed
        return bool(
            not closed
            and self._worker._serving
            and not self._worker._closing
            and not self._worker._stop.is_set()
        )

    def complete(self, system, user, *, max_tokens=1024, timeout=50.0, defer=False, caller=None,
                 reasoning_effort=None):
        # defer hands off NDJSON synchronously. finish waits outside dispatch locks.
        handle = self.begin(system, user, max_tokens=max_tokens, caller=caller, reasoning_effort=reasoning_effort)
        return handle if defer or isinstance(handle, dict) else self.finish(handle, timeout)

    def begin(self, system, user, *, max_tokens=1024, caller=None, reasoning_effort=None) -> HostCall | dict:
        if not self._worker.queue.cloud_llm_enabled:
            return {"ok": True, "skipped": "cloud_disabled"}
        if not self.can_serve():
            return {"ok": False, "error": "route_unavailable"}
        ev = threading.Event()
        with self._lock:
            if self._closed or not self._worker._serving or self._worker._closing or self._worker._stop.is_set():
                return {"ok": False, "error": "route_unavailable"}
            self._seq += 1
            rid = f"host-{self._seq}"
            entry = {"event": ev, "response": None}
            self._pending[rid] = entry
        try:
            self._worker.write_response({
                "jsonrpc": "2.0",
                "id": rid,
                "method": "host.llm_complete",
                "params": {
                    **(caller or {}),
                    "system": system,
                    "user": user,
                    "purpose": "dsh-mem-distill",
                    **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}),
                    "max_tokens": 2048 if max_tokens >= 2048 else 1024,
                },
            })
        except (OSError, ValueError):
            with self._lock:
                self._pending.pop(rid, None)
            return {"ok": False, "error": "network_error"}

        return HostCall(rid, entry)

    @staticmethod
    def is_abort_handle(value):
        return isinstance(value, HostCall)

    def abort(self, handle: HostCall):
        rid, entry = handle
        with self._lock:
            if entry.get("aborted"):
                return
            entry["aborted"] = True
            entry["response"] = {"result": {"ok": False, "error": "aborted", "cancelled": True}}
            entry["event"].set()
        try:
            self._worker.write_response({"jsonrpc": "2.0", "method": "host.abort", "params": {"id": rid}})
        except (OSError, ValueError):
            pass

    def finish(self, handle: HostCall, timeout=50.0):
        rid, entry = handle
        entry["event"].wait(timeout)
        with self._lock:
            done = self._pending.pop(rid, entry)
            closed = self._closed
        if closed or self._worker._stop.is_set() or self._worker._closing:
            return {"ok": False, "error": "aborted", "cancelled": True}
        resp = done.get("response")
        if resp is None:
            self.abort(handle)
            return {"ok": False, "error": "network_error"}
        if resp.get("error") is not None:
            return {"ok": False, "error": "network_error"}
        res = resp.get("result")
        if isinstance(res, dict):
            return res
        return {"ok": False, "error": "network_error"}

    def resolve_response(self, msg):
        rid = msg.get("id")
        with self._lock:
            entry = self._pending.get(rid)
            if entry is not None and not entry.get("aborted"):
                entry["response"] = msg
                entry["event"].set()
        return True

    def abort_all(self):
        with self._lock:
            self._closed = True
            pending = [HostCall(*item) for item in self._pending.items()]
        for handle in pending:
            self.abort(handle)
