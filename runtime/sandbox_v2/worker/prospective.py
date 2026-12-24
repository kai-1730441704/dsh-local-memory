"""Prospective follow-up loop RPC handlers."""
import time

from .. import prospective
from ..core.worker_base import JsonRpcError
from ..policy_tuning import LOOP_POLICY
from ..privacy_guard import origin, save_origin


def _opt_now_sec(self, params):
    raw = params.get("now_sec")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise JsonRpcError(-32602, "now_sec must be a number")
    return float(raw)


def prospective_list_due(self, params):
    if self._private(params) or self._shielded(params):
        return {"items": [], "redacted": True}
    now_sec = _opt_now_sec(self, params)
    limit = self._integer(params, "limit", LOOP_POLICY["snapshot_limit"], 1, LOOP_POLICY["snapshot_limit"])
    allow_private = not self._shielded(params) and params.get("allow_private", params.get("allowPrivate", True)) is True
    rows = prospective.list_due_prospective_loops(
        self._conn,
        now_sec=now_sec,
        limit=limit,
        allow_private=allow_private,
        read_only=self.read_only,
    )
    return {"items": rows}


def prospective_consume(self, params):
    if self._private(params) or self._no_trace(params):
        return {"ok": False, "skipped": "protected"}
    if "operation" in params or params.get("reason") in prospective._CLOSE_REASONS:
        result = prospective.consume_action(self._conn, params)
        if result.get("applied"):
            self._dirty.set()
            self._notify_memory_updated()
        return result
    loop_id = self._positive_id(params.get("loop_id", params.get("id")), "loop_id")
    status = self._text(params, "status", "consumed")
    now_sec = _opt_now_sec(self, params)
    instance = params.get("loop_instance_id")
    if instance is not None and not isinstance(instance, str):
        raise JsonRpcError(-32602, "loop_instance_id must be a string")
    updated = prospective.mark_prospective_loop(
        self._conn,
        loop_id,
        status,
        now_sec=now_sec,
        instance=instance,
    )
    if updated:
        self._dirty.set()
        self._notify_memory_updated()
    return {"ok": True, "updated": updated, "id": loop_id, "status": status}


def prospective_upsert(self, params):
    if self._private(params) or self._no_trace(params) or self._shielded(params):
        return {"ok": False, "skipped": "protected"}
    item = params.get("item") if isinstance(params.get("item"), dict) else params
    source_user_text = params.get("source_user_text")
    source_assistant_text = params.get("source_assistant_text")
    if source_user_text is not None and not isinstance(source_user_text, str):
        raise JsonRpcError(-32602, "source_user_text must be a string")
    if source_assistant_text is not None and not isinstance(source_assistant_text, str):
        raise JsonRpcError(-32602, "source_assistant_text must be a string")
    now_sec = _opt_now_sec(self, params)
    row = prospective.upsert_prospective_loop(
        self._conn,
        item,
        source_user_text=source_user_text,
        source_assistant_text=source_assistant_text,
        now=time.time() if now_sec is None else now_sec,
    )
    if row:
        scope_meta = origin(params)
        if scope_meta:
            save_origin(self._conn, "loop", row["id"], scope_meta)
        self._dirty.set()
        self._notify_memory_updated()
    return {"ok": bool(row), "item": row}
