import sqlite3
import time
from contextlib import closing, contextmanager, nullcontext

from .. import hot, retrieval
from ..core import db as core_db, governance as core_gov, io as core_io
from ..core.worker_base import JsonRpcError
from ..llm_queue import TaskRejected, cloud_disabled
from ..privacy_guard import epoch
from ..sandbox_guard import allowed_path, connect, database_path


class RecallChanged(Exception):
    def __init__(self, *, revoked=False):
        self.revoked = revoked
        super().__init__("recall authorization changed" if revoked else "recall content changed")


def recall_snapshot(self, session):
    conn = self._conn
    policy = self.queue._policy
    access = (policy(conn), policy(conn, session) if session else {}, dict(self.queue._permissions.get(session, {})))
    revisions = dict(conn.execute("SELECT k,v FROM meta WHERE k IN ('recall_revision','vector_cache_revision')"))
    return access, (epoch(conn), core_db.index_generation(conn), self._index_epoch, revisions)


@contextmanager
def inference(self, session):
    """Suspend request serialization while retrieval uses its own read connection."""
    if not getattr(self._request_state, "serialized", False):
        yield
        return
    if self._conn.in_transaction:
        raise RuntimeError("inference inside transaction")
    access, version = recall_snapshot(self, session)
    self._inflight_reads += 1
    self._inference_busy.set()
    self._dispatch_lock.release()
    try:
        yield
    finally:
        self._dispatch_lock.acquire()
        self._inflight_reads -= 1
        if not self._inflight_reads:
            self._inference_busy.clear()
    current, latest = recall_snapshot(self, session)
    if current != access:
        raise RecallChanged(revoked=True)
    if latest != version:
        raise RecallChanged


def _dispatch_one(_w2, self, request, *, detached_read=False):
    if type(request) is not dict or request.get("jsonrpc") != "2.0" or type(request.get("method")) is not str:
        return self._rpc_error(None, -32600, "Invalid Request")
    rid = request.get("id")
    if rid is not None and type(rid) not in (str, int, float):
        return self._rpc_error(None, -32600, "Invalid Request ID")
    method, params = request["method"], request.get("params", {})
    if method == "memory.permanent_forget":
        method = "memory.forget"
    rotation = method in {"memory.flush_window", "memory.distill_tasks_status", "session.rollover_owner_refs"}
    handlers = {
        "memory.flush_window": self.flush_window,
        "memory.distill_tasks_status": self.distill_tasks_status,
        "session.rollover_owner_refs": self.rollover_owner_refs,
        "effective_config": self.effective_config,
        "runtime.status": lambda p: self.runtime_status(),
        "privacy.sync": lambda p: self.queue.sync_privacy(self._conn, p),
        "privacy.status": lambda p: self.queue.privacy_status(self._conn, p),
        "health.status": self.handle_health_status,
        "recall.query": self.handle_recall_query,
        "recall.prewarm": self.handle_recall_prewarm,
        "recall.confirm": self.confirm_recall,
        "memory.search": self.handle_memory_search,
        "memory.edit_or_create": self.handle_memory_edit_or_create,
        "memory.forget": self.handle_memory_forget,
        "memory.retire_preview": self.handle_retire_preview,
        "memory.retire": self.handle_memory_retire,
        "memory.unretire": self.handle_memory_unretire,
        "graph.preview": self.handle_graph_preview,
        "hot.propose": self.handle_hot_propose,
        "hot.list_proposals": self.handle_hot_list_proposals,
        "hot.apply": self.handle_hot_apply,
        "hot.reject": self.handle_hot_reject,
        "oplog.list": self.handle_oplog_list,
        "oplog.rollback": self.handle_oplog_rollback,
        "memory.reactivate_cold": self.memory_reactivate_cold,
        "memory.contested_list": self.contested_list,
        "memory.contested_resolve": self.contested_resolve,
        "continuity.pre_compact_flush": self.pre_compact_flush,
        "continuity.fetch_enrichment": self.fetch_enrichment,
        "continuity.sync_snapshot": self.sync_snapshot,
        "memory.turn": self.memory_turn,
        "memory.window_distill": self.window_distill,
        "llm.queue_drain": self.queue_drain,
        "llm.queue_status": self.queue_status,
        "memory.reinforce": self.memory_reinforce,
        "session.close": self.session_close,
        "prospective.list_due": self.prospective_list_due,
        "prospective.consume": self.prospective_consume,
        "prospective.upsert": self.prospective_upsert,
    }
    guarded = {
        "memory.forget",
        "memory.edit_or_create",
        "memory.retire",
        "memory.unretire",
        "hot.propose",
        "hot.apply",
        "hot.reject",
        "oplog.rollback",
    }
    read_only = {
        "memory.distill_tasks_status",
        "effective_config",
        "runtime.status",
        "privacy.status",
        "health.status",
        "recall.query",
        "recall.prewarm",
        "memory.contested_list",
        "continuity.fetch_enrichment",
        "llm.queue_status",
        "hot.list_proposals",
        "oplog.list",
        "memory.retire_preview",
        "graph.preview",
    }
    no_trace_writes = {
        "memory.reactivate_cold",
        "prospective.upsert",
        "prospective.consume",
        "memory.turn",
        "continuity.pre_compact_flush",
        "continuity.sync_snapshot",
        "memory.window_distill",
        "memory.reinforce",
        "recall.confirm",
    }
    try:
        if type(params) is not dict:
            raise JsonRpcError(-32602, "Named parameters are required")
        if method == "recall.clear_prewarm":
            retrieval.clear_prewarm_cache()
            return {"jsonrpc": "2.0", "id": rid, "result": {"ok": True}} if "id" in request else None
        if method in {"privacy.sync", "memory.forget", "memory.retire", "session.rollover_owner_refs"}:
            retrieval.clear_prewarm_cache()
        if method == "runtime.configure":
            result = self.configure_runtime(params)
            return {"jsonrpc": "2.0", "id": rid, "result": result} if "id" in request else None
        if method not in handlers:
            raise JsonRpcError(-32601, "Method not found")
        if not self.queue.cloud_llm_enabled and method in {"memory.window_distill", "llm.queue_drain"}:
            return {"jsonrpc": "2.0", "id": rid, "result": cloud_disabled()} if "id" in request else None
        if (not rotation and method not in {"effective_config", "runtime.status", "recall.prewarm"}
                and not method.startswith("privacy.") and params.get("session_id")
                and not params.get("shadow") and not params.get("autonomous")):
            self.queue.observe_permissions(params, self._private(params) or self._shielded(params))
        if method in {"hot.list_proposals", "oplog.list"} and (
            self._private(params) or self._shielded(params) or self._no_trace(params)
        ):
            key = "proposals" if method == "hot.list_proposals" else "entries"
            result = {key: [], "redacted": True, "index_generation": self._generation}
            return {"jsonrpc": "2.0", "id": rid, "result": result} if "id" in request else None
        path = self.db_path
        is_read_only = method in read_only or (method == "memory.search" and params.get("reactivate_archive_id") is None)
        if not rotation and (
            (not is_read_only and method not in {"privacy.sync", "session.close", "prospective.list_due"})
            or method == "graph.preview"
        ) and self._private(params):
            raise PermissionError("private_mode")
        if (method in no_trace_writes and self._no_trace(params)
                or method in {"memory.turn", "memory.window_distill", "prospective.upsert"} and self._shielded(params)):
            result = {"ok": False, "skipped": "no_trace_mode" if self._no_trace(params) else "protected_view"}
            result["index_generation"] = self._generation
            return {"jsonrpc": "2.0", "id": rid, "result": result} if "id" in request else None
        timeout = 0.10 if method == "continuity.fetch_enrichment" else _w2.DATABASE_TIMEOUT
        if detached_read or method in {"effective_config", "runtime.status", "health.status", "llm.queue_status"}:
            with closing(connect(path, read_only=True, timeout=timeout)) as conn:
                conn.execute("BEGIN")
                generation = core_db.index_generation(conn)
                if not generation:
                    raise JsonRpcError(-32003, "Database has no index generation")
                self._conn = conn
                self._request_state.generation = generation
                try:
                    result = handlers[method](params)
                finally:
                    self._conn = None
                    del self._request_state.generation
        else:
            with (self._mirror_lock if method == "memory.forget" else nullcontext()), self._dispatch_lock:
                lock = (
                    core_db.database_guard(database_path(path), deadline=time.monotonic() + _w2.DATABASE_TIMEOUT)
                    if method in guarded
                    else nullcontext()
                )
                with lock, closing(connect(path, read_only=is_read_only or self.read_only, timeout=timeout)) as conn:
                    self._request_state.serialized = True
                    try:
                        result = self._run_handler(conn, method, handlers[method], guarded, params)
                    finally:
                        self._request_state.serialized = False
                    if not is_read_only and self._backfill_due.is_set():
                        self._wake.set()
                    generation = self._generation
            if method in {"hot.apply", "oplog.rollback"}:
                self._flush_mirrors_detached()
        response = {"jsonrpc": "2.0", "id": rid, "result": {**result, "index_generation": generation}}
    except JsonRpcError as exc:
        response = self._rpc_error(rid, exc.code, exc.message, exc.data)
    except PermissionError as exc:
        response = self._rpc_error(rid, -32002, str(exc))
    except (TaskRejected, LookupError) as exc:
        response = self._rpc_error(rid, -32001, str(exc))
    except (ValueError, TypeError) as exc:
        response = self._rpc_error(rid, -32602, str(exc))
    except (TimeoutError, sqlite3.OperationalError):
        if rotation:
            response = {"jsonrpc": "2.0", "id": rid, "result": {"ok": False, "status": "busy", "skipped": "busy"}}
        elif method == "continuity.pre_compact_flush":
            response = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"flushed": False, "degraded": "deadline_or_busy", "fail_open": True},
            }
        else:
            response = self._rpc_error(rid, -32005, "sandbox database busy or unavailable")
    except Exception as exc:
        _w2.LOG.warning("sandbox %s failed (%s)", method, type(exc).__name__)
        response = self._rpc_error(rid, -32603, "Internal error")
    return response if "id" in request else None


def refresh_generation(self, conn):
    retrieval.clear_prewarm_cache()
    generation = core_db.index_generation(conn)
    if generation != self._generation:
        if not generation:
            raise JsonRpcError(-32003, "Database has no index generation")
        self._generation = generation
        self._recent_recall.clear()
        self._pending_recalls.clear()
        self._confirmed_turns.clear()
        self._bump_epoch()


def _run_handler(self, conn, method, handler, guarded, params):
    self._conn = conn
    try:
        if method != "recall.prewarm" and core_db.index_generation(conn) != self._generation:
            refresh_generation(self, conn)
        if method in guarded:
            for name in ("retire_ledger.jsonl", "hot_proposals.json", "manual_memories.jsonl"):
                allowed_path(core_io.companion_path(self.db_path, name))
            hot.recover(conn, self.hot_dir)
        if method in {"memory.forget", "memory.retire", "memory.unretire", "hot.apply", "hot.reject", "oplog.rollback"}:
            self._require_generation(params)
        writes_ledger = method in {"memory.retire", "memory.unretire", "oplog.rollback"}
        ledger = allowed_path(self.db_path.parent / "retire_ledger.jsonl") if writes_ledger else None
        result = handler(params)
        if ledger:
            core_gov.flush_retire_ledger(conn, path=ledger)
        return result
    finally:
        self._conn = None
