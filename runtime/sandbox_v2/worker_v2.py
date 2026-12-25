"""Standalone DSH Local Memory v2 NDJSON JSON-RPC worker."""

import argparse
import json
import logging
import math
import os
import queue as thread_queue
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "sandbox_v2"

from . import continuity, dynamics_engine as dynamics, hot, prospective, retrieval, sandbox_guard, windows
from .core import db as core_db, governance as core_gov
from .core.worker_base import HOT_DIVIDER, HOT_SEPARATOR, JsonRpcError, WorkerCore, _LOCAL_RERANK
from .llm_queue import LLMQueue, TaskRejected
from .model_supervisor import HotPath, ModelSupervisor, inspect_model_assets
from .policy import HISTORY, SERIOUS, clean_turn, excluded, fiction_or_meta, names_subject, private_text, proactive_source, serious_denial, turn_context
from .retrieval_index import (
    BACKENDS as SHADOW_BACKENDS,
    expected_embed_model_sig,
    inspect_index_health,
    read_embed_model_sig,
    record_embed_model_sig,
)
from .sandbox_guard import ROOT, allowed_path, cache_dir, connect, database_path
from .schema import KINDS, PROTECTED, RETENTION, encode, ensure_memory_schema, ensure_queue_schema, ensure_search_indexes, read_mirror_payloads, transaction, write_mirror_payloads
from .worker import (
    background as _background,
    context as _context,
    continuity as _continuity,
    dispatch as _dispatch,
    governance as _governance,
    memory as _memory,
    notifications as _notifications,
    prewarm as _prewarm,
    prospective as _prospective,
    recall as _recall,
    recovery as _recovery,
    search as _search,
    transport as _transport,
)
from .worker.gpu_policy import gpu_allowed as policy_allows
from .worker.host_rpc import HostRpcBridge

HostRpcBridge.__module__ = __name__
_facade = sys.modules[__name__]

LOG = logging.getLogger(__name__)
HERE = ROOT.parent
DEFAULT_EMBEDDER = object()
DATABASE_TIMEOUT = 0.65
EMBED_KEEP_ALIVE_REFRESH_S = 1200.0
EMBED_WARM_TIMEOUT_S = 35.0
RERANKER_HEALTH_TIMEOUT_S = 45.0
LOCAL_MODEL_RECOVERY_COOLDOWN_S = 15.0


def __getattr__(name):
    if name == "DEFAULT_DB":
        return sandbox_guard.DEFAULT_DB
    raise AttributeError(name)


def resolve_prewarm(prewarm_flag=None, *, env=None):
    """Resolve CLI prewarm flag. Defaults to True unless explicitly disabled."""
    if prewarm_flag is True:
        return True
    if prewarm_flag is False:
        return False
    source = os.environ if env is None else env
    disabled = (source.get("DSH_MEM_NO_PREWARM") or "").strip().lower()
    if disabled in ("1", "true", "yes"):
        return False
    return True


class WorkerV2(WorkerCore):
    """Sandbox JSON-RPC endpoint and lifecycle."""

    def __init__(self, db_path=None, *, hot_dir=None, queue=None, background=True,
                 embedder=DEFAULT_EMBEDDER, reranker=_LOCAL_RERANK, prewarm=False,
                 rerank_managed=None, rerank_url=None, read_only=False, gpu_allowed=True, l3_lockout=False,
                 supervisor=None, mode="auto", model_asset_root=None, retrieval_profile=None,
                 cloud_llm_enabled=None, route_status=None):
        self.mode = mode
        self.model_asset_root = getattr(supervisor, "model_asset_root", model_asset_root)
        self.retrieval_profile = (
            os.getenv("DSH_MEM_RETRIEVAL_PROFILE", "c1_live")
            if retrieval_profile is None
            else retrieval_profile
        )
        if self.retrieval_profile not in retrieval.c1.PROFILES:
            raise ValueError("invalid retrieval_profile")
        if cloud_llm_enabled is None:
            cloud_llm_enabled = os.getenv("DSH_MEM_CLOUD_ENABLED", "1") == "1"
        if route_status is None:
            route_status = os.getenv("DSH_MEM_CLOUD_ROUTE_STATUS", "route_unconfigured")
        self.gpu_allowed = gpu_allowed
        self.l3_lockout = l3_lockout
        default_db = _facade.DEFAULT_DB
        self.db_path = database_path(default_db if db_path is None else db_path)
        self.read_only = bool(read_only) or (self.db_path.resolve() == default_db.resolve())
        self.hot_dir = allowed_path(hot_dir if hot_dir is not None else self.db_path.parent / "runtime")
        cache_dir(self.db_path)
        self._state_lock = threading.Lock()
        self._stdout_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._health_lock = threading.Lock()
        self._verified_fts = set()
        self._mirror_lock = threading.Lock()
        self._local_models_lock = threading.Lock()
        self._rerank_lock = threading.Lock()
        self._warmup_enabled = bool(prewarm)
        self._warmup_error = self._backfill_error = None
        self._warmup_thread = None
        self._prewarm_started = False
        self._next_embed_recovery = 0.0
        self._closing = False
        self._serving = False
        self._backfill_due = threading.Event()
        self._index_epoch = 0
        self._state = "READY"
        self._request_state = threading.local()
        self.supervisor = supervisor
        if supervisor is None and (prewarm or rerank_managed) and embedder is DEFAULT_EMBEDDER:
            self.supervisor = ModelSupervisor(
                model_asset_root=model_asset_root,
                allowed=lambda: policy_allows(self) and not self._closing,
                load_allowed=lambda: not self._inference_busy.is_set(),
            )
        self._inflight_reads = 0
        self._inference_busy = threading.Event()
        self.hot_path = self.supervisor.hot if self.supervisor else HotPath()
        if embedder is DEFAULT_EMBEDDER:
            embedder = (
                retrieval.LlamaServerEmbeddings(self.supervisor)
                if self.supervisor
                else retrieval.LoopbackEmbeddings()
            )
        self._embedder = embedder
        if reranker is _LOCAL_RERANK:
            reranker = retrieval.SupervisedReranker(self.supervisor) if self.supervisor else None
        self._reranker = reranker
        self._host_bridge = HostRpcBridge(self)
        self.queue = queue if queue is not None else LLMQueue(
            cloud_bridge=self._host_bridge,
            lock_dir=self.db_path.parent,
            cloud_llm_enabled=cloud_llm_enabled,
            route_status=route_status,
        )
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._model_wake = threading.Event()
        self._dirty = threading.Event()
        self._passive = thread_queue.Queue(maxsize=256)
        self._pending_recalls = {}
        self._confirmed_turns = {}
        self._next_snapshot_check = 0.0
        self._timed_snapshot = None
        self._last_sweep = 0.0
        self._next_backfill = 0.0
        self._last_backfill = float("-inf")
        self._embed_sig_checked = False
        self._recent_recall = {}
        self._last_retrieval = None
        self._local_models = {
            k: dict(model=model, status="idle" if self.supervisor else "disabled", managed_pid=None, error=None)
            for k, model in (("embed", getattr(self._embedder, "model", None)), ("reranker", "0.6b"))
        }
        conn = connect(self.db_path, create=not self.read_only, read_only=self.read_only, timeout=DATABASE_TIMEOUT)
        try:
            version = conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
            if not version or version[0] != "5":
                raise ValueError("database schema_version must be 5")
            self._generation = core_db.index_generation(conn)
            if not self._generation:
                raise ValueError("database has no index generation")
            if not self.read_only:
                from .forgetting import resume_cleanup
                if conn.execute("SELECT 1 FROM meta WHERE k LIKE 'forget_cleanup:%'").fetchone():
                    with core_db.database_guard(self.db_path):
                        resume_cleanup(conn)
                if conn.execute("SELECT 1 FROM hot_write_intents WHERE state='pending' LIMIT 1").fetchone():
                    with core_db.database_guard(self.db_path):
                        hot.recover(conn, self.hot_dir)
                    self._backfill_due.set()
                    self._dirty.set()
            self._table_cache = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        except BaseException:
            conn.close()
            raise
        self._anchor = conn
        self._thread = None
        self._model_thread = None
        if background and not self.read_only:
            self._dirty.set()
            self._thread = threading.Thread(target=self._background, name="sandbox-memory-v2", daemon=True)
            self._thread.start()
            self._model_thread = threading.Thread(target=self._background_model, name="sandbox-memory-model", daemon=True)
            self._model_thread.start()
        if self._warmup_enabled:
            self._start_prewarm()

    def _notify_memory_updated(self):
        return _notifications._notify_memory_updated(self)

    @property
    def _conn(self):
        return getattr(self._request_state, "connection", None)

    @_conn.setter
    def _conn(self, conn):
        self._request_state.connection = conn

    @property
    def _generation(self):
        return getattr(self._request_state, "generation", self._index_generation)

    @_generation.setter
    def _generation(self, generation):
        self._index_generation = generation

    def serve_forever(self):
        self._panel_slots = threading.BoundedSemaphore(32)
        self._health_queue_lock = threading.Lock()
        self._health_waiters = []
        self._host_bridge.reset_open()
        self._serving = True
        try:
            self._inference_slots = threading.BoundedSemaphore(8)
            self._serial_slots = threading.BoundedSemaphore(64)
            self._privacy_slots = threading.BoundedSemaphore(32)
            self._privacy_barrier = None
            with (
                ThreadPoolExecutor(max_workers=2, thread_name_prefix="sandbox-panel") as self._panel_reads,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="sandbox-health") as self._health_reads,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="sandbox-privacy") as self._privacy_reads,
                ThreadPoolExecutor(max_workers=2, thread_name_prefix="sandbox-recall") as self._inferences,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="sandbox-serial") as self._serial,
            ):
                super().serve_forever()
        finally:
            self._serving = False
            self._host_bridge.abort_all()

    def write_response(self, response):
        try:
            super().write_response(response)
        except (ValueError, TypeError, RecursionError, OverflowError):
            def internal_error(item):
                rid = item.get("id") if isinstance(item, dict) else None
                if isinstance(rid, float) and not math.isfinite(rid):
                    rid = None
                return self._rpc_error(rid, -32603, "Internal error")

            if isinstance(response, list):
                safe = []
                for item in response:
                    try:
                        json.dumps(item, allow_nan=False)
                        safe.append(item)
                    except (ValueError, TypeError, RecursionError, OverflowError):
                        safe.append(internal_error(item))
                super().write_response(safe)
            else:
                super().write_response(internal_error(response))

    def _dispatch_served(self, line):
        return _transport._dispatch_served(self, line)

    def _submit_request(self, request):
        return _transport._submit_request(self, request)

    def _complete_panel_read(self, request):
        return _transport._complete_panel_read(self, request)

    def _warm_reranker_connection(self, rerank_model):
        return self._ensure_reranker()

    def _start_prewarm(self):
        return _prewarm._start_prewarm(_facade, self)

    def _warm_embedder(self, *, warm_vectors=False):
        return _prewarm._warm_embedder(_facade, self, warm_vectors=warm_vectors)

    def _start_embed_refresh(self, *, warm_vectors=False):
        return _prewarm._start_embed_refresh(self, warm_vectors=warm_vectors)

    def _start_reranker_health_refresh(self):
        return _prewarm._start_reranker_health_refresh(self)

    def _refresh_reranker_health(self):
        return _prewarm._refresh_reranker_health(_facade, self)

    def _recover_local_models(self):
        return _recovery._recover_local_models(_facade, self)

    def _ensure_reranker(self):
        return _recovery._ensure_reranker(self)

    def _start_reranker(self):
        return _recovery._start_reranker(_facade, self)

    def _local_models_snapshot(self):
        return _recovery._local_models_snapshot(self)

    def configure_runtime(self, params):
        profile = params.get("retrieval_profile", self.retrieval_profile)
        if profile not in retrieval.c1.PROFILES:
            raise ValueError("invalid retrieval_profile")
        enabled = params.get("cloud_llm_enabled", self.queue.cloud_llm_enabled)
        status = params.get("route_status", self.queue.route_status)
        with self._dispatch_lock:
            self.queue.configure_cloud(enabled, status)
            self.retrieval_profile = profile
        self._model_wake.set()
        return self.runtime_status()

    def runtime_status(self):
        return {
            "retrievalProfile": self.retrieval_profile,
            "cloudEnabled": self.queue.cloud_llm_enabled,
            "routeStatus": self.queue.route_status,
        }

    def _expected_model_sig(self):
        root = self.model_asset_root or getattr(self.supervisor, "model_asset_root", None)
        if root is not None:
            return expected_embed_model_sig(root)
        if self.supervisor is not None:
            env_root = (os.getenv("DSH_MEM_MODEL_ROOT") or "").strip() or None
            return expected_embed_model_sig(env_root, allow_default=True)
        return None

    def effective_config(self, params):
        assets = inspect_model_assets(self.model_asset_root)
        return {
            **self.runtime_status(),
            "modelAssets": assets,
            "vectorIndexes": inspect_index_health(self._conn, expected_model_sig=self._expected_model_sig()),
        }

    def handle_health_status(self, params):
        with self._health_lock:
            result = super().handle_health_status(params, verified_fts=self._verified_fts)
        result["local_models"] = self._local_models_snapshot()
        index_health = None
        if self._conn is not None:
            try:
                index_health = inspect_index_health(self._conn, expected_model_sig=self._expected_model_sig())
            except sqlite3.Error:
                index_health = None
        result["retrieval_health"] = self._retrieval_health(result["local_models"], index_health=index_health)
        return result

    def _retrieval_health(self, local_models, index_health=None):
        embed, reranker = local_models["embed"], local_models["reranker"]
        last = self._last_retrieval or {}
        last_fallback = last.get("embed_fallback") or last.get("rerank_fallback")
        configured = self.supervisor is not None
        idx = index_health if isinstance(index_health, dict) else {}
        dirty_fts = int(idx.get("dirtyFts", 0))
        eligible_chunks = int(idx.get("eligibleChunks", 0))
        clean_fts_ready = bool(idx.get("cleanFtsReady", False))
        vectors_ready = bool(idx.get("ready", False))
        missing_tables = list(idx.get("missingTables") or [])
        model_sig_mismatch = bool(idx.get("modelSigMismatch", False))
        expected_vectors = int(idx.get("expectedVectors", 0))
        level = "L3"
        if self.l3_lockout:
            degraded, reason = True, "l3_lockout"
        elif not self.gpu_allowed:
            degraded, reason = True, "gpu_disabled"
        elif not configured:
            degraded, reason = False, "models_unconfigured"
        else:
            level = self.hot_path.level(self.supervisor.ready("embed"), _recall._reranker_ready(self.supervisor))
            degraded = level != "L0" or bool(last_fallback)
            reason = None
            if degraded:
                reason = embed.get("error") or reranker.get("error") or last_fallback or f"hot_path_{level.lower()}"
        index_reason = None
        if missing_tables:
            index_reason = "index_missing_tables"
        elif model_sig_mismatch:
            index_reason = "model_sig_mismatch"
        elif dirty_fts > 0:
            index_reason = "dirty_fts"
        elif eligible_chunks > 0 and not clean_fts_ready:
            index_reason = "index_not_ready"
        elif configured and level != "L3" and expected_vectors > 0 and not vectors_ready:
            index_reason = "vectors_not_ready"
        if index_reason and (not degraded or index_reason in ("index_missing_tables", "model_sig_mismatch")):
            degraded, reason = True, index_reason
        return {
            "level": level,
            "degraded": degraded,
            "reason": reason,
            "index_reason": index_reason,
            "configured": configured,
            "embed_status": embed.get("status"),
            "reranker_status": reranker.get("status"),
            "last_level": last.get("level"),
            "last_fallback": last_fallback,
            "last_ts": last.get("ts"),
            "dirty_fts": dirty_fts,
            "vectors_ready": vectors_ready,
            "index_missing_tables": missing_tables,
            "model_sig_mismatch": model_sig_mismatch,
        }

    def close(self):
        self._closing = True
        retrieval.clear_prewarm_cache()
        self._stop.set()
        self._wake.set()
        self._model_wake.set()
        self._host_bridge.abort_all()
        self.queue.cancel()
        if self.supervisor:
            self.supervisor.close()
        if self._warmup_thread:
            self._warmup_thread.join()
        if self._model_thread:
            self._model_thread.join()
        if self._thread:
            self._thread.join()
        if self._anchor is not None:
            with self._dispatch_lock, closing(self._anchor) as conn:
                self._anchor = None
                if not self.read_only:
                    for attempt in range(3):
                        try:
                            _background.drain_deliveries(self, conn, limit=None)
                            break
                        except (OSError, sqlite3.Error, ValueError):
                            if attempt == 2:
                                LOG.warning("Pending deliveries could not be flushed")
                            else:
                                time.sleep(0.05)
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

    def drain_once(self):
        return _background.drain_once(_facade, self)

    def _flush_mirrors_detached(self):
        return _background._flush_mirrors_detached(_facade, self)

    def _background(self):
        return _background._background(_facade, self)

    def _background_model(self):
        return _background._background_model(_facade, self)

    def _backfill_local(self):
        result = _background._backfill_local(_facade, self)
        if (not self._embed_sig_checked
                and not self.read_only
                and not self._inference_busy.is_set()
                and self.supervisor is not None
                and self.supervisor.ready("embed")):
            sig = self._expected_model_sig()
            if not sig:
                self._embed_sig_checked = True
                return result
            try:
                with self._dispatch_lock, closing(connect(self.db_path, timeout=DATABASE_TIMEOUT)) as conn:
                    has_sig = bool(read_embed_model_sig(conn))
                    has_shadow = bool(conn.execute(
                        "SELECT 1 FROM vectors WHERE backend IN (?,?) LIMIT 1", SHADOW_BACKENDS
                    ).fetchone())
                    has_dirty = bool(conn.execute(
                        "SELECT 1 FROM vector_dirty WHERE backend IN (?,?) LIMIT 1", SHADOW_BACKENDS
                    ).fetchone())
                    if not has_sig and has_shadow and not has_dirty:
                        with transaction(conn):
                            record_embed_model_sig(conn, sig, overwrite=False)
                    if has_sig or not has_shadow or not has_dirty:
                        self._embed_sig_checked = True
            except sqlite3.Error:
                pass
        return result

    def _hot_file_path(self, filename):
        return allowed_path(super()._hot_file_path(filename))

    def _session(self, params, *, optional=False):
        return _context._session(self, params, optional=optional)

    def _private(self, params):
        return _context._private(self, params)

    def _shielded(self, params):
        return _context._shielded(self, params)

    def _no_trace(self, params):
        return _context._no_trace(self, params)

    def _context(self, params, query, session):
        return _context._context(self, params, query, session)

    def _dispatch_one(self, request, *, detached_read=False):
        return _dispatch._dispatch_one(_facade, self, request, detached_read=detached_read)

    def _run_handler(self, conn, method, handler, guarded, params):
        return _dispatch._run_handler(self, conn, method, handler, guarded, params)

    def confirm_recall(self, params):
        return _recall.confirm_recall(self, params)

    @staticmethod
    def _hot_sections(data):
        return _search.hot_sections(data, WorkerCore._hot_sections)

    def handle_hot_list_proposals(self, params):
        result = super().handle_hot_list_proposals(params)
        _governance.mark_protected_proposals(self, result["proposals"])
        return result

    def handle_recall_query(self, params, *, deadline=None):
        return _recall.handle_recall_query(self, params, deadline=deadline)

    def handle_recall_prewarm(self, params):
        return _recall.handle_recall_prewarm(self, params)

    def handle_memory_search(self, params):
        return _search.handle_memory_search(self, params)

    def _retired_search(self, like, terms, limit, allow_private):
        return _search._retired_search(self, like, terms, limit, allow_private)

    _GRAPH_LIVE = WorkerCore._GRAPH_LIVE + (
        " AND NOT EXISTS (SELECT 1 FROM memory_dynamics d "
        "WHERE d.mem_id=c.mem_id AND d.quarantine_state!='none')"
    )

    def handle_memory_edit_or_create(self, params):
        return _governance.handle_memory_edit_or_create(self, params)

    def handle_hot_propose(self, params):
        return _governance.handle_hot_propose(self, params)

    def handle_hot_apply(self, params):
        return _governance.handle_hot_apply(self, params)

    def _notify_forgotten(self, info):
        if self._serving and not self._closing:
            try:
                refs = {k: info[k] for k in ("forgetEpoch", "memoryIds", "loopKeys", "sessionIds") if k in info}
                self.write_response({"jsonrpc": "2.0", "method": "memory.forgotten", "params": refs})
            except (OSError, ValueError):
                pass

    def handle_memory_forget(self, params):
        from .forgetting import cascade_forget
        retrieval.clear_prewarm_cache()
        kind = self._text(params, "target_type", "memory")
        key = self._text(params, "target_key")
        if kind not in ("memory", "chunk", "doc") or not key:
            raise ValueError("missing permanent forget target")
        preview = core_gov.retire_preview(self._conn, target_type=kind, target_key=key)
        if self._text(params, "target_revision") != preview["target_revision"]:
            raise ValueError("forget_target_changed")
        if preview["requires_confirmation"] and not self._bool(params, "confirm_correction"):
            raise PermissionError("correction_requires_confirm")
        target = core_gov._target(self._conn, kind, key)
        mids, cids = core_gov._members(self._conn, target)
        if kind == "doc":
            refs = {"source": target["source_path"]}
        elif kind == "memory":
            refs = {"mem_id": int(key) if key.isdecimal() else next(iter(mids))}
        else:
            refs = {"chunk_id": int(key) if key.isdecimal() else next(iter(cids))}
        try:
            result = cascade_forget(self._conn, notify=self._notify_forgotten, **refs)
        finally:
            self._refresh_after_forget()
        return {**result, "epoch": self._bump_epoch()}

    def _refresh_after_forget(self):
        self._last_retrieval = None
        self._pending_recalls.clear()
        self._recent_recall.clear()
        self._confirmed_turns.clear()
        self._timed_snapshot = None
        self._dirty.set()
        self._notify_memory_updated()

    def handle_memory_retire(self, params):
        from .privacy_guard import cloud_dispatch_mutex, forget
        kind = self._text(params, "target_type", "memory")
        key = self._text(params, "target_key")
        revision = self._text(params, "target_revision")
        if kind not in {"doc", "memory", "chunk"} or not key or not revision:
            raise JsonRpcError(-32602, "Retirement requires a preview target and revision")
        with cloud_dispatch_mutex, transaction(self._conn):
            result, mids, refs = _governance.retire_members(
                self._conn,
                kind,
                key,
                revision,
                self._bool(params, "confirm_correction"),
                self._text(params, "reason", "Retired from dsh-memory-panel"),
            )
            epoch = forget(self._conn, **refs)
        res = {"ok": True, "result": result, "epoch": self._bump_epoch(), "forgetEpoch": epoch, "memoryIds": sorted(mids)}
        try:
            self._notify_forgotten(res)
            return res
        finally:
            self._refresh_after_forget()

    def handle_oplog_rollback(self, params):
        return _governance.handle_oplog_rollback(self, params)

    def handle_memory_unretire(self, params):
        return _governance.handle_memory_unretire(self, params)

    def memory_reactivate_cold(self, params):
        return _recall.memory_reactivate_cold(self, params)

    def contested_list(self, params):
        return _memory.contested_list(self, params)

    def contested_resolve(self, params):
        return _memory.contested_resolve(self, params)

    def window_distill(self, params):
        return _memory.window_distill(_facade, self, params)

    def flush_window(self, params):
        return _memory.flush_window(_facade, self, params)

    def distill_tasks_status(self, params):
        return windows.distill_tasks_status(self._conn, params)

    def rollover_owner_refs(self, params):
        from .privacy_guard import rollover_owner_refs
        return rollover_owner_refs(self._conn, params)

    def memory_turn(self, params):
        return _memory.memory_turn(_facade, self, params)

    def memory_reinforce(self, params):
        return _memory.memory_reinforce(self, params)

    def session_close(self, params):
        return _memory.session_close(_facade, self, params)

    def queue_drain(self, params):
        return _memory.queue_drain(self, params)

    def queue_status(self, params):
        return _memory.queue_status(self, params)

    def pre_compact_flush(self, params):
        return _continuity.pre_compact_flush(self, params)

    def fetch_enrichment(self, params):
        return _continuity.fetch_enrichment(self, params)

    def sync_snapshot(self, params):
        return _continuity.sync_snapshot(self, params)

    def prospective_list_due(self, params):
        return _prospective.prospective_list_due(self, params)

    def prospective_consume(self, params):
        return _prospective.prospective_consume(self, params)

    def prospective_upsert(self, params):
        return _prospective.prospective_upsert(self, params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=_facade.DEFAULT_DB)
    parser.add_argument("--hot-dir", type=Path)
    parser.add_argument("--mnemon-bin", help="Accepted for launcher compatibility")
    prewarm_group = parser.add_mutually_exclusive_group()
    prewarm_group.add_argument(
        "--prewarm",
        dest="prewarm",
        action="store_const",
        const=True,
        default=None,
        help="Force startup warmup for local embedding and reranker models",
    )
    prewarm_group.add_argument(
        "--no-prewarm",
        dest="prewarm",
        action="store_const",
        const=False,
        help="Disable startup warmup for local embedding and reranker models",
    )
    args = parser.parse_args()
    try:
        worker = WorkerV2(args.db, hot_dir=args.hot_dir, prewarm=resolve_prewarm(args.prewarm))
    except (PermissionError, ValueError) as exc:
        parser.error(str(exc))
    try:
        worker.serve_forever()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
