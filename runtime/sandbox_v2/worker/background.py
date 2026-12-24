import queue as thread_queue
import sqlite3
import time
from contextlib import closing

import numpy as np

from .gpu_policy import gpu_allowed
from .. import dynamics_engine as dynamics
from ..core import db as core_db, security, text as core_text
from ..policy_tuning import MEMORY_POLICY, TIME_POLICY
from ..sandbox_guard import connect
from ..schema import read_mirror_payloads, transaction, write_mirror_payloads


def _task_completed(self, result):
    if result.get("status") == "done":
        res_obj = result.get("result")
        if isinstance(res_obj, dict) and res_obj.get("prospective_ids"):
            self._notify_memory_updated()
        self._dirty.set()
        self._backfill_due.set()
        self._wake.set()


def drain_once(_w2, self):
    with closing(connect(self.db_path, timeout=_w2.DATABASE_TIMEOUT)) as conn:
        result = self.queue.drain_one(
            conn, _w2.windows.prepare_task, _w2.windows.apply_task, db_lock=self._dispatch_lock
        )
        _task_completed(self, result)
        self._flush_mirrors_detached()
        return result


def _flush_mirrors_detached(_w2, self):
    if not self._dirty.is_set():
        return
    with self._mirror_lock:
        try:
            with self._dispatch_lock, closing(
                connect(self.db_path, read_only=True, timeout=_w2.DATABASE_TIMEOUT)
            ) as conn:
                if not self._dirty.is_set():
                    return
                self._dirty.clear()
                payloads = read_mirror_payloads(conn)
            write_mirror_payloads(payloads)
        except BaseException:
            self._dirty.set()
            raise


def drain_deliveries(self, conn, limit=MEMORY_POLICY["delivery_batch"]):
    if self._passive.empty():
        return
    with transaction(conn):
        while limit is None or limit > 0:
            try:
                mid, session, stamp, engaged = self._passive.get_nowait()
            except thread_queue.Empty:
                break
            dynamics.record_delivery(conn, mid, session, stamp, engaged=engaged)
            if limit is not None:
                limit -= 1
    self._dirty.set()


def refresh_timed_snapshots(_w2, self, conn, now):
    """Publish time-only changes even when there have been no new RPCs or writes."""
    if now < self._next_snapshot_check:
        return
    state = (tuple(row["id"] for row in _w2.prospective.due_prospective_loops(conn, now)),)
    if self._timed_snapshot is not None and self._timed_snapshot != state:
        self._notify_memory_updated()
    self._timed_snapshot = state
    self._next_snapshot_check = now + TIME_POLICY["snapshot_check_seconds"]


def _background(_w2, self):
    while not self._stop.is_set():
        try:
            now = time.time()
            with self._dispatch_lock, closing(connect(self.db_path, timeout=_w2.DATABASE_TIMEOUT)) as conn:
                drain_deliveries(self, conn)
                if self.queue.cloud_llm_enabled and conn.execute(
                    "SELECT 1 FROM memory_windows WHERE updated_at<=? LIMIT 1",
                    (now - _w2.windows.SILENCE_S,),
                ).fetchone():
                    if _w2.windows.flush_idle_windows(conn, self.queue, now):
                        self._dirty.set()
                        self._model_wake.set()
                if conn.execute("SELECT 1 FROM cold_reactivation_queue LIMIT 1").fetchone():
                    if dynamics.drain_reactivations(conn, now=now):
                        self._dirty.set()
                        self._backfill_due.set()
                if conn.execute(
                    "SELECT 1 FROM memory_dynamics WHERE quarantine_state='contested' AND quarantine_at<=? LIMIT 1",
                    (now - dynamics.DAY,),
                ).fetchone():
                    if dynamics.sweep_contested(conn, now=now):
                        self._dirty.set()
                refresh_timed_snapshots(_w2, self, conn, now)
                if now - self._last_sweep >= TIME_POLICY["sweep_seconds"]:
                    before = conn.total_changes
                    dynamics.cold_sweep(conn, now=now)
                    if conn.total_changes > before:
                        self._dirty.set()
                    self._last_sweep = now
            self._flush_mirrors_detached()
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            _w2.LOG.warning("sandbox background operation failed (%s)", type(exc).__name__)
        run_local_tick(_w2, self)
        self._wake.wait(1.0)
        self._wake.clear()


def run_local_tick(_w2, self):
    if not gpu_allowed(self) or self._stop.is_set():
        return
    for operation in (self._backfill_local, self._recover_local_models):
        try:
            operation()
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            _w2.LOG.warning("local memory operation failed (%s)", type(exc).__name__)


def _background_model(_w2, self):
    while not self._stop.is_set():
        try:
            if not self.queue.cloud_llm_enabled:
                self._model_wake.wait(1.0)
                self._model_wake.clear()
                continue
            with closing(connect(self.db_path, timeout=_w2.DATABASE_TIMEOUT)) as conn:
                result = self.queue.drain_one(
                    conn, _w2.windows.prepare_task, _w2.windows.apply_task, db_lock=self._dispatch_lock
                )
            _task_completed(self, result)
        except Exception as exc:
            _w2.LOG.warning("sandbox model operation failed (%s)", type(exc).__name__)
        self._model_wake.wait(1.0)
        self._model_wake.clear()


def _backfill_local(_w2, self):
    if self._inference_busy.is_set() or not gpu_allowed(self):
        return
    embedder = self._embedder
    now = time.monotonic()
    expedited = self._backfill_due.is_set()
    if not callable(getattr(embedder, "embed", None)) or (now < self._next_backfill and not expedited):
        return
    backend = getattr(embedder, "name", "local-0.6b")
    if self.supervisor and not self.supervisor.ready("embed"):
        return
    from ..retrieval_index import CTX, RAW, sync_vectors_incremental
    if backend in (CTX, RAW):
        self._backfill_due.clear()
        self._last_backfill = now
        self._next_backfill = now + 1
        try:
            with closing(connect(self.db_path, timeout=_w2.DATABASE_TIMEOUT)) as conn:
                changes = sync_vectors_incremental(
                    conn,
                    embedder,
                    limit=16,
                    lock=self._dispatch_lock,
                    allowed=lambda: gpu_allowed(self) and not self._stop.is_set() and not self._inference_busy.is_set(),
                )
                with self._dispatch_lock:
                    for _, route, mid in changes:
                        if route == RAW and mid and _w2.windows.merge_long_neighbors(conn, mid, backend=RAW):
                            self._dirty.set()
                    if conn.execute("SELECT 1 FROM vector_dirty LIMIT 1").fetchone():
                        self._backfill_due.set()
                        self._wake.set()
        except (TimeoutError, core_text.BackendUnavailable, TypeError, ValueError):
            return
        return
    before = None if expedited else getattr(self, "_backfill_before", None)
    self._backfill_due.clear()
    self._last_backfill = now
    self._next_backfill = now + 2
    try:
        with closing(connect(self.db_path, timeout=_w2.DATABASE_TIMEOUT)) as conn:
            with self._dispatch_lock:
                batch = conn.execute(
                    "SELECT c.id,c.text,c.content_hash,c.mem_id,c.retention_tier FROM chunks c LEFT JOIN memories m ON m.id=c.mem_id "
                    "LEFT JOIN memory_dynamics d ON d.mem_id=m.id WHERE c.status='live' AND c.source NOT LIKE 'skills/%' "
                    "AND NOT EXISTS (SELECT 1 FROM vector_exclusions e WHERE e.chunk_id=c.id) "
                    "AND (c.mem_id IS NULL OR m.status='live') "
                    "AND COALESCE(d.quarantine_state,'none')='none' AND NOT EXISTS "
                    "(SELECT 1 FROM vectors v WHERE v.chunk_id=c.id AND v.backend=?) "
                    "AND (? IS NULL OR c.id<?) ORDER BY c.id DESC LIMIT 8",
                    (backend, before, before),
                ).fetchall()
            self._backfill_before = batch[-1]["id"] if len(batch) == 8 else None
            rows = [row for row in batch if not security.contains_credential(row["text"])]
            if not rows or self._inference_busy.is_set() or not gpu_allowed(self):
                return
            vectors = embedder.embed([row["text"] for row in rows], deadline=time.monotonic() + 5, timeout=5)
            if not isinstance(vectors, (list, tuple, np.ndarray)) or len(vectors) != len(rows):
                return
            with self._dispatch_lock, transaction(conn):
                for row, vector in zip(rows, vectors):
                    live = conn.execute(
                        "SELECT 1 FROM chunks c LEFT JOIN memories m ON m.id=c.mem_id "
                        "LEFT JOIN memory_dynamics d ON d.mem_id=m.id "
                        "WHERE c.id=? AND c.content_hash=? AND c.status='live' "
                        "AND (c.mem_id IS NULL OR m.status='live') "
                        "AND COALESCE(d.quarantine_state,'none')='none'",
                        (row["id"], row["content_hash"]),
                    ).fetchone()
                    if live and np.ndim(vector) == 1 and np.isfinite(vector).all() and np.linalg.norm(vector) > 0:
                        _w2.retrieval.clear_prewarm_cache()
                        core_db.put_vector(conn, row["id"], backend, vector)
                        if row["mem_id"] and row["retention_tier"] == "L_long":
                            if _w2.windows.merge_long_neighbors(conn, row["mem_id"], backend=backend):
                                self._dirty.set()
            self._next_backfill = now + 2
    except (TimeoutError, core_text.BackendUnavailable, TypeError, ValueError):
        return
