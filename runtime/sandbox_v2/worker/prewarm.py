"""All local startup and recovery share the supervisor's capability gates."""
import threading
import time
from .gpu_policy import gpu_allowed


def ensure(self, name):
    if not self.supervisor or not gpu_allowed(self) or self._closing or self._stop.is_set():
        return
    if name == "rerank" and (not self._reranker or self.supervisor.pressure.shed):
        return
    key = "reranker" if name == "rerank" else name
    with self._local_models_lock:
        self._local_models[key].update(status="warming", error=None)
    try:
        endpoint = self.supervisor.ensure(name)
        if endpoint and name == "embed":
            self._backfill_due.set()
            self._wake.set()
        status, error = ("ready" if endpoint else "idle"), None
    except (RuntimeError, ValueError, OSError) as exc:
        status, error = "error", type(exc).__name__
    with self._local_models_lock:
        self._local_models[key].update(status=status, error=error)


def _start_prewarm(_w2, self):
    if not self._prewarm_started and self._warmup_enabled:
        schedule(self)


def schedule(self):
    if not self.supervisor or not gpu_allowed(self) or self._stop.is_set():
        return
    with self._rerank_lock:
        if self._warmup_thread and self._warmup_thread.is_alive():
            return
        self._prewarm_started = True
        self._next_embed_recovery = time.monotonic()+15

        def warm():
            workers = []
            for name in ("embed", "rerank"):
                if not self.supervisor.ready(name):
                    worker = threading.Thread(
                        target=ensure,
                        args=(self, name),
                        name=f"local-prewarm-{name}",
                        daemon=True,
                    )
                    worker.start()
                    workers.append(worker)
            for worker in workers:
                worker.join()

        self._warmup_thread = threading.Thread(target=warm, name="local-prewarm", daemon=True)
        self._warmup_thread.start()


def _warm_embedder(_w2, self, **kwargs):
    return ensure(self, "embed")


def _start_embed_refresh(self, **kwargs):
    return schedule(self)


def _start_reranker_health_refresh(self):
    return schedule(self)


def _refresh_reranker_health(_w2, self):
    return ensure(self, "rerank")
