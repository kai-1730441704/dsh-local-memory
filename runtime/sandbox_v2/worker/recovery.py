import time
from .gpu_policy import gpu_allowed
from .prewarm import ensure, schedule
from .model_health import ready


def _recover_local_models(_w2, self):
    s = self.supervisor
    if not s or not gpu_allowed(self) or time.monotonic() < self._next_embed_recovery:
        return
    if not s.ready("embed") or (self._reranker and not s.pressure.shed and not s.ready("rerank")):
        schedule(self)


def _ensure_reranker(self):
    return schedule(self)


def _start_reranker(_w2, self):
    return ensure(self, "rerank")


def _local_models_snapshot(self):
    with self._local_models_lock:
        result = {k:dict(v) for k,v in self._local_models.items()}
    s = self.supervisor
    if s:
        for key, name in (("embed","embed"),("reranker","rerank")):
            child = s.children.get(name)
            if child and ready(self, name):
                result[key].update(managed_pid=child.pid, status="ready")
            elif name == "rerank" and s.pressure.shed:
                result[key].update(status="unloaded")
            elif result[key]["status"] == "ready":
                result[key].update(status="error")
    allowed = gpu_allowed(self)
    return dict(result, gpu_allowed=allowed, l3_lockout=self.l3_lockout,
                level=self.hot_path.level(allowed, s.ready("rerank") if s else bool(self._reranker)),
                ewma_ms=self.hot_path.ewma, prewarm_enabled=self._warmup_enabled)
