"""One deny-wins policy for the worker, environment and per-request restrictions."""
import os


def gpu_allowed(worker, params=None):
    params = params or {}
    return (worker.gpu_allowed is True and not worker.l3_lockout
            and getattr(worker, "mode", None) != "fts" and params.get("mode") != "fts"
            and os.getenv("DSH_MEM_GPU_ALLOWED", "1").lower() in ("1", "true", "yes")
            and os.getenv("DSH_MEM_L3_LOCKOUT", "0").lower() in ("0", "false", "no")
            and params.get("gpu_allowed", True) is True and not params.get("l3_lockout"))
