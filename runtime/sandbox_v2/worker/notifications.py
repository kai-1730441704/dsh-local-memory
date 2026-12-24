import time


def _notify_memory_updated(self):
    if not self._serving or self._stop.is_set() or self._closing:
        return
    try:
        self.write_response({
            "jsonrpc": "2.0",
            "method": "memory.updated",
            "params": {"updated_at": time.time()},
        })
    except (OSError, ValueError):
        pass
