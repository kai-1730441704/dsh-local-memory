from .. import privacy_guard as privacy
from ..core import security
from ..core.worker_base import JsonRpcError
from ..policy import turn_context


def _session(self, params, *, optional=False):
    value = params.get("session_id")
    if value is None and optional:
        return ""
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 160 or security.contains_credential(value):
        raise JsonRpcError(-32602, "invalid session_id")
    return value.strip()


def _private(self, params):
    return privacy.permission_flags(params).get("private", False)


def _shielded(self, params):
    return privacy._shielded(params)


def _no_trace(self, params):
    return privacy._no_trace(params)


def _context(self, params, query, session):
    zone, explicit = turn_context(self._text(params, "current_user_text", ""))
    if params.get("turn_zone") == "work" and (not explicit or params.get("purpose") == "active"):
        zone = "work"
    return {"zone": zone, "explicit": explicit, "mode": "active"}
