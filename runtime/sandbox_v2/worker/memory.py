from uuid import uuid4

from .. import dynamics_engine as dynamics
from ..llm_queue import TaskRejected
from ..policy import (
    FILLER,
    SERIOUS,
    clean_turn,
    fiction_or_meta,
    names_subject,
    proactive_source,
    serious_denial,
    turn_context,
)
from ..privacy_guard import forgotten_payload


def contested_list(self, params):
    if self._private(params):
        return {"items": []}
    allow_private = not self._shielded(params) and params.get("allow_private", params.get("allowPrivate", True)) is True
    return {
        "items": dynamics.contested_list(
            self._conn,
            allow_private=allow_private,
            limit=self._integer(params, "limit", 100, 1, 200),
        )
    }


def contested_resolve(self, params):
    if self._private(params):
        raise PermissionError("private_mode")
    mid = self._positive_id(params.get("memory_id", params.get("id")), "memory_id")
    action = self._text(params, "action")
    allow_private = not self._shielded(params) and params.get("allow_private", params.get("allowPrivate", True)) is True
    state = dynamics.resolve_contested(self._conn, mid, action, actor="user", allow_private=allow_private)
    self._dirty.set()
    self._wake.set()
    return {"memory_id": mid, "state": state}


def window_distill(_w2, self, params):
    if self._shielded(params):
        return {"ok": False, "skipped": "no_trace_mode"}
    if forgotten_payload(self._conn, params):
        raise TaskRejected("forgotten")
    result = _w2.windows.submit_window(
        self._conn,
        self.queue,
        self._session(params),
        params.get("turns", []),
        self._text(params, "window_id", uuid4().hex),
        private_mode=self._private(params),
        caller_provenance=params,
    )
    if result["task_id"] is not None:
        self._dirty.set()
        self._wake.set()
        self._model_wake.set()
    return result


def flush_window(_w2, self, params):
    result = _w2.windows.flush_window(self._conn, self.queue, self._session(params), params)
    if result.get("task_ids"):
        self._dirty.set()
        self._wake.set()
        self._model_wake.set()
    return result


def memory_turn(_w2, self, params):
    session = self._session(params)
    if self._private(params) or self._shielded(params):
        return {"mode": "off", "redacted": True}
    if forgotten_payload(self._conn, params):
        return {"accepted": False, "skipped": "forgotten"}
    text = self._text(params, "text")
    source = self._text(params, "source_kind", "user")
    if source not in ("user", "chat", "assistant") or proactive_source(params.get("source")):
        return {"accepted": False}
    if _w2.windows.contract.assistant_source(params):
        source = "assistant"
    if source == "assistant" and any(
        k in params for k in ("completed", "aborted", "tool_only", "auto_wake", "had_restricted_injection")
    ):
        if params.get("completed") is not True or any(
            params.get(k) is not False for k in ("aborted", "tool_only", "auto_wake", "had_restricted_injection")
        ):
            return {"accepted": False}
    if source == "assistant" or not clean_turn(text, source):
        previous = text if source == "assistant" else params.get("previous_assistant")
        if (source == "assistant" or FILLER.fullmatch(text.strip())) and _w2.windows.assistant_sentences(previous):
            queued = _w2.windows.accumulate(
                self._conn, self.queue, session, "", previous_assistant=previous, provenance=params
            )
            if queued:
                self._model_wake.set()
            self._notify_memory_updated()
        return {"accepted": source == "assistant" and bool(clean_turn(text, source))}
    original = text
    direct = text = "\n".join(_w2.windows.contract.split_direct_and_forwarded(text)[0])
    zone, explicit = turn_context(text)
    state = {"zone": zone, "explicit_private": explicit, "mode": "active"}
    text = clean_turn(text)
    contested = []
    private_ctx = explicit or params.get("turn_zone") == "private"
    if serious_denial(text, private_context=private_ctx):
        ids = params.get("memory_ids", [])
        if not isinstance(ids, list):
            raise ValueError("memory_ids must be an array")
        if "memory_id" in params:
            ids = [params["memory_id"], *ids]
        if not ids:
            recent = self._recent_recall.get(session, {})
            ids = [mid for mid, subject in recent.items() if names_subject(text, subject)]
            if not ids and len(recent) == 1 and SERIOUS.search(text):
                ids = list(recent)
        for mid in dict.fromkeys(self._positive_id(v, "memory_id") for v in ids[:5]):
            if dynamics.contest(self._conn, mid, text, private_context=private_ctx):
                contested.append(mid)
    if text and not fiction_or_meta(text, source) and text == direct.strip():
        text = original
    queued = _w2.windows.accumulate(
        self._conn,
        self.queue,
        session,
        "" if fiction_or_meta(text, source) else text,
        previous_assistant=params.get("previous_assistant"),
        provenance=params,
        switch=params.get("switch") is True or params.get("event") == "SWITCH",
    )
    if contested or queued:
        self._dirty.set()
        self._wake.set()
    if queued:
        self._model_wake.set()
    return {**state, "contested": contested, "windows": queued}


def memory_reinforce(self, params):
    if self._shielded(params):
        return {"ok": False, "skipped": "no_trace_mode"}
    if self._private(params):
        return {"retention_tier": None}
    result = dynamics.reinforce(
        self._conn,
        self._positive_id(params.get("memory_id"), "memory_id"),
        session_id=self._session(params),
        active=self._bool(params, "active"),
    )
    if result:
        self._dirty.set()
    return {"retention_tier": result}


def session_close(_w2, self, params):
    session = self._session(params)
    if not self._private(params) and not self._no_trace(params):
        _w2.windows.accumulate(
            self._conn,
            self.queue,
            session,
            "",
            switch=True,
            previous_assistant=params.get("previous_assistant"),
        )
        self._wake.set()
        self._model_wake.set()
    self._recent_recall.pop(session, None)
    for cid, pending in list(self._pending_recalls.items()):
        if pending["session_id"] == session:
            self._pending_recalls.pop(cid, None)
    for key in list(self._confirmed_turns):
        if key[0][2] == session:
            self._confirmed_turns.pop(key, None)
    return {"closed": True}


def queue_drain(self, params):
    self._model_wake.set()
    return {"scheduled": True, **self.queue_status(params)}


def queue_status(self, params):
    counts = dict(self._conn.execute("SELECT status,COUNT(*) FROM llm_task_queue GROUP BY status"))
    return {"counts": counts}
