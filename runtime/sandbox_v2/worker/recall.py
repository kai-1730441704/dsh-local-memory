import hashlib
import json
import math
import re
import time
from uuid import uuid4

from .dispatch import RecallChanged, inference, refresh_generation
from .gpu_policy import gpu_allowed
from .. import dynamics_engine as dynamics, retrieval
from ..core import security, text as core_text
from ..core.worker_base import JsonRpcError
from ..policy import serious_denial
from ..policy_tuning import MEMORY_POLICY, RECALL_POLICY
from ..privacy_guard import epoch, forgotten, forgotten_turn, scope
from ..schema import transaction


def memory_reactivate_cold(self, params):
    aid = self._positive_id(params.get("archive_id"), "archive_id")
    private = not self._shielded(params) and params.get("allow_private", params.get("allowPrivate", False)) is True
    access = {**params}
    queued = (
        not params.get("shadow")
        and not params.get("paused")
        and params.get("enabled") is not False
        and not self._private(params)
        and not self._no_trace(params)
        and not self.read_only
        and dynamics.request_reactivation(self._conn, aid, allow_private=private, access=access)
    )
    if queued:
        self._wake.set()
    return {"ok": queued, "queued": queued, "archive_id": aid}


def candidate_hash(conn, ident, *, cold=False):
    sql = (
        "SELECT mem_id,source_ref,subject,body,privacy,zone,record_json,reactivated_at FROM cold_archive WHERE id=?"
        if cold
        else "SELECT subject,body,detail,privacy,zone,source_path,status FROM memories WHERE id=?"
    )
    row = conn.execute(sql, (ident,)).fetchone()
    return hashlib.sha256(json.dumps(list(row)).encode()).digest() if row else None


def _reranker_ready(supervisor):
    return supervisor.ready("reranker") or supervisor.ready("rerank")


def _prewarm_blocked(self, session):
    policy = self.queue._policy
    return (
        self._closing
        or policy(self._conn).get("blocked")
        or bool(
            session
            and (
                policy(self._conn, session).get("blocked")
                or self.queue._permissions.get(session, {}).get("blocked")
                or forgotten(self._conn, session_id=session)
            )
        )
    )


def handle_recall_prewarm(self, params):
    def denied(reason):
        return {"ok": False, "warmed": False, "reason": reason}

    revision = getattr(self._request_state, "prewarm_revision", retrieval.prewarm_revision())
    try:
        if self._private(params) or self._no_trace(params) or self._shielded(params):
            return denied("protected")
        session = self._session(params, optional=True)
        if _prewarm_blocked(self, session):
            return denied("protected")
        query = self._text(params, "query", "").strip()
        if not 4 <= len(query) <= RECALL_POLICY["query_chars"] or security.contains_credential(query):
            return denied("query")
        if not gpu_allowed(self, params):
            return denied("gpu_disabled")
        profile = params.get("retrieval_profile", self.retrieval_profile)
        if profile not in retrieval.c1.PROFILES:
            return denied("profile")
        if forgotten_turn(self._conn, query) or revision != retrieval.prewarm_revision():
            return denied("revoked")
    except (JsonRpcError, TypeError, ValueError):
        return denied("invalid")

    key = retrieval.prewarm_key(self._conn, query, profile)
    deadline = time.monotonic() + 2.0
    capture = {
        "query_embedding": None,
        "embed_mode": "auto",
        "rerank_scores": {},
        "rerank_margins": {},
        "rerank_temp": None,
        "revision": revision,
    }
    try:
        with inference(self, session):
            embedder = self._embedder
            if embedder and (
                not isinstance(embedder, retrieval.LlamaServerEmbeddings)
                or (self.supervisor and self.supervisor.ready("embed"))
            ):
                try:
                    try:
                        vector = embedder.embed([query], kind="query", task_mode="auto", deadline=deadline)[0]
                    except TypeError as exc:
                        if "task_mode" not in str(exc):
                            raise
                        vector = embedder.embed([query], kind="query", deadline=deadline)[0]
                    if len(vector) and all(map(math.isfinite, vector)) and any(vector):
                        capture["query_embedding"] = list(map(float, vector))
                except (core_text.BackendUnavailable, TimeoutError, IndexError, TypeError, ValueError):
                    pass
            if (
                self._reranker
                and self.supervisor
                and _reranker_ready(self.supervisor)
                and core_text.local_rerank_model("auto")
                and revision == retrieval.prewarm_revision()
                and gpu_allowed(self, params)
            ):
                level = self.hot_path.level(True, True)
                if level in ("L0", "L1"):
                    retrieval.recall(
                        self._conn,
                        query,
                        purpose="auto",
                        top_k=8,
                        budget=1200,
                        level=level,
                        now=time.time(),
                        deadline=deadline,
                        context=self._context({}, query, session),
                        allow_private=False,
                        embedder=embedder if capture["query_embedding"] else None,
                        reranker=self._reranker,
                        model="0.6b",
                        retrieval_profile=profile,
                        prewarm=capture,
                    )
    except RecallChanged:
        return denied("revoked")
    except (core_text.BackendUnavailable, TimeoutError, RuntimeError, ValueError, TypeError, KeyError):
        return denied("unavailable")
    if capture["query_embedding"] is None and not capture["rerank_scores"]:
        return denied("unavailable")
    if (
        _prewarm_blocked(self, session)
        or not gpu_allowed(self, params)
        or key != retrieval.prewarm_key(self._conn, query, profile)
        or not retrieval.put_prewarm_entry(key, **capture)
    ):
        return denied("revoked")
    return {
        "ok": True,
        "warmed": True,
        "embedWarmed": bool(capture["query_embedding"]),
        "rerankWarmed": bool(capture["rerank_scores"]),
    }


def _trace_id(self, params, key):
    value = self._text(params, key, "").strip()
    if len(value) > 64 or security.contains_credential(value):
        raise JsonRpcError(-32602, f"invalid {key}")
    return value


def handle_recall_query(self, params, *, deadline=None, _retry=False):
    query = self._text(params, "query", "").strip()
    request_id = _trace_id(self, params, "requestId")
    turn_id = _trace_id(self, params, "turnId")
    echo = {"request_id": request_id} if request_id else {}
    session = self._session(params, optional=True)
    purpose = params.get("purpose", "auto")
    profile = params.get("retrieval_profile", self.retrieval_profile)
    if profile not in retrieval.c1.PROFILES:
        raise ValueError("invalid retrieval_profile")
    if profile == "c1_shadow":
        params = {**params, "shadow": True}
    if purpose not in (None, "auto", "active") or len(query) > RECALL_POLICY["query_chars"]:
        raise ValueError("invalid recall purpose or query length")
    mode = self._text(params, "mode", "auto")
    if mode not in ("auto", "local", "local-0.6b", "fts"):
        raise ValueError("sandbox recall requires a local backend")
    top_k = self._integer(params, "k", 8, 1, 50)
    budget = self._integer(params, "budget", 1200, 0, 1_000_000)
    actor_filter = ""
    offset = 0
    if purpose == "active":
        if params.get("actor_filter") is not None:
            raw_af = self._text(params, "actor_filter", "").strip()
            if len(raw_af) > 48 or security.contains_credential(raw_af):
                raise JsonRpcError(-32602, "invalid actor_filter")
            actor_filter = raw_af
        if params.get("offset") is not None:
            offset = self._integer(params, "offset", 0, 0, 24)
    start = time.monotonic()
    expires, _ = self._deadline(params, default_seconds=2.0 if purpose == "active" else 0.45)
    deadline = min(expires, deadline) if deadline is not None else expires
    now = time.monotonic()
    if session and not params.get("shadow"):
        expire_pending(self, now)
        for cid, old in list(self._pending_recalls.items()):
            if old["session_id"] == session and (
                old["scope"] != scope(params)
                or old["authVersion"] != params.get("authVersion")
                or self._private(params)
                or self._no_trace(params)
                or self._shielded(params)
            ):
                self._pending_recalls.pop(cid, None)
    context = self._context(params, query, session)
    shielded = self._shielded(params)
    rerank_model = self._requested_rerank_model(params)
    focused = self._text(params, "focused_query", "").strip()[:220] if params.get("focused_query") is not None else ""
    normalized = core_text.normalize(query)
    current = self._text(params, "current_user_text", "")

    def accepted_terms(key, limit, *, contextual=False):
        values = params.get(key, params.get({"context_anchors": "anchors", "query_terms": "terms"}.get(key, key)))
        if not isinstance(values, list):
            return ()
        haystack = core_text.normalize(current) if key == "current_terms" else normalized
        return tuple(
            dict.fromkeys(
                core_text.normalize(term)
                for term in values[:limit]
                if isinstance(term, str)
                and 2 <= len(term.strip()) <= 64
                and not security.contains_credential(term)
                and not re.search(r"[\x00-\x1f]", term)
                and (
                    core_text.contextual_pattern(term).search(normalized.replace("\\", "/"))
                    if contextual
                    else core_text.normalize(term) in haystack
                )
            )
        )

    items, metadata = [], {"level": "L3" if not gpu_allowed(self, params) else "L2"}
    allow_private = not shielded and params.get("allowPrivate") is not False and (
        "allow_private" not in params or self._bool(params, "allow_private")
    )
    access = {**params, "shielded": shielded, "privateMode": self._private(params), "allow_private": allow_private}
    if query and params.get("small_talk_skip") is not True and not self._private(params):
        local = mode != "fts" and gpu_allowed(self, params)
        ready = bool(self._reranker and core_text.local_rerank_model(purpose, rerank_model=rerank_model))
        if self.supervisor:
            ready = local and ready and _reranker_ready(self.supervisor)
        level = self.hot_path.level(local, ready)
        rank = level in ("L0", "L1")
        try:
            with inference(self, session):
                items, metadata = retrieval.recall(
                    self._conn,
                    query,
                    purpose=purpose,
                    top_k=min(top_k, 8) if purpose == "active" else top_k,
                    level=level,
                    budget=budget,
                    deadline=deadline,
                    now=time.time(),
                    context=context,
                    allow_private=allow_private,
                    embedder=self._embedder if local else None,
                    reranker=self._reranker if rank else None,
                    model="0.6b" if rank else None,
                    source_filter=self._text(params, "source_filter", "") if purpose == "active" else "",
                    section_filter=self._text(params, "section_filter", "") if purpose == "active" else "",
                    actor_filter=actor_filter,
                    offset=offset,
                    focused_query=focused,
                    query_terms=accepted_terms("query_terms", 20),
                    current_terms=accepted_terms("current_terms", 20),
                    contextual_terms=accepted_terms("contextual_terms", core_text.MAX_CONTEXTUAL_TERMS, contextual=True),
                    context_anchors=accepted_terms("context_anchors", 4, contextual=True),
                    suppress_work=params.get("suppress_work") is True,
                    current_user_text=current,
                    retrieval_profile=profile,
                    count_gray=not self._no_trace(params) and not shielded,
                    no_trace=self._no_trace(params),
                    shielded=shielded,
                    use_prewarm=(
                        local
                        and not shielded
                        and not self._no_trace(params)
                        and retrieval.has_prewarm_entries()
                        and not _prewarm_blocked(self, session)
                    ),
                )
        except RecallChanged as race:
            if (
                race.revoked
                or _retry
                or time.monotonic() >= deadline
                or (session and forgotten(self._conn, session_id=session))
            ):
                return {
                    **echo,
                    "recall_state": "stale",
                    "forgetEpoch": epoch(self._conn),
                    "items": [],
                    "cold_matches": [],
                    "snapshot_retries": int(_retry),
                    "prewarmHit": False,
                    "level": level,
                    "embed_ms": 0.0,
                    "embed_fallback": None,
                    "rerank_prep_ms": 0.0,
                }
            refresh_generation(self, self._conn)
            result = handle_recall_query(self, params, deadline=deadline, _retry=True)
            result["elapsed_ms"] = round((time.monotonic() - start) * 1000, 2)
            result["snapshot_retries"] = 1
            return result
        if "gray_count" in metadata:
            self._gray_rr_count = getattr(self, "_gray_rr_count", 0) + metadata.pop("gray_count")
        eff_level = metadata.setdefault("level", level)
        # Publish only after inference has revalidated the retrieval snapshot.
        if not shielded and not self._no_trace(params):
            self._last_retrieval = {
                "level": eff_level,
                "embed_fallback": metadata.get("embed_fallback"),
                "rerank_fallback": metadata.get("rerank_fallback"),
                "ts": time.time(),
            }
        if rank and not metadata.get("prewarm_rerank_hit") and (
            metadata.get("rerank_model_used") or metadata.get("rerank_fallback")
        ):
            self.hot_path.observe(
                metadata.get("rerank_pass1_ms", metadata.get("rerank_ms", 0.0)),
                metadata.get("rerank_fallback"),
            )
    if not allow_private:
        items = [it for it in items if it.get("privacy") != "private"]
    assoc = {}
    if (
        params.get("association_check") is True
        and profile == "c1_live"
        and purpose == "auto"
        and not shielded
        and not self._no_trace(params)
        and metadata.get("level") in ("L0", "L1")
    ):
        for it in items:
            mid = it["mem_id"]
            if (
                type(mid) != int
                or it["privacy"] != "normal"
                or it["zone"] not in ("global", "daily")
                or it["window"]["excerpt"]
                or (it["rr"] or 0) < 0.25
                or it["source"].startswith("cold/")
            ):
                continue
            name = re.search(r"[「“『]([^」”』\r\n]{2,14})[」”』]", it["text"])
            topic = name[1] if name else it["subject"] or mid
            key = f"association:{mid}:" + hashlib.sha256(json.dumps([scope(params)[:2], topic]).encode()).hexdigest()
            assoc[mid] = key
            expiry = self._conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
            it["association_until_ms"] = int(expiry[0]) if expiry else 0
    confirmation_id = None
    recordable = not (
        params.get("shadow")
        or params.get("autonomous")
        or self._private(params)
        or shielded
        or self.read_only
        or serious_denial(current, private_context=context["zone"] == "private")
    )
    for item in items:
        item["spans"] = self._compute_spans(item["text"], query.split())
        item["evidence_zone_allowed"] = True
    if purpose == "active" and offset > 0:
        metadata.setdefault("has_more", False)
        metadata.setdefault("next_offset", None)
    cold_matches = []
    if (
        purpose == "active"
        and not self._private(params)
        and not params.get("source_filter")
        and not params.get("section_filter")
        and not actor_filter
        and offset == 0
    ):
        if query and not security.contains_credential(query):
            cold_matches = [
                item
                for item in dynamics.cold_search(
                    self._conn,
                    query,
                    allow_private=allow_private,
                    access=access,
                    limit=MEMORY_POLICY["cold_matches"],
                    timeout_ms=MEMORY_POLICY["cold_timeout_ms"],
                )
                if not (params.get("suppress_work") and item["zone"] == "work")
            ]
    if metadata.get("level") in ("L2", "L3"):
        match = retrieval.literal_hit if profile == "v2_safe" else retrieval.c1.literal_hit
        cold_matches = [c for c in cold_matches if match(query, (c.get("subject") or "") + " " + (c.get("text") or ""))]
    if purpose == "active":
        items, cold_matches = items[:min(top_k, 8)], cold_matches[:3]
    binding = {}
    session_auth = self.queue._policy(self._conn, session).get("authVersion") if session else None
    auth_version = params.get("authVersion")
    auth_ok = (
        True
        if session_auth is None
        else (type(auth_version) is type(session_auth) and auth_version == session_auth)
    )
    if (
        recordable
        and session
        and current
        and (items or cold_matches)
        and turn_id
        and auth_ok
    ):
        confirmation_id = uuid4().hex
        binding = {
            "session_id": session,
            "turnId": turn_id,
            "requestId": request_id or uuid4().hex,
            "attempt": params.get("attempt", 1),
            **({"authVersion": auth_version} if auth_version is not None else {}),
            "forgetEpoch": epoch(self._conn),
            "contentHash": hashlib.sha256(json.dumps([current, items, cold_matches], sort_keys=True).encode()).hexdigest(),
        }

        def entry(it):
            return (it["subject"], False, it["privacy"] == "private")

        pending = {
            **binding,
            "authVersion": auth_version,
            "deferred": params.get("defer_confirmation") is True,
            "said_at": params.get("said_at"),
            "assoc": assoc,
            "scope": scope(params),
            "until": now + 90,
            "binding": binding,
            "textHash": hashlib.sha256(current.encode()).digest(),
            "active": purpose == "active",
            "items": {it["mem_id"]: entry(it) for it in items if type(it.get("mem_id")) is int},
            "cold": {it["archive_id"] for it in cold_matches if it["can_reactivate"]},
        }
        pending["digests"] = {mid: candidate_hash(self._conn, mid) for mid in pending["items"]}
        pending["digests"].update({-aid: candidate_hash(self._conn, aid, cold=True) for aid in pending["cold"]})
        if len(self._pending_recalls) >= RECALL_POLICY["pending_sessions"] * 4:
            self._pending_recalls.pop(next(iter(self._pending_recalls)))
        self._pending_recalls[confirmation_id] = pending
    return {
        **echo,
        "retrieval_profile": profile,
        "forgetEpoch": epoch(self._conn),
        "prewarmHit": bool(metadata.get("prewarm_embed_hit") or metadata.get("prewarm_rerank_hit")),
        **({"confirmation_id": confirmation_id, "binding": binding} if confirmation_id else {}),
        "items": items,
        "recall_state": "complete",
        "turn_zone": context["zone"],
        "forced_local": True,
        **({"cold_matches": cold_matches} if purpose == "active" else {}),
        "evidence_context": {"mode": context["mode"], "turnZone": context["zone"]},
        "main_tokens": sum(item["tokens"] for item in items),
        "sibling_tokens": 0,
        "backend_used": (
            retrieval.vector_backend(self._embedder, profile)
            if any("vector" in i["routes"] for i in items)
            else "fts"
        ),
        "elapsed_ms": round((time.monotonic() - start) * 1000, 2),
        "mem_flags": core_text.read_mem_flags(),
        "embed_ms": 0.0,
        "embed_fallback": None,
        "rerank_prep_ms": 0.0,
        **metadata,
    }


def expire_pending(self, now):
    for cache in (self._pending_recalls, self._confirmed_turns):
        for k, v in list(cache.items()):
            if v["until"] <= now:
                cache.pop(k, None)


def confirm_recall(self, params):
    session = self._session(params)
    now = time.monotonic()
    expire_pending(self, now)
    key = params.get("confirmation_id")
    p = self._pending_recalls.get(key)
    reject = {"confirmed": False}
    if p and (p.get("deferred") or "delivery_outcome" in params or "delivered_output" in params):
        if params.get("delivered_output") is not True or params.get("delivery_outcome") not in (
            "completed",
            "stop",
            "end_turn",
            "tool_calls",
        ):
            return reject
    session_auth = self.queue._policy(self._conn, session).get("authVersion") if session else None
    if (
        not p
        or self.read_only
        or self._private(params)
        or self._shielded(params)
        or any(params.get(k) for k in ("autonomous", "shadow", "paused"))
        or params.get("enabled") is False
        or p["scope"] != scope(params)
        or any(type(params.get(k)) is not type(v) or params[k] != v for k, v in p["binding"].items())
        or (p["authVersion"] is None and params.get("authVersion") is not None)
        or (session_auth is not None and (type(p["authVersion"]) is not type(session_auth) or p["authVersion"] != session_auth))
        or epoch(self._conn) != p["forgetEpoch"]
    ):
        return reject
    current = self._text(params, "current_user_text", "")
    if hashlib.sha256(current.encode()).digest() != p["textHash"]:
        return reject
    ids, cold = params.get("mem_ids", []), params.get("archive_ids", [])
    if any(not isinstance(xs, list) or any(type(x) is not int for x in xs) for xs in (ids, cold)):
        raise ValueError("invalid survivor ids")
    if not set(ids) <= p["items"].keys() or not set(cold) <= p["cold"]:
        return reject
    mid = params.get("association_mid")
    association_mid = mid
    association = p.get("assoc", {}).get(mid) if type(mid) == int and mid in ids and not self._shielded(params) else None
    if "done" in p:
        same = p["done"] == (ids, cold)
        if same and association and p.get("unknown") == association and params.get("association_mentioned") is True:
            with transaction(self._conn):
                set_expiry(self._conn, association, 7)
            p.pop("unknown", None)
        return {"confirmed": False, "duplicate": True, "already_applied": same}
    if any(candidate_hash(self._conn, mid) != p["digests"][mid] for mid in ids) or any(
        candidate_hash(self._conn, aid, cold=True) != p["digests"][-aid] for aid in cold
    ):
        return reject
    private = not self._shielded(params) and params.get("allow_private") is True
    turn = (p["scope"], str(p["turnId"]))
    record = self._confirmed_turns.setdefault(turn, {"until": now + 120, "seen": set(), "requests": set()})
    request = str(p["requestId"])
    if request in record["requests"]:
        return {"confirmed": False, "duplicate": True}
    record["until"] = now + 120
    delivered = {}
    for mid in ids:
        subject, engaged, secret = p["items"][mid]
        if (
            (secret and not private)
            or forgotten(self._conn, mem_id=mid)
            or not self._conn.execute(
                "SELECT 1 FROM memories m JOIN memory_dynamics d ON m.id=d.mem_id "
                "WHERE m.id=? AND m.status='live' AND d.quarantine_state='none'",
                (mid,),
            ).fetchone()
        ):
            return reject
        if mid not in record["seen"]:
            delivered[mid] = (subject, engaged)
    queued = set()
    with transaction(self._conn):
        for aid in set(cold):
            if -aid not in record["seen"] and dynamics.request_reactivation(
                self._conn, aid, allow_private=private, access={**params}
            ):
                queued.add(-aid)
        if association and association_mid in delivered:
            set_expiry(self._conn, association, 1)
            p["unknown"] = association
        if delivered:
            _record_delivery(self, session, delivered, explicit=p["active"], said_at=p["said_at"])
    if not (delivered or queued):
        return reject
    if queued:
        self._wake.set()
    record["seen"].update(delivered.keys() | queued)
    record["requests"].add(request)
    p["done"] = (ids, cold)
    return {"confirmed": True}


def set_expiry(conn, key, days):
    until = int((time.time() + days * 86400) * 1000)
    conn.execute(
        "INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=max(CAST(v AS INTEGER),?)",
        (key, until, until),
    )


def _record_delivery(self, session, delivered, *, explicit, said_at):
    if session:
        self._recent_recall.pop(session, None)
        if len(self._recent_recall) >= RECALL_POLICY["pending_sessions"]:
            self._recent_recall.pop(next(iter(self._recent_recall)))
        self._recent_recall[session] = {mid: value[0] for mid, value in delivered.items()}
    stamp = time.time()
    for mid, (_, engaged) in delivered.items():
        dynamics.record_delivery(self._conn, mid, session, stamp, engaged=engaged, explicit=explicit, said_at=said_at)
        self._dirty.set()
    if delivered:
        self._wake.set()
