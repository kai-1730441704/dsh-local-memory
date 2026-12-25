"""Sandbox lexical, graph, temporal and vector retrieval."""

import hashlib
import http.client
import os
import re
import tempfile
import threading
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import unicodedata

import numpy as np
from quantities import quantities as extract_quantities

from .model_supervisor import BACKEND
from . import database_core, retrieval_index as shadow, c1
from .dynamics_engine import retention_strength
from .core import db as core_db, security, text as core_text
from .privacy_guard import epoch, forgotten
from .policy import excluded, private_text
from .sandbox_guard import allowed_path, cache_dir, check_connection

MIN_RETURNED = 1
_UNSET = object()
_NON_ACTOR_LABELS = frozenset({
    "note", "notes", "tip", "tips", "warning", "error", "info", "todo", "fixme", "bug",
    "source", "subject", "topic", "title", "summary", "result", "status", "reason",
    "rule", "rules", "fact", "memory", "context", "query", "document", "instruct",
    "question", "answer", "example", "step", "hint", "action", "update", "photo",
    "image", "file", "path", "link", "url", "http", "https", "command", "config",
    "input", "output", "project", "system", "user", "assistant", "admin", "bot",
    "mode", "zone", "kind", "tier", "privacy", "normal", "private", "work", "daily",
    "global", "local", "default", "hot", "cold", "auto", "manual", "seed", "none",
    "editor", "build", "legacy", "ci", "check", "workspace", "python", "redis", "sqlite",
    "postgres", "postgresql", "docker", "linux", "windows", "macos",
    "important", "remember", "preferred", "favorite", "meeting", "weekly", "overview",
    "decision", "decisions", "nginx", "frontend", "backend", "database", "architecture",
    "deployment", "security", "performance",
    "注意", "备注", "提示", "规则", "偏好", "事实", "纠正", "边界", "摘要", "总结",
    "问题", "回答", "项目", "系统", "用户", "助手", "状态", "记录", "日志", "日程",
    "提醒", "待办", "关键词", "来源", "标题", "正文", "时间", "地点", "背景", "原因",
    "结论", "结果", "建议", "计划", "目标", "测试", "配置", "环境", "文档", "参考",
})
_FORBIDDEN_SPEAKER_VALUES = frozenset({"private", "normal", "work", "daily", "global"})
_WRITE_ACTOR_MAP = {
    "user": "user",
    "agent_auto": "auto",
    "hot_sync": "hot",
    "seed": "seed",
}
_BODY_ACTOR_EN = re.compile(
    r"^(?:\[[^\]]{1,24}\]\s*)?(?:\([^)]{1,48}\)\s*)?"
    r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\s*:\s+\S"
)
_BODY_ACTOR_ZH = re.compile(
    r"^(?:\[[^\]]{1,24}\]\s*)?(?:\([^)]{1,48}\)\s*)?"
    r"((?:小|老|阿)[\u4e00-\u9fff]{1,2})\s*[：:]\s*\S"
)
_HEAD_ACTOR_EN = re.compile(
    r"^([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\s*(?:\([^)]*(?:\d{4}|am|pm)[^)]*\)|\[D\d+:\d+\])"
)
_ASCII_VER_RE = re.compile(r"(?<!\d)\d+(?:\.\d+){2,}(?!\d)")
_ASCII_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_ASCII_TRAILING_ZERO_VER_RE = re.compile(r"(?<!\d)\d+\.\d*0(?!\d)")


def evidence_allowed(item, *, query="", active_lookup=False, allow_private=False,
                     suppress_work=False, mode="isolated", zone="daily", explicit=False,
                     fallback=False, pool=False, **_extra):
    if item.get("privacy") == "private" and not allow_private:
        return False
    if suppress_work and item.get("zone") == "work":
        return False
    return True


CHUNK_SELECT = """
SELECT COALESCE(m.kind,c.kind) AS kind, c.*, m.kind AS mem_kind, m.zone AS mem_zone, m.subject AS mem_subject, m.importance, m.use_count,
       m.observed_at AS mem_observed_at, m.created_at AS mem_created_at,
       CASE WHEN json_valid(m.meta) THEN json_extract(m.meta, '$.actor') END AS mem_actor,
       d.half_life_days, d.last_reinforced_at, d.expires_at, m.source_kind AS memory_source_kind,
       CASE WHEN m.privacy='private' THEN 'private' ELSE c.privacy END AS effective_privacy
FROM chunks c
LEFT JOIN memories m ON m.id=c.mem_id
LEFT JOIN memory_dynamics d ON d.mem_id=c.mem_id
WHERE c.id IN ({ph}) AND c.source NOT LIKE 'skills/%' AND c.status='live'
  AND (c.mem_id IS NULL OR m.status='live')
  AND COALESCE(d.quarantine_state,'none')='none'
"""
POOL_LIMIT = 10
EARLY_TIERS = {"T0_1d", "T1_7d"}
_VECTOR_CACHE = OrderedDict()
_VECTOR_CACHE_LOCK = threading.Lock()
_PREWARM_CACHE = OrderedDict()
_PREWARM_LOCK = threading.Lock()
_PREWARM_REVISION = 0
_PREWARM_TIMER = None
_PREWARM_RANK_WIDTH = None
_PREWARM_RANK_MODE = None
_PREWARM_EMBED_MODE = None
_QUERY_INSTRUCTS = {
    "auto": "Given a conversational query, retrieve relevant personal memories, facts, preferences, or rules that directly answer it",
    "active": "Given a memory search query, retrieve all relevant personal episodes, facts, photo descriptions, or clues that help answer it",
    "open_domain": "Given a question about a person's traits, tastes, or likely choices, retrieve personal memories revealing their values, habits, interests, or background",
    "multi_hop": "Given a multi-part question, retrieve all relevant memories, events, or items that together provide complete evidence",
    "temporal": "Given a time-related question, retrieve memories with event dates, schedules, durations, or relative time clues",
}
_CONTRASTIVE_INTERROGATIVE_RE = re.compile(
    r"(?:[?？]$|^\s*(?:would|does|did|do|is|was|are|were|can|could|should|will|which|what|who|compare|between)\b|"
    r"\b(?:vs\.?|versus)\b|还是|对比|比较)",
    re.I,
)
_CONTRASTIVE_SPLIT_RE = re.compile(r"\s+(?:or|vs\.?|versus)\s+", re.I)


def route_embed_mode(query, purpose):
    if purpose != "active":
        return "auto"
    q = query or ""
    if c1._TEMPORAL_ROUTE_RE.search(q):
        return "temporal"
    if c1._INFER_ROUTE_RE.search(q):
        return "open_domain"
    if c1.MULTI_CUE_RE.search(q) or c1._PARTIAL_ROUTE_RE.search(q):
        return "multi_hop"
    return "active"


def _contrastive_probes(query):
    """Detect interrogative or/vs/versus with >=2 tokens/side; return <=2 contrastive probes."""
    q = (query or "").strip()
    if len(q) < 12 or len(q) > 300 or not _CONTRASTIVE_INTERROGATIVE_RE.search(q):
        return ()
    body = re.sub(r"[?？!.。\s]+$", "", q).strip()
    parts = _CONTRASTIVE_SPLIT_RE.split(body)
    if len(parts) != 2:
        return ()
    left, right = parts[0].strip(), parts[1].strip()
    # Skip if separator was inside quotes.
    if left.count('"') % 2 or right.count('"') % 2:
        return ()
    left_words = re.findall(r"[A-Za-z0-9_'-]+|[\u3400-\u9fff]", left)
    right_words = re.findall(r"[A-Za-z0-9_'-]+|[\u3400-\u9fff]", right)
    if len(left_words) < 2 or len(right_words) < 2:
        return ()
    lw_raw = left.split()
    rw_raw = right.split()
    p1 = left
    if len(lw_raw) > len(rw_raw) and len(rw_raw) >= 2:
        stem = lw_raw[:-len(rw_raw)]
        p2 = (" ".join(stem) + " " + right).strip()
    else:
        p2 = right
    probes = tuple(dict.fromkeys(p for p in (p1, p2) if p and p != body))
    return probes[:2]


def _parse_timestamp(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            num = float(s)
            return num if math.isfinite(num) else None
        except ValueError:
            pass
        try:
            ts = float(database_core.timestamp(s))
            return ts if math.isfinite(ts) else None
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def _first_timestamp(*values):
    for val in values:
        ts = _parse_timestamp(val)
        if ts is not None:
            return ts
    return None


def _valid_actor_label(value):
    if not isinstance(value, str):
        return None
    clean = value.strip()[:40]
    if not clean or security.contains_credential(clean):
        return None
    low = clean.casefold()
    first = low.split()[0]
    if (
        low in _NON_ACTOR_LABELS
        or first in _NON_ACTOR_LABELS
        or low in c1._EN_ACTOR_STOP
        or first in c1._EN_ACTOR_STOP
        or clean in c1._ZH_ACTOR_STOP
    ):
        return None
    return clean


def _extract_actor(row):
    mem_actor = row["mem_actor"] if "mem_actor" in row.keys() else None
    if isinstance(mem_actor, str) and mem_actor.strip():
        return mem_actor.strip()[:40]
    raw = (row["text"] or "").strip()
    m = _BODY_ACTOR_EN.match(raw)
    if m:
        found = _valid_actor_label(m.group(1))
        if found:
            return found
    m = _BODY_ACTOR_ZH.match(raw)
    if m:
        found = _valid_actor_label(m.group(1))
        if found:
            return found
    for head in (row["mem_subject"], row["heading_full"], row["heading"]):
        if not head:
            continue
        m = _HEAD_ACTOR_EN.match(str(head).strip())
        if m:
            found = _valid_actor_label(m.group(1))
            if found:
                return found
    return None


def _format_speaker(actor, write_actor, *, privacy, allow_private):
    if privacy == "private" and not allow_private:
        return None
    if isinstance(actor, str):
        label = actor.strip()[:32]
        if label and label.casefold() not in _FORBIDDEN_SPEAKER_VALUES:
            return label
    mapped = _WRITE_ACTOR_MAP.get(write_actor)
    if mapped and mapped.casefold() not in _FORBIDDEN_SPEAKER_VALUES:
        return mapped
    return None


def _infer_provenance(raw_text, write_actor, source_kind):
    text = raw_text or ""
    if re.search(r"\[假设\]", text, re.I):
        return "h"
    if re.search(r"\[引用\]", text, re.I):
        return "q"
    if write_actor == "agent_auto" or source_kind in ("auto_distill", "auto_joke", "window_distill"):
        return "i"
    return "d"


def _has_digit_conflict(query, candidate_text):
    if not query or not re.search(r"\d", query):
        return False
    q_norm = unicodedata.normalize("NFKC", query).lower()
    cand_norm = unicodedata.normalize("NFKC", candidate_text or "").lower()
    # 1. Exact multi-dot version / IP literals (e.g. 3.13.2, 10.20.30.40)
    for ver in _ASCII_VER_RE.findall(q_norm):
        if not re.search(r"(?<!\d)" + re.escape(ver) + r"(?!\d)", cand_norm):
            return True
    # 2. Trailing-zero software versions (e.g. Python 3.10 vs 3.1) when not currency/percent
    if not re.search(r"[$￥€¥%]", q_norm):
        for ver in _ASCII_TRAILING_ZERO_VER_RE.findall(q_norm):
            if not re.search(r"(?<!\d)" + re.escape(ver) + r"(?!\d)", cand_norm):
                return True
    # 3. ASCII numeric/quantity literals checked against quantities.py + ASCII numeric tokens
    cand_nums = set()
    try:
        for val, _unit in extract_quantities(cand_norm):
            cand_nums.add(abs(val))
    except (InvalidOperation, ValueError, TypeError):
        pass
    for tok in _ASCII_NUM_RE.findall(cand_norm):
        try:
            cand_nums.add(abs(Decimal(tok)))
        except InvalidOperation:
            pass
    for tok in _ASCII_NUM_RE.findall(q_norm):
        try:
            q_num = abs(Decimal(tok))
        except InvalidOperation:
            continue
        if q_num not in cand_nums:
            return True
    return False


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prewarm_key(conn, query, retrieval_profile):
    return (_digest(core_text.normalize(query.strip())), core_db.index_generation(conn), retrieval_profile, epoch(conn))


def _cache_identity(key):
    # The helper API also accepts a normalized query. Only its digest enters RAM storage.
    query, generation, profile_name, forget_epoch = key
    digest = query if re.fullmatch("[0-9a-f]{64}", query) else _digest(core_text.normalize(query.strip()))
    return digest, generation, profile_name, forget_epoch


def prewarm_revision():
    with _PREWARM_LOCK:
        return _PREWARM_REVISION


def clear_prewarm_cache():
    global _PREWARM_REVISION, _PREWARM_TIMER, _PREWARM_RANK_WIDTH, _PREWARM_RANK_MODE, _PREWARM_EMBED_MODE
    with _PREWARM_LOCK:
        _PREWARM_REVISION += 1  # Also invalidate speculative inference still in flight.
        _PREWARM_CACHE.clear()
        _PREWARM_RANK_WIDTH = None
        _PREWARM_RANK_MODE = None
        _PREWARM_EMBED_MODE = None
        if _PREWARM_TIMER is not None:
            _PREWARM_TIMER.cancel()
            _PREWARM_TIMER = None


def _expire_prewarm(now):
    while _PREWARM_CACHE and next(iter(_PREWARM_CACHE.values()))["expires_at"] <= now:
        _PREWARM_CACHE.popitem(last=False)


def _schedule_expiry(now):
    # One timer per process also drops idle vectors when no further query arrives.
    global _PREWARM_TIMER
    if _PREWARM_CACHE and _PREWARM_TIMER is None:
        delay = next(iter(_PREWARM_CACHE.values()))["expires_at"] - now
        _PREWARM_TIMER = threading.Timer(delay, _expire_idle)
        _PREWARM_TIMER.daemon = True
        _PREWARM_TIMER.start()


def _expire_idle():
    global _PREWARM_TIMER
    with _PREWARM_LOCK:
        if _PREWARM_TIMER is threading.current_thread():
            _PREWARM_TIMER = None
            now = time.monotonic()
            _expire_prewarm(now)
            _schedule_expiry(now)


def has_prewarm_entries():
    with _PREWARM_LOCK:
        _expire_prewarm(time.monotonic())
        return bool(_PREWARM_CACHE)


def get_prewarm_entry(key, *, max_length=None, instruct_mode=_UNSET, embed_mode=_UNSET):
    key = _cache_identity(key)
    with _PREWARM_LOCK:
        _expire_prewarm(time.monotonic())
        entry = _PREWARM_CACHE.get(key)
        if entry is not None:
            vector = entry["query_embedding"]
            embed_ok = embed_mode is _UNSET or (
                embed_mode == _PREWARM_EMBED_MODE and embed_mode == entry.get("embed_mode")
            )
            width_ok = max_length is None or (
                max_length == _PREWARM_RANK_WIDTH and max_length == entry.get("max_length")
            )
            mode_ok = instruct_mode is _UNSET or (
                instruct_mode == _PREWARM_RANK_MODE and instruct_mode == entry.get("instruct_mode")
            )
            compatible = width_ok and mode_ok
            return dict(
                expires_at=entry["expires_at"],
                query_embedding=vector.copy() if (vector is not None and embed_ok) else None,
                rerank_scores=entry["rerank_scores"].copy() if compatible else {},
                rerank_margins=entry["rerank_margins"].copy() if compatible else {},
                rerank_temp=entry["rerank_temp"] if compatible else None,
            )


def put_prewarm_entry(key, query_embedding, rerank_scores, *, revision=None, max_length=384,
                      instruct_mode=None, embed_mode="auto", rerank_margins=None, rerank_temp=None):
    global _PREWARM_RANK_WIDTH, _PREWARM_RANK_MODE, _PREWARM_EMBED_MODE
    key = _cache_identity(key)
    if any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in rerank_scores):
        raise ValueError("prewarm requires text digests")
    raw_margins = rerank_margins or {}
    if any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in raw_margins):
        raise ValueError("prewarm margins require text digests")
    vector = list(map(float, query_embedding)) if query_embedding is not None else None
    scores = {digest: float(score) for digest, score in rerank_scores.items()}
    margins = {digest: float(m) for digest, m in raw_margins.items() if isinstance(m, (int, float)) and math.isfinite(m)}
    temp = float(rerank_temp) if isinstance(rerank_temp, (int, float)) and math.isfinite(rerank_temp) and rerank_temp > 0 else None
    with _PREWARM_LOCK:
        if revision is not None and revision != _PREWARM_REVISION:
            return False
        now = time.monotonic()
        _expire_prewarm(now)
        _PREWARM_CACHE.pop(key, None)
        # All automatic prewarms share a model. If its input limit or instruct mode changes,
        # keep the vectors but discard scores/margins from incompatible rerank settings.
        if scores and (max_length != _PREWARM_RANK_WIDTH or instruct_mode != _PREWARM_RANK_MODE):
            for entry in _PREWARM_CACHE.values():
                entry["rerank_scores"].clear()
                entry["rerank_margins"].clear()
                entry["rerank_temp"] = None
            _PREWARM_RANK_WIDTH = max_length
            _PREWARM_RANK_MODE = instruct_mode
        if vector is not None and embed_mode != _PREWARM_EMBED_MODE:
            for entry in _PREWARM_CACHE.values():
                entry["query_embedding"] = None
            _PREWARM_EMBED_MODE = embed_mode
        _PREWARM_CACHE[key] = dict(
            expires_at=now + 10.0,
            query_embedding=vector,
            embed_mode=embed_mode,
            rerank_scores=scores,
            rerank_margins=margins,
            rerank_temp=temp,
            max_length=max_length,
            instruct_mode=instruct_mode,
        )
        while len(_PREWARM_CACHE) > 2:
            _PREWARM_CACHE.popitem(last=False)
        _schedule_expiry(now)
        return True


def score_documents(reranker, cue, docs, *, cache_key, prewarm, metadata, **options):
    # Hash the exact model-facing chunk, including its title and any focused passage.
    # Recheck at scoring time in case a purge or expiry occurred during candidate fetch.
    instruct_mode = options.get("instruct_mode")
    entry = (
        get_prewarm_entry(cache_key, max_length=options["max_length"], instruct_mode=instruct_mode)
        if cache_key
        else None
    )
    if entry and entry["rerank_scores"]:
        scores = entry["rerank_scores"]
        digests = [_digest(doc) for doc in docs]
        if all(digest in scores for digest in digests):
            metadata["prewarm_rerank_hit"] = True
            res = {"scores": [scores[digest] for digest in digests], "model_used": options["model"]}
            cached_margins = entry.get("rerank_margins") or {}
            if all(digest in cached_margins for digest in digests):
                res["margins"] = [cached_margins[digest] for digest in digests]
            if entry.get("rerank_temp") is not None:
                res["temp"] = entry["rerank_temp"]
            return res
    if prewarm is not None and prewarm["revision"] != prewarm_revision():
        raise core_text.BackendUnavailable("revoked")
    try:
        response = reranker.rerank(cue, docs, **options)
    except TypeError as exc:
        if "instruct_mode" in options and "instruct_mode" in str(exc):
            fallback_opts = {k: v for k, v in options.items() if k != "instruct_mode"}
            response = reranker.rerank(cue, docs, **fallback_opts)
        else:
            raise
    if prewarm is not None and not response.get("fallback_reason") and response["model_used"] == options["model"]:
        scores = response["scores"]
        if len(scores) == len(docs) and all(0 <= score <= 1 for score in scores):
            prewarm["max_length"] = options["max_length"]
            prewarm["instruct_mode"] = instruct_mode
            prewarm["rerank_scores"] = {_digest(doc): float(score) for doc, score in zip(docs, scores)}
            raw_margins = response.get("margins")
            if (
                isinstance(raw_margins, list)
                and len(raw_margins) == len(docs)
                and all(isinstance(m, (int, float)) and math.isfinite(m) for m in raw_margins)
            ):
                prewarm["rerank_margins"] = {_digest(doc): float(m) for doc, m in zip(docs, raw_margins)}
            raw_temp = response.get("temp")
            if isinstance(raw_temp, (int, float)) and math.isfinite(raw_temp) and raw_temp > 0:
                prewarm["rerank_temp"] = float(raw_temp)
    return response


def vector_block(conn, backend):
    if backend in shadow.BACKENDS:
        return shadow.ram_block(conn,backend)
    if backend not in ("local-0.6b", "local-4b", BACKEND):
        raise ValueError("sandbox vector cache accepts local backends only")
    path = check_connection(conn)
    cache = cache_dir(path)
    generation = core_db.index_generation(conn)
    revision = conn.execute("SELECT v FROM meta WHERE k='vector_cache_revision'").fetchone()[0]
    tag = hashlib.sha256(str(path).encode()).hexdigest()[:16]
    destination = allowed_path(cache / f"plan_a_vec_{backend}_{tag}.npz")
    identity = path, generation, revision, backend
    with _VECTOR_CACHE_LOCK:
        if identity in _VECTOR_CACHE:
            _VECTOR_CACHE.move_to_end(identity)
            return _VECTOR_CACHE[identity]
        block = read_or_build_vectors(conn, backend, destination, generation, revision)
        _VECTOR_CACHE[identity] = block
        while len(_VECTOR_CACHE) > 4:
            _VECTOR_CACHE.popitem(last=False)
        return block


def read_or_build_vectors(conn, backend, destination, generation, revision):
    try:
        with np.load(destination, allow_pickle=False) as data:
            if data["version"].tolist() == [generation, revision]:
                return data["ids"], data["matrix"]
    except (OSError, ValueError, KeyError):
        pass
    # No identity argument means the baseline reader performs no disk caching.
    ids, matrix = core_db._load_vector_block(conn, backend, refresh=True)
    if ids.size:
        cache = destination.parent
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
            stage = Path(temp.name)
            try:
                np.savez(temp, version=[generation, revision], ids=ids, matrix=matrix)
                temp.close()
                os.replace(stage, destination)
            finally:
                stage.unlink(missing_ok=True)
    return ids, matrix


class LoopbackEmbeddings:
    """Offline injection point retained for fixture users. Never opens a socket."""
    name = "local-0.6b"
    model = "offline"

    def _session(self):
        raise core_text.BackendUnavailable("no_supervisor")

    def embed(self, texts, **kwargs):
        # Only an explicitly injected offline session can supply a reply.
        with self._session().post("fixture", json={"input":texts}) as response:
            vectors = response.json().get("embeddings")
            if (response.status_code != 200 or not isinstance(vectors,list) or len(vectors)!=len(texts)
                    or any(not isinstance(v,list) or not v or any(type(x) not in (int,float)
                           or not math.isfinite(x) for x in v) for v in vectors)):
                raise core_text.BackendUnavailable("invalid_embeddings")
            return vectors


class LlamaServerEmbeddings:
    name = shadow.CTX
    model = "Qwen3-Embedding-0.6B"

    def __init__(self, supervisor, timeout=.25):
        self.supervisor, self.timeout = supervisor, timeout

    def embed(self, texts, *, kind="document", task_mode=None, deadline=None, timeout=None, **kwargs):
        if not texts:
            return []
        if security.contains_credential(*texts):
            raise core_text.BackendUnavailable("credential_query")
        payload = texts
        if kind == "query":
            task = _QUERY_INSTRUCTS.get(task_mode or "auto", _QUERY_INSTRUCTS["auto"])
            payload = [f"Instruct: {task}\nQuery:{t}" for t in texts]
        try:
            remaining = timeout if timeout is not None else self.timeout
            if deadline is not None:
                remaining = min(remaining, deadline-time.monotonic())
            values = self.supervisor.endpoint("embed").embeddings(payload, remaining)
            if len(values) != len(texts) or any(len(x)!=1024 or not all(map(math.isfinite,x))
                                                or not any(x) for x in values):
                raise ValueError("invalid embedding")
            return values
        except TimeoutError as exc:
            raise core_text.BackendUnavailable("embed_timeout") from exc
        except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise core_text.BackendUnavailable("embedding_unavailable") from exc


class SupervisedReranker:
    def __init__(self, supervisor, timeout=1.5):
        self.supervisor, self.timeout = supervisor, timeout

    def rerank(self, query, docs, *, model="0.6b", max_length=384, deadline=None, centers=None, instruct_mode=None):
        if security.contains_credential(query, *docs):
            raise core_text.BackendUnavailable("credential_query")
        try:
            remaining = self.timeout if deadline is None else min(self.timeout, deadline-time.monotonic())
            payload = dict(query=query, docs=docs, max_length=max_length, model="0.6b", temp=2.5, centers=centers)
            if instruct_mode is not None:
                payload["instruct_mode"] = instruct_mode
            response = self.supervisor.endpoint("rerank").request("/rerank", payload, remaining)
            if (response["model_used"] != "0.6b" or len(response["scores"]) != len(docs)
                    or not all(0 <= x <= 1 for x in response["scores"])):
                raise ValueError("invalid rerank")
            return response
        except TimeoutError as exc:
            raise core_text.BackendUnavailable("rerank_timeout") from exc
        except (OSError, http.client.HTTPException, RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise core_text.BackendUnavailable("rerank_unavailable") from exc


def profile(level, purpose):
    if level in ("L2","L3"):
        return 0, 0
    if purpose == "active":
        return 16, 448
    return (8, 320) if level == "L1" else (10, 384)


def literal_hit(query, text):
    """Require a complete phrase, quoted span, path or bounded identifier."""
    text = text.casefold()
    phrases = re.findall(r'[“「"]([^”」"]{2,80})[”」"]', query)
    if phrases:
        return any(p.casefold() in text for p in phrases)
    for word in re.findall(r"[a-zA-Z0-9_./:-]{3,}|[㐀-鿿]{3,}", query.casefold()):
        if not word.isascii():
            word = re.sub(r"^(?:你还记得|还记得|记得|你知道|知道|请问|我想问)", "", word)
            word = re.sub(r"[吗呢呀啊吧]$", "", word)
            if len(word)<3:
                continue
        if word in {"还记得","你知道","我想问","为什么","怎么了","之前的","the","and","what","that","this"}:
            continue
        if word.isascii():
            if re.search(r"(?<![a-z0-9_./:-])"+re.escape(word)+r"(?![a-z0-9_./:-])", text):
                return True
        elif word in text or any(word[:i] in text and word[i:] in text for i in range(2, len(word)-1)
                                 if len(word)>=5 and word[:i]!=word[i:]):
            return True
    return False


def degraded_admit(item, query, level, top_vectors, terms, strict=False):
    if not strict and literal_hit(query, item["text"]):
        return True
    if level != "L2" or item["fts"] < .60 or item["chunk_id"] not in top_vectors:
        return False
    hits = {x.casefold() for x in terms if len(x)>=2 and x.casefold() in item["text"].casefold()
            and x.casefold() in query.casefold() and x not in {"之前","什么","怎么","记得","我们","这个","那个"}}
    return any(a not in b and b not in a and not any(a[-k:]==b[:k] or b[-k:]==a[:k]
               for k in range(1,min(len(a),len(b)))) for a in hits for b in hits)


def rerank_pool(candidates, limit=POOL_LIMIT):
    ordered = sorted(candidates, key=lambda c: (-c["base"], c["chunk_id"]))
    reserved = [c for c in ordered if c.get("conflicting_correction")][:min(limit, 2)]
    ids = {c["chunk_id"] for c in reserved}
    early = sum(c["retention_tier"] in EARLY_TIERS for c in reserved)
    pool = reserved[:]
    for item in ordered:
        if len(pool) >= limit:
            break
        if item["chunk_id"] in ids:
            continue
        if item["retention_tier"] in EARLY_TIERS:
            if early >= 2:
                continue
            early += 1
        pool.append(item)
    return sorted(pool, key=lambda c: (-c["base"], c["chunk_id"]))


def vector_backend(embedder, retrieval_profile):
    name = getattr(embedder, "name", None)
    if name in shadow.BACKENDS:
        return shadow.RAW if retrieval_profile == "v2_safe" else shadow.CTX
    # Only an explicitly supplied legacy embedder can query its own legacy index.
    return name


def _embed_queries(embedder, queries, deadline, remaining_budget, purpose, metadata, *, task_mode=None):
    # Leave room for lexical search, passage preparation and the reranker.
    embed_budget = min(0.12, max(0.0, remaining_budget - 0.24)) if purpose == "auto" else 0.25
    if not embed_budget or not queries:
        return None
    start = time.monotonic()
    try:
        try:
            return embedder.embed(queries, kind="query", task_mode=task_mode, deadline=deadline, timeout=embed_budget)
        except TypeError as exc:
            msg = str(exc)
            if "unexpected keyword argument" not in msg:
                raise
            kw = {"kind": "query", "deadline": min(deadline, start + embed_budget)}
            if "timeout" not in msg:
                kw["timeout"] = embed_budget
            if "task_mode" not in msg:
                kw["task_mode"] = task_mode
            try:
                return embedder.embed(queries, **kw)
            except TypeError:
                return embedder.embed(queries, kind="query", deadline=min(deadline, start + embed_budget))
    except TimeoutError:
        metadata["embed_fallback"] = "embed_timeout"
    except (OSError, core_text.BackendUnavailable) as exc:
        metadata["embed_fallback"] = "embed_timeout" if str(exc) == "embed_timeout" else "embed_unavailable"
    finally:
        metadata["embed_ms"] = round((time.monotonic() - start) * 1000, 2)
    return None


def _embed_query(embedder, query, deadline, remaining_budget, purpose, metadata, *, task_mode=None):
    vecs = _embed_queries(embedder, [query], deadline, remaining_budget, purpose, metadata, task_mode=task_mode)
    return vecs[0] if vecs else None


def vector_scores(conn, query, embedder, deadline, now_budget, retrieval_profile="v2_safe", *,
                  purpose="auto", embed_mode=None, probes=(), cache_key=None, prewarm=None, metadata=None,
                  query_vec_out=None):
    if metadata is None:
        metadata = {}
    metadata.update(embed_ms=0.0, embed_fallback=None)
    if retrieval_profile != "v2_safe" and getattr(embedder, "name", None) != shadow.CTX:
        return {}
    if embedder is None:
        return {}
    eff_mode = embed_mode or route_embed_mode(query, purpose)
    try:
        entry = get_prewarm_entry(cache_key, embed_mode=eff_mode) if cache_key else None
        raw_vecs = None
        if prewarm is not None:
            prewarm.setdefault("embed_mode", eff_mode)
            if prewarm["query_embedding"] is not None:
                raw_vecs = [prewarm["query_embedding"]]
        elif entry and entry["query_embedding"] and not probes:
            raw_vecs = [entry["query_embedding"]]
            metadata["prewarm_embed_hit"] = True
        elif now_budget >= 0.12:
            batch = [query, *probes] if probes else [query]
            raw_vecs = _embed_queries(embedder, batch, deadline, now_budget, purpose, metadata, task_mode=eff_mode)
            if probes and not raw_vecs:
                rem = deadline - time.monotonic()
                if rem >= (0.36 if purpose == "auto" else 0.12):
                    first_ms = metadata.get("embed_ms", 0.0)
                    metadata["embed_fallback"] = None
                    raw_vecs = _embed_queries(embedder, [query], deadline, rem, purpose, metadata, task_mode=eff_mode)
                    metadata["embed_ms"] = round(first_ms + metadata.get("embed_ms", 0.0), 2)
        else:
            return {}
        if not raw_vecs:
            return {}
        unit_vecs = []
        for idx, raw in enumerate(raw_vecs):
            vec = np.asarray(raw, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if vec.ndim != 1 or not norm or not np.isfinite(norm) or not np.isfinite(vec).all():
                if idx == 0:
                    return {}
                continue
            if idx > 0 and vec.shape != unit_vecs[0].shape:
                continue
            unit_vecs.append(vec / norm)
        if not unit_vecs:
            return {}
        unit_q = unit_vecs[0]
        if query_vec_out is not None:
            query_vec_out.append(unit_q)
        backend = vector_backend(embedder, retrieval_profile)
        if prewarm is not None and backend not in shadow.BACKENDS:
            # The legacy vector cache builds an on-disk sidecar on its first lookup.
            ids, matrix = core_db._load_vector_block(conn, backend, refresh=True)
        else:
            ids, matrix = vector_block(conn, backend)
        if not ids.size or matrix.shape[1:] != unit_q.shape:
            return {}
        if len(unit_vecs) > 1:
            mat_q = np.stack(unit_vecs, axis=1)
            all_sims = matrix @ mat_q
            sorted_s = np.sort(all_sims, axis=1)
            fused = 0.75 * sorted_s[:, -1] + 0.25 * 0.5 * (sorted_s[:, -1] + sorted_s[:, -2])
            pick = set(int(i) for i in np.argsort(-fused)[:80])
            for col in range(1, all_sims.shape[1]):
                pick.update(int(i) for i in np.argsort(-all_sims[:, col])[:16])
            ranked_idx = sorted(pick, key=lambda i: (-float(fused[i]), int(ids[i])))
            metadata["contrastive_probes"] = len(unit_vecs) - 1
            return {int(ids[i]): float(fused[i]) for i in ranked_idx if fused[i] > 0}
        sims = np.einsum("ij,j->i", matrix, unit_q) if ids.size < 4096 else matrix @ unit_q
        indexes = np.argsort(-sims)[:80]
        return {int(ids[index]): float(sims[index]) for index in indexes if sims[index] > 0}
    except (core_text.BackendUnavailable, IndexError, ValueError, TypeError, AttributeError):
        return {}


def select_evidence(candidates, *, top_k, budget, gate, preferred_id=None):
    def order(item):
        return item["chunk_id"] != preferred_id, -item["final"], item["chunk_id"]

    ranked = c1.conflict_order(sorted(candidates, key=order), {})
    picked, chosen, chars = [], set(), 0
    if not ranked:
        return picked
    floor = max(c.get("raw_final", c["final"]) for c in ranked) * 0.7
    for fallback, count in ((False, top_k), (True, min(top_k, MIN_RETURNED))):
        for item in ranked:
            if len(picked) >= count:
                break
            if (item["chunk_id"] in chosen
                    or (not fallback and item["chunk_id"] != preferred_id and item["final"] < floor)
                    or not gate(item, fallback=fallback)):
                continue
            tokens = item["tokens"]
            if budget and tokens + chars > budget:
                continue
            picked.append(item)
            chosen.add(item["chunk_id"])
            chars += tokens
    return c1.conflict_order(sorted(picked, key=order), {})


def effective_privacy(row):
    r = dict(row)
    return "private" if "private" in (r.get("privacy"),r.get("mem_privacy"),r.get("effective_privacy")) else r.get("privacy")


def effective_zone(row):
    r = dict(row)
    zone = r.get("zone")
    parent = r.get("mem_zone")
    if "private" in (zone, parent):
        return "private"
    if "work" in (zone, parent):
        return "work"
    if zone == "global":
        zone = parent or zone
    if zone == "global" and effective_privacy(r) == "private" and private_text(r.get("text") or ""):
        return "private"
    return zone


def exposure_fields(row):
    r = dict(row)
    source = r.get("source")
    mid = r.get("mem_id")
    if mid is None and source and "doc_id" in r and "id" in r:
        mid = "doc:" + source
    return dict(privacy=effective_privacy(r), zone=effective_zone(r), mem_id=mid, source=source)


def same_exposure(a, b, ctx, *, continuity=False):
    fields = exposure_fields(a)
    return (all(fields.values()) and fields == exposure_fields(b)
            and not excluded(fields["source"])
            and not (ctx.get("suppress_work") and fields["zone"] == "work")
            and (fields["privacy"] != "private" or ctx.get("allow_private") is True))


def turn_exposure_fields(row):
    r = dict(row)
    source = r.get("source")
    return dict(
        privacy=effective_privacy(r),
        zone=effective_zone(r),
        source_group=c1._source_group({"source": source}),
    )


def same_turn_exposure(a, b, ctx):
    fa = turn_exposure_fields(a)
    fb = turn_exposure_fields(b)
    sa = dict(a).get("source")
    sb = dict(b).get("source")
    return (
        all(fa.values())
        and fa == fb
        and not excluded(sa)
        and not excluded(sb)
        and not (ctx.get("suppress_work") and fa["zone"] == "work")
        and (fa["privacy"] != "private" or ctx.get("allow_private") is True)
    )


def adjacent_turns(conn, item, ctx):
    cid = item["chunk_id"] if "chunk_id" in item else item["id"]
    queries = (
        ("prev", "SELECT src_id FROM edges WHERE dst_id=? AND type='turn_next' AND src_id<>? ORDER BY weight DESC, src_id DESC LIMIT 2"),
        ("next", "SELECT dst_id FROM edges WHERE src_id=? AND type='turn_next' AND dst_id<>? ORDER BY weight DESC, dst_id ASC LIMIT 2"),
    )
    for role, edge_sql in queries:
        for (nid,) in conn.execute(edge_sql, (cid, cid)).fetchall():
            row = conn.execute(CHUNK_SELECT.format(ph="?"), (nid,)).fetchone()
            if (
                row is not None
                and same_turn_exposure(item, row, ctx)
                and not forgotten(conn, mem_id=row["mem_id"], source=row["source"], chunk_id=row["id"],
                                  body=core_text.norm_ws(row["text"]))
                and not security.contains_credential(row["text"], row["heading"], row["heading_full"],
                                                     row["mem_subject"], row["source"])
            ):
                yield role, row
                break


def adjacent(conn, item, ctx, *, continuity=False):
    mid = item["mem_id"] if type(item["mem_id"]) is int else None
    idx = item["chunk_index"]
    if not idx:
        return
    sql = CHUNK_SELECT.format(ph="""SELECT id FROM chunks WHERE source=? AND heading_full IS ?
        AND mem_id IS ? AND chunk_total=? AND chunk_index IN (?,?)""")
    root = item.get("parent_id") or item["chunk_id"]
    for row in conn.execute(sql, (item["source"],item["heading_full"],mid,item["chunk_total"],idx-1,idx+1)):
        if (row["parent_id"] or item.get("parent_id")) and (row["parent_id"] or row["id"])!=root:
            continue
        if (same_exposure(item,row,ctx,continuity=continuity)
                and not forgotten(conn,mem_id=mid,source=row["source"],chunk_id=row["id"],body=core_text.norm_ws(row["text"]))
                and not security.contains_credential(row["text"],row["heading_full"],row["mem_subject"])):
            yield row


@dataclass
class _SearchRoutes:
    ids: list
    lexical: dict
    vectors: dict
    graph: dict
    dates: dict
    links: dict
    vector_rank: dict
    lexical_rank: dict
    normalizer: float


def _gather_routes(conn, query, vectors, *, live, contextual_terms, deadline, now,
                   current_user_text, source_filter, section_filter, allow_private):
    _, ordinary = core_text.expand_query_with_aliases(query, enabled=True)
    aliases = list(dict.fromkeys((*core_text.contextual_expansions(query), *contextual_terms, *ordinary)))
    links, vector_rank, lexical_rank = {}, {}, {}
    if live:
        lexical = c1.lexical_scores(conn, query, aliases)
        links = c1.successors(conn, list(dict.fromkeys((*lexical, *vectors))), query)
        vector_rank = {cid: i for i, cid in enumerate(vectors, 1)}
        lexical_rank = {cid: i for i, cid in enumerate(lexical, 1)}
    else:
        lexical = core_db.fts_search(conn, query, top_k=90, aliases=aliases)
    graph = core_db.graph_search(conn, query, top_k=30) if not live and time.monotonic() < deadline else {}
    dates = (core_db.time_search(conn, query, top_k=30)
             if not live and (core_text.DATE_RE.search(query) or core_text.TIME_HINT_RE.search(query)) and time.monotonic() < deadline else {})
    ids = list(dict.fromkeys((*lexical, *vectors, *graph, *dates, *links)))
    if source_filter or section_filter:
        allowed = set(core_db._filtered_recall_ids(conn, source_filter, section_filter,
                                            allow_private=allow_private, exclude_skills=True))
        ids = [cid for cid in ids if cid in allowed]
    normalizer = max(1e-10 if live else 1 / 61, max(lexical.values(), default=1.0))
    return _SearchRoutes(ids, lexical, vectors, graph, dates, links, vector_rank, lexical_rank, normalizer)


def _fuse_candidate(row, fields, hits, *, live, terms, title_patterns, now):
    cid, raw = row["id"], row["text"]
    fts = hits.lexical.get(cid, 0) / hits.normalizer
    recency = core_text.recency_score(row["mtime"])
    salience = core_text.salience_of_chunk(row, core_text.source_kind_of(row["source"]))
    cos = hits.vectors.get(cid, 0.0)
    routes = [name for name, scores in (("fts", hits.lexical), ("vector", hits.vectors),
                                        ("graph", hits.graph), ("time", hits.dates)) if cid in scores]
    strength = retention_strength(row["retention_tier"], row["half_life_days"],
                                  row["last_reinforced_at"], now) if row["half_life_days"] else 1.0
    heading = row["heading_full"] or row["heading"] or ""
    leaf = core_text.normalize(heading.rsplit(" > ", 1)[-1])
    title_hits = sum(bool(pattern.search(leaf)) for pattern in title_patterns) if fts else 0
    if title_hits:
        routes.append("title")
    score = 0 if live else ((core_db.fuse(cos, fts, recency, salience) + 0.05 * ("graph" in routes) + 0.08 * ("time" in routes)
              + 0.043 * min(title_hits, 3)) * strength)
    observed_at = _first_timestamp(
        row["mem_observed_at"] if "mem_observed_at" in row.keys() else None,
        row["mem_created_at"] if "mem_created_at" in row.keys() else None,
        row["mtime"],
    )
    item = {"chunk_id": cid, **fields, "heading": row["heading"] or "",
            "heading_full": heading, "subject": row["mem_subject"] or heading, "text": raw,
            "tier": row["tier"], "kind": row["kind"],
            "retention_tier": row["retention_tier"], "write_actor": row["write_actor"],
            "status": row["status"], "mtime": row["mtime"], "observed_at": observed_at,
            "chunk_index": row["chunk_index"],
            "chunk_total": row["chunk_total"], "parent_id": row["parent_id"],
            "cos": cos, "raw_cos": None, "rr": None, "fts": fts, "recency": recency, "salience": salience,
            "base": score, "final": score, "strength": strength, "routes": routes,
            "matched_terms": [term for term in terms if term in raw or term in heading],
            "_actor": _extract_actor(row), "_raw_text": raw,
            "_memory_source_kind": row["memory_source_kind"]}
    if live:
        if row["mem_id"] is None and raw.strip() and not c1.shell(raw):
            section = heading.rsplit(" > ", 1)[-1].strip()
            squash = lambda s: re.sub(r"[\s*_\x60]", "", s)
            if section and len(section) <= 96 and squash(section) not in squash(raw):
                item["text"] = section + " " + raw.lstrip()
        item.update(vec_rank=hits.vector_rank.get(cid), fts_rank=hits.lexical_rank.get(cid), title=title_hits)
        if cid in hits.links:
            routes.append("supersedes")
    return item


def _gather_candidates(conn, query, hits, *, live, ctx, gate, now, deadline, precise, terms):
    candidates = []
    ids = hits.ids
    title_patterns = [core_text.literal_pattern(core_text.normalize(term)) for term in precise[:16]]
    for row in conn.execute(CHUNK_SELECT.format(ph=",".join("?" for _ in ids)), ids):
        fields = exposure_fields(row)
        if not all(fields.values()) or excluded(row["source"]) or (not ctx["allow_private"] and fields["privacy"] != "normal"):
            continue
        if ctx["suppress_work"] and fields["zone"] == "work":
            continue
        if forgotten(conn, mem_id=row["mem_id"], source=row["source"], chunk_id=row["id"], body=core_text.norm_ws(row["text"])):
            continue
        if row["memory_source_kind"] == "auto_joke" and row["expires_at"] is not None and now >= row["expires_at"]:
            continue
        raw = row["text"]
        if security.contains_credential(raw, row["heading"], row["heading_full"], row["mem_subject"], row["source"]):
            continue
        if time.monotonic() >= deadline and candidates:
            break
        item = _fuse_candidate(row, fields, hits, live=live, terms=terms,
                               title_patterns=title_patterns, now=now)
        if gate(item, pool=True):
            candidates.append(item)
    return candidates


def _stitch_fragments(conn, item, ctx):
    item["stitched_neighbor_ids"] = []
    if (item["chunk_total"] or 1) < 2 or not same_exposure(item, item, ctx):
        return
    for row in adjacent(conn, item, ctx):
        side = row["text"].strip()
        left = row["chunk_index"] < item["chunk_index"]
        if not side or len(side) > 64:
            continue
        a, b = (side, item["text"]) if left else (item["text"], side)
        if not c1.fragment_pair(a, b):
            continue
        item["stitched_neighbor_ids"].append(row["id"])
        if left:
            leaf = item["heading_full"].rsplit(" > ", 1)[-1].strip()
            prefix = leaf + " " if leaf and item["text"].startswith(leaf + " ") else ""
            item["text"] = prefix + side + " " + item["text"][len(prefix):]
        else:
            item["text"] += " " + side


def _rerank_safe(candidates, cue, *, level, purpose, reranker, model, deadline, cache_key, prewarm):
    limit, length = profile(level, purpose)
    for x in candidates:
        if x["kind"] == "correction" and any(c1.conflicts(x, y, {}) for y in candidates):
            x["conflicting_correction"] = True
            x["base"] += .08 * x["strength"]
            x["final"] = x["base"]
    pool = rerank_pool(candidates, limit=limit)
    if c1.audit.get():
        c1.audit.get()("full", pool)
    metadata = dict(rerank_model_used=None, rerank_fallback=None, rerank_ms=0.0, rerank_prep_ms=0.0)
    if reranker and model and pool and deadline - time.monotonic() >= 0.08:
        prep_start = time.monotonic()
        try:
            docs = [core_text.rerank_document(c, cue) for c in pool]
            score_start = time.monotonic()
            metadata["rerank_prep_ms"] = round((score_start - prep_start) * 1000, 2)
            try:
                response = score_documents(reranker, cue, docs, cache_key=cache_key, prewarm=prewarm,
                                           metadata=metadata, model=model, max_length=length, deadline=deadline - 0.02)
            finally:
                metadata["rerank_ms"] = round((time.monotonic() - score_start) * 1000, 2)
            for item, score in zip(pool, response["scores"]):
                item["rr"] = score
                item["final"] = (0.7 * score + 0.3 * item["base"]) * item["strength"]
            metadata["rerank_model_used"] = response["model_used"]
            metadata["rerank_fallback"] = response.get("fallback_reason")
        except TimeoutError:
            metadata["rerank_fallback"] = "rerank_timeout"
        except core_text.BackendUnavailable as exc:
            metadata["rerank_fallback"] = str(exc) or "rerank_unavailable"
    return pool, metadata


def _select_safe(candidates, pool, metadata, hits, *, query, terms, patterns, gate, level, top_k, budget):
    for item in candidates:
        raw = item["text"]
        item["text"], window = core_text.focus_window(raw, patterns)
        labels = re.findall(r"\[(?:假设|引用)\]", raw, re.I)
        if any(label not in item["text"] for label in labels):
            item["text"] = "".join(dict.fromkeys(labels)) + " " + item["text"]
        item["window"] = window
        item["tokens"] = core_text.est_tokens(len(item["text"]))
    if c1.audit.get():
        c1.audit.get()("focus", pool)
        c1.audit.get()("ranked", sorted(pool, key=lambda x: -x["final"]))
    candidates = [item for item in candidates if gate(item)]
    if level and not metadata["rerank_model_used"]:
        level = "L3" if level == "L3" else "L2"
        top_k = min(top_k, 2)
        top_vectors = set(list(hits.vectors)[:10])
        candidates = [item for item in candidates if degraded_admit(item, query, level, top_vectors, terms)]
    metadata["level"] = level
    return select_evidence(candidates, top_k=top_k, budget=budget, gate=gate, preferred_id=None)


def _shape_recall(conn, picked, metadata, *, query="", ctx, live, patterns, purpose, budget, deadline):
    level = metadata["level"]
    if metadata.get("prewarm_rerank_hit"):
        metadata["rerank_ms"] = 0.0
    q_actors = c1.queried_actors(query)
    allow_private = ctx.get("allow_private") is True
    for rank, item in enumerate(picked, 1):
        raw_text = item.pop("_raw_text", item["text"])
        actor = item.pop("_actor", None)
        mem_source_kind = item.pop("_memory_source_kind", None)
        item.pop("_digit_conflict", None)
        am = item.pop("actor_match", None)
        if am is None:
            am = c1.classify_actor(q_actors, actor, raw_text)
        actor_mismatch = bool(item.pop("actor_mismatch", am in c1.HARD_ACTOR_CONFLICTS))
        speaker = _format_speaker(actor, item.get("write_actor"),
                                  privacy=item.get("privacy"), allow_private=allow_private)
        provenance = _infer_provenance(raw_text, item.get("write_actor"), mem_source_kind)
        digit_conflict = _has_digit_conflict(
            query, (item.get("heading_full") or item.get("heading") or "") + "\n" + (item.get("text") or "")
        )
        raw_cos = item.get("raw_cos")
        if raw_cos is not None and not (isinstance(raw_cos, (int, float)) and math.isfinite(raw_cos)):
            raw_cos = None
        item.update(
            rank=rank,
            retrieval_rank=rank,
            id=f"chunk:{item['chunk_id']}",
            score=round(item["final"], 6),
            observed_at=item.get("observed_at"),
            speaker=speaker,
            provenance=provenance,
            parts={
                **{k: item[k] for k in ("cos", "rr", "fts", "recency", "salience")},
                "raw_cos": float(raw_cos) if raw_cos is not None else None,
                "digit_conflict": bool(digit_conflict),
                "actor_match": am,
                "actor_mismatch": actor_mismatch,
                "rr_evidence": item.get("rr_evidence"),
            },
            sibling_context=[],
        )
        if live:
            item["parts"].update(title=item["title"], level=level,
                                 literal=item.get("literal_track", False), c1=True)
    if live:
        if purpose != "active":
            return picked, metadata
        seen_ids = {item["chunk_id"] for item in picked}
        main_tokens = sum(item["tokens"] for item in picked)
        sibling_tokens = 0
        for item in picked:
            if deadline is not None and time.monotonic() + 0.008 > deadline:
                break
            previews = []
            for role, row in adjacent_turns(conn, item, ctx):
                if len(previews) >= 2:
                    break
                nid = row["id"]
                if nid in seen_ids:
                    continue
                norm = core_text.norm_ws(row["text"])
                if not norm:
                    continue
                snippet = norm[-160:] if role == "prev" else norm[:160]
                cost = core_text.est_tokens(len(snippet))
                if budget > 0 and main_tokens + sibling_tokens + cost > budget:
                    continue
                previews.append({
                    "chunk_id": nid,
                    "mem_id": row["mem_id"],
                    "role": role,
                    "speaker": _format_speaker(_extract_actor(row), row["write_actor"],
                                               privacy=effective_privacy(row), allow_private=allow_private),
                    "heading": row["heading"] or "",
                    "text": snippet,
                    "tokens": cost,
                    "source": row["source"],
                    "privacy": effective_privacy(row),
                    "zone": effective_zone(row),
                })
                seen_ids.add(nid)
                sibling_tokens += cost
            if previews:
                item["sibling_context"] = previews
        return picked, {**metadata, "sibling_tokens": sibling_tokens}

    def sibling_fields(item, sid):
        row = conn.execute(CHUNK_SELECT.format(ph="?"), (sid,)).fetchone()
        if (row and same_exposure(item, row, ctx)
                and not forgotten(conn, mem_id=row["mem_id"], source=row["source"], chunk_id=sid,
                                  body=core_text.norm_ws(row["text"]))
                and not security.contains_credential(row["text"], row["heading_full"], row["mem_subject"])):
            return exposure_fields(row)

    siblings = [item for item in picked if same_exposure(item, item, ctx)]
    if level in ("L2", "L3"):
        siblings = []
    core_db._append_post_siblings(conn, siblings, budget, sum(item["tokens"] for item in picked),
                            patterns=patterns, deadline=deadline, sibling_fields=sibling_fields)
    sibling_tokens = 0
    for item in siblings:
        permitted = []
        for sibling in item["sibling_context"]:
            if (same_exposure(item, sibling, ctx)
                    and sibling_fields(item, sibling["chunk_id"]) == exposure_fields(sibling)):
                permitted.append(sibling)
                sibling_tokens += sibling["tokens"]
        item["sibling_context"] = permitted
    return picked, {**metadata, "sibling_tokens": sibling_tokens}


def _algebraic_expand(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                      live, ctx, gate, now, deadline, precise, terms, source_filter, section_filter, allow_private):
    """Single-GEMM Rocchio PRF + damped orthogonal residual + factored 1-hop diffusion on resident RAW matrix."""
    seeds = []
    for item in candidates:
        cid = item["chunk_id"]
        vec = raw_vec_map.get(cid)
        rc = item.get("raw_cos")
        if vec is not None and rc is not None and math.isfinite(rc) and not c1.shell(item["text"]):
            seeds.append((float(rc), cid, vec))
    if not seeds:
        return
    seeds.sort(key=lambda t: (-t[0], t[1]))
    s0, _, v0 = seeds[0]
    s1 = seeds[1][0] if len(seeds) > 1 else 0.0
    cols = []
    prf_col = perp_col = None
    hub_start = hub_end = 0

    # 1. Rocchio PRF: 0.72*q + 0.28*S+ - 0.12*S-, tethered to q_prf·q >= 0.82
    pos_seeds = [(sc, v) for sc, _, v in seeds[:5] if sc >= 0.22]
    if pos_seeds:
        w_pos = np.asarray([max(0.05, sc) for sc, _ in pos_seeds], dtype=np.float32)
        s_plus = np.sum([w * v for w, (_, v) in zip(w_pos, pos_seeds)], axis=0)
        n_plus = float(np.linalg.norm(s_plus))
        if n_plus > 1e-6:
            s_plus /= n_plus
            v_prf = 0.72 * qv + 0.28 * s_plus
            if len(seeds) >= 8:
                neg_vecs = [v for sc, _, v in seeds[-5:] if sc < 0.22]
                if neg_vecs:
                    s_minus = np.mean(neg_vecs, axis=0)
                    n_minus = float(np.linalg.norm(s_minus))
                    if n_minus > 1e-6:
                        v_prf = v_prf - 0.12 * (s_minus / n_minus)
            n_prf = float(np.linalg.norm(v_prf))
            if n_prf > 1e-6:
                q_prf = v_prf / n_prf
                dot_q = float(q_prf @ qv)
                if dot_q < 0.82:
                    perp = q_prf - dot_q * qv
                    np_norm = float(np.linalg.norm(perp))
                    if np_norm > 1e-6:
                        tether = 0.825
                        q_prf = tether * qv + math.sqrt(1.0 - tether * tether) * (perp / np_norm)
                        q_prf = q_prf / float(np.linalg.norm(q_prf))
                    else:
                        q_prf = qv.copy()
                prf_col = len(cols)
                cols.append(q_prf.astype(np.float32, copy=False))

    # 2. Damped orthogonal residual: λ=0.75, 0.40<=c<=0.88, s_0>=0.30, s_1<=0.78
    if s0 >= 0.30 and s1 <= 0.78 and 0.40 <= s0 <= 0.88:
        v_perp = qv - 0.75 * s0 * v0
        n_perp = float(np.linalg.norm(v_perp))
        if n_perp > 1e-6:
            perp_col = len(cols)
            cols.append((v_perp / n_perp).astype(np.float32, copy=False))

    # 3. Factored 1-hop diffusion: sum p_i * max(0, s_i - 0.50)^2, s_0 >= 0.28
    hub_weights = None
    if s0 >= 0.28:
        hubs = [(sc, v) for sc, _, v in seeds[:6] if sc >= 0.28]
        if hubs:
            hub_start = len(cols)
            raw_w = np.asarray([max(0.05, sc - 0.20) for sc, _ in hubs], dtype=np.float32)
            hub_weights = raw_w / float(np.sum(raw_w))
            for _, hv in hubs:
                cols.append(hv.astype(np.float32, copy=False))
            hub_end = len(cols)

    if not cols:
        return
    # Single GEMM over resident RAW matrix.
    proj = np.stack(cols, axis=1)
    scores_mat = raw_mat @ proj

    def _top_ranks(vec_scores, min_val, k=24):
        n = vec_scores.size
        if n == 0 or k <= 0:
            return {}
        cand = np.argpartition(-vec_scores, k - 1)[:k] if n > k else np.arange(n)
        idx = sorted(
            (int(i) for i in cand if float(vec_scores[i]) > min_val),
            key=lambda i: (-float(vec_scores[i]), int(raw_ids[i])),
        )
        return {int(raw_ids[i]): r for r, i in enumerate(idx, 1)}

    prf_ranks = _top_ranks(scores_mat[:, prf_col], 0.25) if prf_col is not None else {}
    perp_ranks = _top_ranks(scores_mat[:, perp_col], 0.25) if perp_col is not None else {}
    diff_ranks = {}
    if hub_weights is not None and hub_end > hub_start:
        hub_sims = scores_mat[:, hub_start:hub_end]
        diff_scores = (np.maximum(0.0, hub_sims - 0.50) ** 2) @ hub_weights
        diff_ranks = _top_ranks(diff_scores, 0.0)

    seen_ids = {c["chunk_id"] for c in candidates}
    for c in candidates:
        cid = c["chunk_id"]
        if cid in prf_ranks:
            c["vec_prf_rank"] = prf_ranks[cid]
        if cid in perp_ranks:
            c["vec_perp_rank"] = perp_ranks[cid]
        if cid in diff_ranks:
            c["vec_diff_rank"] = diff_ranks[cid]

    pool_unseen = {}
    for rank_map in (prf_ranks, perp_ranks, diff_ranks):
        for cid, r in rank_map.items():
            if cid not in seen_ids:
                pool_unseen[cid] = min(pool_unseen.get(cid, 999), r)
    if not pool_unseen:
        return
    unseen_ids = [cid for cid, _ in sorted(pool_unseen.items(), key=lambda kv: (kv[1], kv[0]))]
    if source_filter or section_filter:
        allowed = set(core_db._filtered_recall_ids(conn, source_filter, section_filter,
                                                   allow_private=allow_private, exclude_skills=True))
        unseen_ids = [cid for cid in unseen_ids if cid in allowed]
    unseen_ids = unseen_ids[:36]
    if not unseen_ids:
        return
    exp_hits = _SearchRoutes(unseen_ids, {}, {}, {}, {}, {}, {}, {}, 1.0)
    extra = _gather_candidates(
        conn, query, exp_hits, live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms
    )
    for item in extra:
        cid = item["chunk_id"]
        pos = int(np.searchsorted(raw_ids, cid))
        if pos < raw_ids.size and int(raw_ids[pos]) == cid:
            vec = raw_mat[pos]
            raw_vec_map[cid] = vec
            if vec.shape == qv.shape:
                val = float(vec @ qv)
                if math.isfinite(val):
                    item["raw_cos"] = val
                    item["cos"] = max(0.0, val)
                    if "vector" not in item["routes"]:
                        item["routes"].append("vector")
        if cid in prf_ranks:
            item["vec_prf_rank"] = prf_ranks[cid]
        if cid in perp_ranks:
            item["vec_perp_rank"] = perp_ranks[cid]
        if cid in diff_ranks:
            item["vec_diff_rank"] = diff_ranks[cid]
        candidates.append(item)


def recall(conn, query, *, purpose, top_k, budget, deadline, now, context, allow_private,
           embedder=None, reranker=None, model=None, source_filter="", section_filter="",
           focused_query="", query_terms=(), contextual_terms=(), current_terms=(), context_anchors=(),
           suppress_work=False, current_user_text="", level=None,
           retrieval_profile="v2_safe", count_gray=False,
           use_prewarm=True, prewarm=None, no_trace=False, shielded=False, **_ignored):
    if retrieval_profile not in c1.PROFILES:
        raise ValueError("invalid retrieval_profile")
    live = retrieval_profile != "v2_safe"
    if level == "L3":
        embedder = reranker = None
    elif level == "L2":
        reranker = None
    if not query or security.contains_credential(query, focused_query, source_filter, section_filter):
        return [], {"embed_ms": 0.0, "embed_fallback": None, "rerank_prep_ms": 0.0}
    active_lookup = purpose == "active" and allow_private is True and level in ("L0", "L1")
    ctx = dict(context, allow_private=allow_private, suppress_work=suppress_work)

    def gate(item, **kwargs):
        return evidence_allowed(item, query=query, active_lookup=active_lookup, **ctx, **kwargs)

    cache_key = None
    if use_prewarm and prewarm is None and (embedder or reranker):
        cache_key = prewarm_key(conn, query, retrieval_profile)
    rank_key = cache_key if not focused_query or focused_query == query else None
    embed_meta = {}
    qv_box = []
    embed_mode = route_embed_mode(query, purpose)
    probes = ()
    if (
        live
        and purpose == "active"
        and embedder is not None
        and not no_trace
        and not shielded
        and ctx.get("zone") != "private"
        and not ctx.get("private_mode")
        and not ctx.get("no_trace")
        and not security.contains_credential(query)
    ):
        probes = _contrastive_probes(query)
    vectors = vector_scores(conn, query, embedder, deadline, deadline - time.monotonic(), retrieval_profile,
                            purpose=purpose, embed_mode=embed_mode, probes=probes,
                            cache_key=cache_key, prewarm=prewarm, metadata=embed_meta,
                            query_vec_out=qv_box)
    hits = _gather_routes(conn, query, vectors, live=live, contextual_terms=contextual_terms, deadline=deadline,
                          now=now, current_user_text=current_user_text,
                          source_filter=source_filter, section_filter=section_filter, allow_private=allow_private)
    if not hits.ids:
        return [], {**embed_meta, "rerank_prep_ms": 0.0}
    precise = core_text.query_terms(query)[0]
    terms = set(precise) | set(query_terms)
    candidates = _gather_candidates(
        conn, query, hits, live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms)

    raw_vec_map = {}
    qv = qv_box[0] if qv_box else None
    raw_ids = raw_mat = None
    if candidates and (vectors or qv is not None):
        try:
            raw_ids, raw_mat = shadow.ram_block(conn, shadow.RAW)
        except Exception:
            raw_ids, raw_mat = None, None
        if raw_ids is not None and raw_ids.size and raw_mat.ndim == 2:
            for item in candidates:
                cid = item["chunk_id"]
                pos = int(np.searchsorted(raw_ids, cid))
                if pos < raw_ids.size and int(raw_ids[pos]) == cid:
                    vec = raw_mat[pos]
                    if live:
                        raw_vec_map[cid] = vec
                    if qv is not None and vec.shape == qv.shape:
                        val = float(vec @ qv)
                        if math.isfinite(val):
                            item["raw_cos"] = val

    if (
        live
        and purpose == "active"
        and level in ("L0", "L1")
        and qv is not None
        and candidates
        and raw_ids is not None
        and raw_ids.size >= 2
        and raw_mat is not None
        and raw_mat.ndim == 2
        and raw_mat.shape[1] == qv.shape[0]
        and deadline - time.monotonic() > 0.08
    ):
        _algebraic_expand(
            conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
            live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
            source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
        )

    cue = (focused_query or query)[:220]
    if live:
        patterns = core_text.window_patterns(anchors=(*context_anchors, *c1.literals(query)), current_terms=current_terms,
                                     query_terms=query_terms or precise)
        picked, metadata = c1.rerank(
            candidates, query=query, cue=cue, purpose=purpose, patterns=patterns, level=level,
            reranker=reranker, model=model, deadline=deadline, gate=gate, successors=hits.links,
            preferred=None, terms=terms, top_k=top_k,
            budget=budget, stitch=lambda item: _stitch_fragments(conn, item, ctx), count_gray=count_gray,
            cache_key=rank_key, prewarm=prewarm, raw_vec_map=raw_vec_map, now=now)
    else:
        pool, metadata = _rerank_safe(candidates, cue, level=level, purpose=purpose, reranker=reranker,
                                      model=model, deadline=deadline, cache_key=rank_key, prewarm=prewarm)
        patterns = core_text.window_patterns(anchors=context_anchors, current_terms=current_terms,
                                     query_terms=query_terms or core_text.query_terms(focused_query or query)[0] or [query])
        picked = _select_safe(candidates, pool, metadata, hits, query=query, terms=terms, patterns=patterns,
                              gate=gate, level=level, top_k=top_k, budget=budget)
    metadata.update(embed_meta)
    return _shape_recall(conn, picked, metadata, query=query, ctx=ctx, live=live, patterns=patterns, purpose=purpose,
                         budget=budget, deadline=deadline)
