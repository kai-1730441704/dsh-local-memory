"""Model adapters, vector scoring and process-local retrieval caches."""
import hashlib
import http.client
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import retrieval_index as shadow
from .c1_query import route_embed_mode
from .core import db as core_db, security, text as core_text
from .model_supervisor import BACKEND
from .privacy_guard import epoch
from .sandbox_guard import allowed_path, cache_dir, check_connection

_UNSET = object()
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


def _retrieval():
    # Standalone model users may not have imported the facade.
    return sys.modules.get(f"{__package__}.retrieval") or sys.modules[__name__]


def score_documents(reranker, cue, docs, *, cache_key, prewarm, metadata, **options):
    # Hash the exact model-facing chunk, including its title and any focused passage.
    # Recheck at scoring time in case a purge or expiry occurred during candidate fetch.
    instruct_mode = options.get("instruct_mode")
    entry = (
        _retrieval().get_prewarm_entry(cache_key, max_length=options["max_length"], instruct_mode=instruct_mode)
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
        block = _retrieval().read_or_build_vectors(conn, backend, destination, generation, revision)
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
    vecs = _retrieval()._embed_queries(embedder, [query], deadline, remaining_budget, purpose, metadata, task_mode=task_mode)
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
        entry = _retrieval().get_prewarm_entry(cache_key, embed_mode=eff_mode) if cache_key else None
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
            raw_vecs = _retrieval()._embed_queries(embedder, batch, deadline, now_budget, purpose, metadata, task_mode=eff_mode)
            if probes and not raw_vecs:
                rem = deadline - time.monotonic()
                if rem >= (0.36 if purpose == "auto" else 0.12):
                    first_ms = metadata.get("embed_ms", 0.0)
                    metadata["embed_fallback"] = None
                    raw_vecs = _retrieval()._embed_queries(embedder, [query], deadline, rem, purpose, metadata, task_mode=eff_mode)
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
        backend = _retrieval().vector_backend(embedder, retrieval_profile)
        if prewarm is not None and backend not in shadow.BACKENDS:
            # The legacy vector cache builds an on-disk sidecar on its first lookup.
            ids, matrix = core_db._load_vector_block(conn, backend, refresh=True)
        else:
            ids, matrix = _retrieval().vector_block(conn, backend)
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
