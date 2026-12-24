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
from pathlib import Path

import numpy as np

from .model_supervisor import BACKEND
from . import retrieval_index as shadow, c1
from .dynamics_engine import retention_strength
from .core import db as core_db, security, text as core_text
from .privacy_guard import epoch, forgotten
from .policy import excluded, private_text
from .sandbox_guard import allowed_path, cache_dir, check_connection

MIN_RETURNED = 1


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
    global _PREWARM_REVISION, _PREWARM_TIMER
    with _PREWARM_LOCK:
        _PREWARM_REVISION += 1  # Also invalidate speculative inference still in flight.
        _PREWARM_CACHE.clear()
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


def get_prewarm_entry(key, *, max_length=None):
    key = _cache_identity(key)
    with _PREWARM_LOCK:
        _expire_prewarm(time.monotonic())
        entry = _PREWARM_CACHE.get(key)
        if entry is not None:
            vector = entry["query_embedding"]
            compatible = max_length is None or max_length == _PREWARM_RANK_WIDTH
            return dict(expires_at=entry["expires_at"], query_embedding=vector.copy() if vector is not None else None,
                        rerank_scores=entry["rerank_scores"].copy() if compatible else {})


def put_prewarm_entry(key, query_embedding, rerank_scores, *, revision=None, max_length=384):
    global _PREWARM_RANK_WIDTH
    key = _cache_identity(key)
    if any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in rerank_scores):
        raise ValueError("prewarm requires text digests")
    vector = list(map(float, query_embedding)) if query_embedding is not None else None
    scores = {digest: float(score) for digest, score in rerank_scores.items()}
    with _PREWARM_LOCK:
        if revision is not None and revision != _PREWARM_REVISION:
            return False
        now = time.monotonic()
        _expire_prewarm(now)
        _PREWARM_CACHE.pop(key, None)
        # All automatic prewarms share a model. If its input limit changes,
        # keep the vectors but discard scores from differently truncated chunks.
        if scores and max_length != _PREWARM_RANK_WIDTH:
            for entry in _PREWARM_CACHE.values():
                entry["rerank_scores"].clear()
            _PREWARM_RANK_WIDTH = max_length
        _PREWARM_CACHE[key] = dict(expires_at=now + 10.0, query_embedding=vector, rerank_scores=scores)
        while len(_PREWARM_CACHE) > 2:
            _PREWARM_CACHE.popitem(last=False)
        _schedule_expiry(now)
        return True


def score_documents(reranker, cue, docs, *, cache_key, prewarm, metadata, **options):
    # Hash the exact model-facing chunk, including its title and any focused passage.
    # Recheck at scoring time in case a purge or expiry occurred during candidate fetch.
    entry = get_prewarm_entry(cache_key, max_length=options["max_length"]) if cache_key else None
    if entry and entry["rerank_scores"]:
        scores = entry["rerank_scores"]
        digests = [_digest(doc) for doc in docs]
        if all(digest in scores for digest in digests):
            metadata["prewarm_rerank_hit"] = True
            return {"scores": [scores[digest] for digest in digests], "model_used": options["model"]}
    if prewarm is not None and prewarm["revision"] != prewarm_revision():
        raise core_text.BackendUnavailable("revoked")
    response = reranker.rerank(cue, docs, **options)
    if prewarm is not None and not response.get("fallback_reason") and response["model_used"] == options["model"]:
        scores = response["scores"]
        if len(scores) == len(docs) and all(0 <= score <= 1 for score in scores):
            prewarm["max_length"] = options["max_length"]
            prewarm["rerank_scores"] = {_digest(doc): float(score) for doc, score in zip(docs, scores)}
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

    def embed(self, texts, *, kind="document", deadline=None, timeout=None, **kwargs):
        if not texts:
            return []
        if security.contains_credential(*texts):
            raise core_text.BackendUnavailable("credential_query")
        try:
            remaining = timeout if timeout is not None else self.timeout
            if deadline is not None:
                remaining = min(remaining, deadline-time.monotonic())
            values = self.supervisor.endpoint("embed").embeddings(texts, remaining)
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

    def rerank(self, query, docs, *, model="0.6b", max_length=384, deadline=None, centers=None):
        if security.contains_credential(query, *docs):
            raise core_text.BackendUnavailable("credential_query")
        try:
            remaining = self.timeout if deadline is None else min(self.timeout, deadline-time.monotonic())
            response = self.supervisor.endpoint("rerank").request("/rerank", dict(
                query=query, docs=docs, max_length=max_length, model="0.6b", temp=2.5,centers=centers), remaining)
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


def _embed_query(embedder, query, deadline, remaining_budget, purpose, metadata):
    # Leave room for lexical search, passage preparation and the reranker.
    embed_budget = min(0.12, max(0.0, remaining_budget - 0.24)) if purpose == "auto" else 0.25
    if not embed_budget:
        return None
    start = time.monotonic()
    try:
        try:
            return embedder.embed([query], kind="query", deadline=deadline, timeout=embed_budget)[0]
        except TypeError as exc:
            # Older injected clients only understand the absolute deadline.
            if "unexpected keyword argument 'timeout'" not in str(exc):
                raise
            return embedder.embed([query], kind="query", deadline=min(deadline, start + embed_budget))[0]
    except TimeoutError:
        metadata["embed_fallback"] = "embed_timeout"
    except (OSError, core_text.BackendUnavailable) as exc:
        metadata["embed_fallback"] = "embed_timeout" if str(exc) == "embed_timeout" else "embed_unavailable"
    finally:
        metadata["embed_ms"] = round((time.monotonic() - start) * 1000, 2)
    return None


def vector_scores(conn, query, embedder, deadline, now_budget, retrieval_profile="v2_safe", *,
                  purpose="auto", cache_key=None, prewarm=None, metadata=None):
    if metadata is None:
        metadata = {}
    metadata.update(embed_ms=0.0, embed_fallback=None)
    if retrieval_profile != "v2_safe" and getattr(embedder, "name", None) != shadow.CTX:
        return {}
    if embedder is None:
        return {}
    try:
        entry = get_prewarm_entry(cache_key) if cache_key else None
        if prewarm is not None:
            embedding = prewarm["query_embedding"]
        elif entry and entry["query_embedding"]:
            embedding = entry["query_embedding"]
            metadata["prewarm_embed_hit"] = True
        elif now_budget >= 0.12:
            embedding = _embed_query(embedder, query, deadline, now_budget, purpose, metadata)
        else:
            return {}
        if embedding is None:
            return {}
        vector = np.asarray(embedding, dtype=np.float32)
        backend = vector_backend(embedder, retrieval_profile)
        if prewarm is not None and backend not in shadow.BACKENDS:
            # The legacy vector cache builds an on-disk sidecar on its first lookup.
            ids, matrix = core_db._load_vector_block(conn, backend, refresh=True)
        else:
            ids, matrix = vector_block(conn, backend)
        norm = np.linalg.norm(vector)
        if not ids.size or not norm or matrix.shape[1:] != vector.shape:
            return {}
        sims = np.einsum("ij,j->i",matrix,vector/norm) if ids.size<4096 else matrix @ (vector / norm)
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
    item = {"chunk_id": cid, **fields, "heading": row["heading"] or "",
            "heading_full": heading, "subject": row["mem_subject"] or heading, "text": raw,
            "tier": row["tier"], "kind": row["kind"],
            "retention_tier": row["retention_tier"], "write_actor": row["write_actor"],
            "status": row["status"], "mtime": row["mtime"], "chunk_index": row["chunk_index"],
            "chunk_total": row["chunk_total"], "parent_id": row["parent_id"],
            "cos": cos, "rr": None, "fts": fts, "recency": recency, "salience": salience,
            "base": score, "final": score, "strength": strength, "routes": routes,
            "matched_terms": [term for term in terms if term in raw or term in heading]}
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


def _shape_recall(conn, picked, metadata, *, ctx, live, patterns, purpose, budget, deadline):
    level = metadata["level"]
    if metadata.get("prewarm_rerank_hit"):
        metadata["rerank_ms"] = 0.0
    for rank, item in enumerate(picked, 1):
        item.update(rank=rank, retrieval_rank=rank, id=f"chunk:{item['chunk_id']}", score=round(item["final"], 6),
                    parts={k: item[k] for k in ("cos", "rr", "fts", "recency", "salience")},
                    sibling_context=[])
        if live:
            item["parts"].update(title=item["title"], rr_evidence=item.get("rr_evidence"), level=level,
                                 literal=item.get("literal_track", False), c1=True)
    if live:
        return picked, metadata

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


def recall(conn, query, *, purpose, top_k, budget, deadline, now, context, allow_private,
           embedder=None, reranker=None, model=None, source_filter="", section_filter="",
           focused_query="", query_terms=(), contextual_terms=(), current_terms=(), context_anchors=(),
           suppress_work=False, current_user_text="", level=None,
           retrieval_profile="v2_safe", count_gray=False,
           use_prewarm=True, prewarm=None, **_ignored):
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
    vectors = vector_scores(conn, query, embedder, deadline, deadline - time.monotonic(), retrieval_profile,
                            purpose=purpose, cache_key=cache_key, prewarm=prewarm, metadata=embed_meta)
    hits = _gather_routes(conn, query, vectors, live=live, contextual_terms=contextual_terms, deadline=deadline,
                          now=now, current_user_text=current_user_text,
                          source_filter=source_filter, section_filter=section_filter, allow_private=allow_private)
    if not hits.ids:
        return [], {**embed_meta, "rerank_prep_ms": 0.0}
    precise = core_text.query_terms(query)[0]
    terms = set(precise) | set(query_terms)
    candidates = _gather_candidates(
        conn, query, hits, live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms)

    cue = (focused_query or query)[:220]
    if live:
        patterns = core_text.window_patterns(anchors=(*context_anchors, *c1.literals(query)), current_terms=current_terms,
                                     query_terms=query_terms or precise)
        picked, metadata = c1.rerank(
            candidates, query=query, cue=cue, purpose=purpose, patterns=patterns, level=level,
            reranker=reranker, model=model, deadline=deadline, gate=gate, successors=hits.links,
            preferred=None, terms=terms, top_k=top_k,
            budget=budget, stitch=lambda item: _stitch_fragments(conn, item, ctx), count_gray=count_gray,
            cache_key=rank_key, prewarm=prewarm)
    else:
        pool, metadata = _rerank_safe(candidates, cue, level=level, purpose=purpose, reranker=reranker,
                                      model=model, deadline=deadline, cache_key=rank_key, prewarm=prewarm)
        patterns = core_text.window_patterns(anchors=context_anchors, current_terms=current_terms,
                                     query_terms=query_terms or core_text.query_terms(focused_query or query)[0] or [query])
        picked = _select_safe(candidates, pool, metadata, hits, query=query, terms=terms, patterns=patterns,
                              gate=gate, level=level, top_k=top_k, budget=budget)
    metadata.update(embed_meta)
    return _shape_recall(conn, picked, metadata, ctx=ctx, live=live, patterns=patterns, purpose=purpose,
                         budget=budget, deadline=deadline)
