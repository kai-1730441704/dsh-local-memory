"""Sandbox lexical, graph, temporal and vector retrieval."""
import hashlib
import http.client
import math
import os
import re
import tempfile
import threading
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from quantities import quantities as extract_quantities

# Retain the original module's imports for callers using this facade.
from . import c1, database_core, retrieval_candidates, retrieval_expand, retrieval_models
from . import retrieval_index as shadow
from ._contracts import markers_py
from .c1_query import (
    HARD_ACTOR_CONFLICTS,
    MULTI_CUE_RE,
    _EN_ACTOR_STOP,
    _PARTIAL_ROUTE_RE,
    _ZH_ACTOR_STOP,
    _contrastive_probes,
    classify_actor,
    queried_actors,
    route_embed_mode,
)
from .core import db as core_db, security, text as core_text
from .dynamics_engine import retention_strength
from .model_supervisor import BACKEND
from .policy import excluded, private_text
from .privacy_guard import epoch, forgotten
from .retrieval_candidates import _SearchRoutes, _shape_recall, adjacent, adjacent_turns
from .retrieval_exposure import (
    CHUNK_SELECT, EARLY_TIERS, POOL_LIMIT, _ASCII_NUM_RE, _ASCII_TRAILING_ZERO_VER_RE,
    _ASCII_VER_RE, _BODY_ACTOR_EN, _BODY_ACTOR_ZH, _FORBIDDEN_SPEAKER_VALUES,
    _HEAD_ACTOR_EN, _NON_ACTOR_LABELS, _WRITE_ACTOR_MAP, _extract_actor,
    _first_timestamp, _format_speaker, _has_digit_conflict, _infer_provenance,
    _parse_timestamp, _valid_actor_label, degraded_admit, effective_privacy, effective_zone,
    evidence_allowed, exposure_fields, literal_hit, profile, rerank_pool, same_exposure,
    same_turn_exposure, turn_exposure_fields,
)
from .retrieval_models import (
    LoopbackEmbeddings, LlamaServerEmbeddings, SupervisedReranker, _PREWARM_CACHE,
    _PREWARM_LOCK, _QUERY_INSTRUCTS, _UNSET, _VECTOR_CACHE, _VECTOR_CACHE_LOCK,
    _cache_identity, _digest, _embed_queries, _embed_query, _expire_idle, _expire_prewarm,
    _schedule_expiry, clear_prewarm_cache, get_prewarm_entry, has_prewarm_entries,
    prewarm_key, prewarm_revision, put_prewarm_entry, read_or_build_vectors,
    score_documents, vector_backend, vector_block, vector_scores,
)
from .sandbox_guard import allowed_path, cache_dir, check_connection

MIN_RETURNED = 1


def __getattr__(name):
    # The cache containers are shared directly, but these names are rebound on updates.
    if name in ("_PREWARM_REVISION", "_PREWARM_TIMER", "_PREWARM_RANK_WIDTH",
                "_PREWARM_RANK_MODE", "_PREWARM_EMBED_MODE"):
        return getattr(retrieval_models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Bind the facade helpers at call time so the lower layers need no import of c1.
def _gather_routes(conn, query, vectors, *, live, contextual_terms, deadline, now,
                   current_user_text, source_filter, section_filter, allow_private):
    return retrieval_candidates._gather_routes(
        conn, query, vectors, live=live, contextual_terms=contextual_terms, deadline=deadline,
        now=now, current_user_text=current_user_text, source_filter=source_filter,
        section_filter=section_filter, allow_private=allow_private,
        lexical_scores=c1.lexical_scores, successors=c1.successors,
    )


def _fuse_candidate(row, fields, hits, *, live, terms, title_patterns, now):
    return retrieval_candidates._fuse_candidate(
        row, fields, hits, live=live, terms=terms, title_patterns=title_patterns, now=now, shell=c1.shell,
    )


def _gather_candidates(conn, query, hits, *, live, ctx, gate, now, deadline, precise, terms):
    return retrieval_candidates._gather_candidates(
        conn, query, hits, live=live, ctx=ctx, gate=gate, now=now, deadline=deadline,
        precise=precise, terms=terms, fuse_candidate=_fuse_candidate,
    )


def _stitch_fragments(conn, item, ctx):
    return retrieval_candidates._stitch_fragments(
        conn, item, ctx, adjacent=adjacent, fragment_pair=c1.fragment_pair,
    )


def _algebraic_expand(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                      live, ctx, gate, now, deadline, precise, terms, source_filter, section_filter, allow_private,
                      embedder=None, purpose="active", actor_filter=""):
    return retrieval_expand._algebraic_expand(
        conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
        live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
        source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
        shell=c1.shell, gather_candidates=_gather_candidates,
        embedder=embedder, purpose=purpose, actor_filter=actor_filter,
    )


def _bridge_expand(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                   live, ctx, gate, now, deadline, precise, terms, source_filter, section_filter, allow_private,
                   actor_filter=""):
    return retrieval_expand._bridge_expand(
        conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
        live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
        source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
        shell=c1.shell, gather_candidates=_gather_candidates, actor_filter=actor_filter,
    )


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


def _select_safe(candidates, pool, metadata, hits, *, query, terms, patterns, gate, level, top_k, budget,
                 purpose="auto", offset=0):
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
    eff_offset = offset if (purpose == "active" and isinstance(offset, int) and not isinstance(offset, bool) and offset > 0) else 0
    if purpose == "active":
        all_picked = select_evidence(
            candidates,
            top_k=min(32, eff_offset + top_k + 1),
            budget=budget * max(1, math.ceil((eff_offset + top_k + 1) / max(1, top_k))) if (eff_offset and budget) else budget,
            gate=gate,
            preferred_id=None,
        )
        if eff_offset > 0:
            page_slice = all_picked[eff_offset : eff_offset + top_k]
            page, used = [], 0
            last_kept_idx = None
            for rel_i, it in enumerate(page_slice):
                if budget and used + it["tokens"] > budget:
                    continue
                used += it["tokens"]
                page.append(it)
                last_kept_idx = eff_offset + rel_i
            next_pos = (last_kept_idx + 1) if last_kept_idx is not None else (eff_offset + len(page_slice))
            has_more = bool(next_pos > eff_offset and next_pos <= 24 and len(all_picked) > next_pos)
            metadata["has_more"] = has_more
            metadata["next_offset"] = next_pos if has_more else None
            return page
        picked = select_evidence(candidates, top_k=top_k, budget=budget, gate=gate, preferred_id=None)
        if len(picked) > 0 and len(picked) <= 24 and len(all_picked) > len(picked):
            metadata["has_more"] = True
            metadata["next_offset"] = len(picked)
        return picked
    return select_evidence(candidates, top_k=top_k, budget=budget, gate=gate, preferred_id=None)


def recall(conn, query, *, purpose, top_k, budget, deadline, now, context, allow_private,
           embedder=None, reranker=None, model=None, source_filter="", section_filter="",
           actor_filter="", offset=0,
           focused_query="", query_terms=(), contextual_terms=(), current_terms=(), context_anchors=(),
           suppress_work=False, current_user_text="", level=None,
           retrieval_profile="v2_safe", count_gray=False,
           use_prewarm=True, prewarm=None, no_trace=False, shielded=False, **_ignored):
    if retrieval_profile not in c1.PROFILES:
        raise ValueError("invalid retrieval_profile")
    eff_actor = actor_filter.strip() if (purpose == "active" and isinstance(actor_filter, str)) else ""
    eff_offset = 0
    if purpose == "active":
        if isinstance(offset, bool) or not isinstance(offset, int) or not (0 <= offset <= 24):
            raise ValueError("invalid offset")
        eff_offset = offset
    if eff_actor and (len(eff_actor) > 48 or "\x00" in eff_actor):
        raise ValueError("invalid actor_filter")
    live = retrieval_profile != "v2_safe"
    if level == "L3":
        embedder = reranker = None
    elif level == "L2":
        reranker = None
    if not query or security.contains_credential(query, focused_query, source_filter, section_filter, eff_actor):
        return [], {"embed_ms": 0.0, "embed_fallback": None, "rerank_prep_ms": 0.0}
    active_lookup = purpose == "active" and allow_private is True and level in ("L0", "L1")
    ctx = dict(context, allow_private=allow_private, suppress_work=suppress_work)

    def gate(item, **kwargs):
        return evidence_allowed(item, query=query, active_lookup=active_lookup, **ctx, **kwargs)

    cache_key = None
    if use_prewarm and prewarm is None and (embedder or reranker):
        cache_key = prewarm_key(conn, query, retrieval_profile)
    rank_key = cache_key if (not focused_query or focused_query == query) and not eff_actor and eff_offset == 0 else None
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
        empty_meta = {**embed_meta, "rerank_prep_ms": 0.0}
        if purpose == "active" and eff_offset > 0:
            empty_meta["has_more"] = False
            empty_meta["next_offset"] = None
        return [], empty_meta
    precise = core_text.query_terms(query)[0]
    terms = set(precise) | set(query_terms)
    candidates = _gather_candidates(
        conn, query, hits, live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms)

    raw_vec_map = {}
    qv = qv_box[0] if qv_box else None
    raw_ids = raw_mat = None
    if candidates and (vectors or qv is not None):
        raw_ids, raw_mat = retrieval_expand.hydrate_raw_candidates(conn, candidates, qv, raw_vec_map, live=live)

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
            embedder=embedder, purpose=purpose, actor_filter=eff_actor,
        )

    if (
        live
        and purpose == "active"
        and level in ("L0", "L1")
        and candidates
        and deadline - time.monotonic() > 0.15
        and (MULTI_CUE_RE.search(query) or _PARTIAL_ROUTE_RE.search(query))
    ):
        _bridge_expand(
            conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
            live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
            source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
            actor_filter=eff_actor,
        )

    if purpose == "active" and eff_actor:
        candidates = [
            c for c in candidates
            if classify_actor(
                [eff_actor],
                c.get("_actor") if "_actor" in c else c.get("actor"),
                c.get("_raw_text") or c["text"],
            ) in ("match_speaker", "match_3p_mention")
        ]

    cue = (focused_query or query)[:220]
    if live:
        patterns = core_text.window_patterns(anchors=(*context_anchors, *c1.literals(query)), current_terms=current_terms,
                                     query_terms=query_terms or precise)
        picked, metadata = c1.rerank(
            candidates, query=query, cue=cue, purpose=purpose, patterns=patterns, level=level,
            reranker=reranker, model=model, deadline=deadline, gate=gate, successors=hits.links,
            preferred=None, terms=terms, top_k=top_k,
            budget=budget, stitch=lambda item: _stitch_fragments(conn, item, ctx), count_gray=count_gray,
            cache_key=rank_key, prewarm=prewarm, raw_vec_map=raw_vec_map, now=now,
            actor_filter=eff_actor, offset=eff_offset)
    else:
        pool, metadata = _rerank_safe(candidates, cue, level=level, purpose=purpose, reranker=reranker,
                                      model=model, deadline=deadline, cache_key=rank_key, prewarm=prewarm)
        patterns = core_text.window_patterns(anchors=context_anchors, current_terms=current_terms,
                                     query_terms=query_terms or core_text.query_terms(focused_query or query)[0] or [query])
        picked = _select_safe(candidates, pool, metadata, hits, query=query, terms=terms, patterns=patterns,
                              gate=gate, level=level, top_k=top_k, budget=budget, purpose=purpose, offset=eff_offset)
    metadata.update(embed_meta)
    return _shape_recall(conn, picked, metadata, query=query, ctx=ctx, live=live, patterns=patterns, purpose=purpose,
                         budget=budget, deadline=deadline)
