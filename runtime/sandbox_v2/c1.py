"""C1 two-route ranking. Inputs have already passed row visibility checks."""
import json
import math
import re
import sys
import time
from contextvars import ContextVar
from pathlib import Path

import numpy as np

from . import bitemporal, retrieval_exposure, retrieval_models
from . import retrieval_index as shadow
from ._contracts import markers_py
from .c1_gate import _score_to_margin, adjudicate_and_gate
from .c1_passage import (
    QUOTED, _CAPTION_RE, _EN_ABBREV_RE, _INSTRUCT_TEXTS, _PAREN_HEADER_RE,
    _extract_day, _last_caption, _ref_for_anchor, _split_clauses, _trim_caption,
    build_rerank_docs, dense_span, focus, fragment_pair, literal_hit, literals, passage, shell,
)
from .c1_query import (
    HARD_ACTOR_CONFLICTS,
    MULTI_CUE_RE,
    STOP,
    TOKEN,
    _EN_ACTOR_STOP,
    _INFER_ROUTE_RE,
    _PARTIAL_ROUTE_RE,
    _TEMPORAL_ROUTE_RE,
    _ZH_ACTOR_STOP,
    _actor_mention_re,
    _contrastive_probes,
    _has_raw_actor_mention,
    _predicate_coverage,
    _speaker_prefix_re,
    _strip_speaker_prefix,
    _strip_vocatives,
    _valid_en_actor,
    classify_actor,
    queried_actors,
    route_embed_mode,
    route_instruct,
)
from .c1_select import (
    _alg_score, _aspect_gain, _build_query_aspects, _grams_jaccard, _max_vec_sim,
    _norm_heading, _session_key, _session_penalty, _sig_from_sess, _source_day_sig,
    _source_group, _text_bigrams, bigram_jaccard, choose, conflict_order, conflicts,
    fuse, select_final,
)
from .core import text as core_text
from .policy_tuning import owner_datetime
from .retrieval_candidates import lexical_scores, successors

EN_STOP = shadow.EN_STOP
FILLER = shadow.FILLER
search_clean_fts = shadow.search_clean_fts
PROFILES = ("v2_safe", "c1_shadow", "c1_live")
# Only local test code can attach an observer, never via RPC.
audit = ContextVar("c1_audit", default=None)
weight = ContextVar("c1_weight", default=.80)


def rerank(candidates, *, query, cue, purpose, patterns, level, reranker, model,
           deadline, gate, successors, preferred, terms, top_k, budget, stitch, count_gray,
           cache_key=None, prewarm=None, raw_vec_map=None, now=None, actor_filter="", offset=0):
    eff_actor = actor_filter.strip() if (purpose == "active" and isinstance(actor_filter, str)) else ""
    eff_offset = offset if (purpose == "active" and isinstance(offset, int) and not isinstance(offset, bool) and offset > 0) else 0
    if eff_actor:
        candidates = [
            x for x in candidates
            if classify_actor(
                [eff_actor],
                x.get("_actor") if "_actor" in x else x.get("actor"),
                x.get("_raw_text") or x["text"],
            ) in ("match_speaker", "match_3p_mention")
        ]
    size, width = (16, 448) if purpose == "active" else ((8, 320) if level == "L1" else (10, 384))
    q_actors = queried_actors(query) if query else []
    pool = choose(candidates, successors, size, preferred, query=query, raw_vec_map=raw_vec_map,
                  purpose=purpose, q_actors=q_actors)
    observe = audit.get()
    if observe:
        observe("full", pool)
    full_texts = {}
    for x in pool:
        x["_pass1"] = True
        stitch(x)
        if x.get("stitched_neighbor_ids") and "_raw_text" not in x:
            x.pop("actor_match", None)
            x.pop("actor_mismatch", None)
        full_texts[x["chunk_id"]] = x.get("_raw_text") or x["text"]
        # Preserve the entire short block for rendering. Token budget is applied after grading.
        focus(x, cue, patterns, 900)
    if observe:
        observe("focus", pool)
    meta = dict(
        rerank_model_used=None, rerank_fallback=None, rerank_ms=0., rerank_prep_ms=0.,
        rerank_pass1_ms=0., rerank_pass2_ms=0., rerank_pass2_docs=0, level=level, instruct_mode=None,
    )
    rr_temp = 2.5
    if reranker and model and pool and deadline - time.monotonic() > .08:
        prep_start = time.monotonic()
        try:
            instruct_mode = route_instruct(query, purpose)
            meta["instruct_mode"] = instruct_mode
            docs, views, centers = build_rerank_docs(
                pool, cue=cue, purpose=purpose, width=width, instruct_mode=instruct_mode, passage=passage,
            )
            retrieval = sys.modules.get(f"{__package__}.retrieval") or retrieval_models
            opts = {"instruct_mode": instruct_mode}
            if isinstance(reranker, retrieval.SupervisedReranker):
                opts["centers"] = centers
            score_start = time.monotonic()
            meta["rerank_prep_ms"] = round((score_start - prep_start) * 1000, 2)
            try:
                result = retrieval.score_documents(
                    reranker, cue, docs, cache_key=cache_key, prewarm=prewarm,
                    metadata=meta, model=model, max_length=width, deadline=deadline - .02, **opts,
                )
            finally:
                p1_ms = round((time.monotonic() - score_start) * 1000, 2)
                meta["rerank_pass1_ms"] = p1_ms
                meta["rerank_ms"] = p1_ms
            if observe:
                for view, doc, (lo, hi) in zip(views, docs, result.get("document_spans", [])):
                    body_start = len(doc) - len(view["text"])
                    view["text"] = doc[max(body_start, lo):hi]
                observe("rr_window", views)
            if len(result["scores"]) != len(pool) or not all(0 <= s <= 1 for s in result["scores"]):
                raise core_text.BackendUnavailable("invalid_scores")
            raw_temp = result.get("temp")
            if isinstance(raw_temp, (int, float)) and math.isfinite(raw_temp) and raw_temp > 0:
                rr_temp = float(raw_temp)
            raw_margins = result.get("margins")
            has_margins = (
                isinstance(raw_margins, list)
                and len(raw_margins) == len(pool)
                and all(isinstance(m, (int, float)) and math.isfinite(m) for m in raw_margins)
            )
            for idx, (x, rr) in enumerate(zip(pool, result["scores"])):
                x["rr"] = rr
                x["rr_margin"] = float(raw_margins[idx]) if has_margins else _score_to_margin(rr, rr_temp)
                x["conflicting_correction"] = x["kind"] == "correction" and any(conflicts(x, y, successors) for y in pool)
                fuse(x, weight.get())
            meta["rerank_model_used"] = result["model_used"]

            # #11 Core-pinned 16 -> 32 packed-SDPA Pass-2 tail expansion (active L0 only).
            pass2_wide_query = bool(
                MULTI_CUE_RE.search(query or "")
                or _PARTIAL_ROUTE_RE.search(query or "")
                or _INFER_ROUTE_RE.search(query or "")
            )
            if (
                purpose == "active"
                and level == "L0"
                and meta["rerank_fallback"] is None
                and (eff_offset > 0 or pass2_wide_query)
                and len(candidates) > len(pool)
                and deadline - time.monotonic() > 0.25
            ):
                p1_ids = {x["chunk_id"] for x in pool}
                tail_pool = choose(
                    candidates, successors, size, preferred, query=query, raw_vec_map=raw_vec_map,
                    purpose=purpose, q_actors=q_actors, exclude_ids=p1_ids,
                )
                if tail_pool:
                    p2_prep_start = time.monotonic()
                    try:
                        for x in tail_pool:
                            stitch(x)
                            if x.get("stitched_neighbor_ids") and "_raw_text" not in x:
                                x.pop("actor_match", None)
                                x.pop("actor_mismatch", None)
                            full_texts[x["chunk_id"]] = x.get("_raw_text") or x["text"]
                            focus(x, cue, patterns, 900)
                        p2_docs, _, p2_centers = build_rerank_docs(
                            tail_pool, cue=cue, purpose=purpose, width=width,
                            instruct_mode=instruct_mode, passage=passage,
                        )
                        p2_opts = {"instruct_mode": instruct_mode}
                        if isinstance(reranker, retrieval.SupervisedReranker):
                            p2_opts["centers"] = p2_centers
                        p2_score_start = time.monotonic()
                        meta["rerank_prep_ms"] = round(
                            meta["rerank_prep_ms"] + (p2_score_start - p2_prep_start) * 1000, 2
                        )
                        p2_meta = {}
                        p2_deadline = min(deadline - 0.02, time.monotonic() + 0.35)
                        try:
                            p2_res = retrieval.score_documents(
                                reranker, cue, p2_docs, cache_key=None, prewarm=None,
                                metadata=p2_meta, model=model, max_length=width, deadline=p2_deadline, **p2_opts,
                            )
                        finally:
                            p2_ms = round((time.monotonic() - p2_score_start) * 1000, 2)
                            meta["rerank_pass2_ms"] = p2_ms
                            meta["rerank_ms"] = round(meta["rerank_pass1_ms"] + p2_ms, 2)
                        if len(p2_res["scores"]) != len(tail_pool) or not all(0 <= s <= 1 for s in p2_res["scores"]):
                            raise core_text.BackendUnavailable("invalid_scores")
                        p2_raw_temp = p2_res.get("temp")
                        p2_temp = (
                            float(p2_raw_temp)
                            if isinstance(p2_raw_temp, (int, float)) and math.isfinite(p2_raw_temp) and p2_raw_temp > 0
                            else rr_temp
                        )
                        p2_margins = p2_res.get("margins")
                        p2_has_margins = (
                            isinstance(p2_margins, list)
                            and len(p2_margins) == len(tail_pool)
                            and all(isinstance(m, (int, float)) and math.isfinite(m) for m in p2_margins)
                        )
                        for idx, (x, rr) in enumerate(zip(tail_pool, p2_res["scores"])):
                            x["_pass1"] = False
                            x["rr"] = rr
                            x["rr_margin"] = float(p2_margins[idx]) if p2_has_margins else _score_to_margin(rr, p2_temp)
                        pool.extend(tail_pool)
                        meta["rerank_pass2_docs"] = len(tail_pool)
                        w = weight.get()
                        for x in tail_pool:
                            x["conflicting_correction"] = x["kind"] == "correction" and any(conflicts(x, y, successors) for y in pool)
                            fuse(x, w)
                        for x in pool[:len(pool) - len(tail_pool)]:
                            if x["kind"] == "correction" and not x.get("conflicting_correction"):
                                if any(conflicts(x, y, successors) for y in tail_pool):
                                    x["conflicting_correction"] = True
                                    fuse(x, w)
                    except (TimeoutError, core_text.BackendUnavailable):
                        pass
        except TimeoutError:
            meta["rerank_fallback"] = "rerank_timeout"
        except core_text.BackendUnavailable as exc:
            meta["rerank_fallback"] = str(exc) or "rerank_unavailable"
    keep, target_k, best, level = adjudicate_and_gate(
        pool, query=query, purpose=purpose, q_actors=q_actors, full_texts=full_texts,
        gate=gate, meta=meta, rr_temp=rr_temp, now=now, successors=successors,
        observe=observe, count_gray=count_gray, top_k=top_k, level=level, terms=terms,
        conflicts=conflicts, literal_hit=literal_hit, ref_for_anchor=_ref_for_anchor,
        actor_filter=eff_actor, offset=eff_offset,
    )
    pass2_append_only = bool(
        eff_offset > 0
        and meta.get("rerank_pass2_docs", 0) > 0
        and not (
            MULTI_CUE_RE.search(query or "")
            or _PARTIAL_ROUTE_RE.search(query or "")
            or _INFER_ROUTE_RE.search(query or "")
        )
    )
    picked, meta = select_final(
        keep, target_k=target_k, best=best, meta=meta, query=query, cue=cue, purpose=purpose,
        patterns=patterns, level=level, budget=budget, preferred=preferred, successors=successors,
        raw_vec_map=raw_vec_map, focus=focus, literal_hit=literal_hit,
        conflict_order=conflict_order, conflicts=conflicts, offset=eff_offset,
        pass2_append_only=pass2_append_only,
    )
    for x in pool:
        x.pop("_pass1", None)
    return picked, meta
