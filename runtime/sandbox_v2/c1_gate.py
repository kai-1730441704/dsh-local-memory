"""Actor, temporal and literal evidence gates for C1 reranking."""
import math
import sys
import time

from . import bitemporal, retrieval_exposure
from .c1_query import (
    HARD_ACTOR_CONFLICTS, MULTI_CUE_RE, _has_raw_actor_mention, _predicate_coverage, classify_actor,
)
from .c1_select import _source_day_sig


def _score_to_margin(score, temp=2.5):
    p = min(1.0 - 1e-6, max(1e-6, float(score)))
    return float(temp * math.log(p / (1.0 - p)))


def adjudicate_and_gate(pool, *, query, purpose, q_actors, full_texts, gate, meta, rr_temp,
                        now, successors, observe, count_gray, top_k, level, terms,
                        conflicts, literal_hit, ref_for_anchor):
    retrieval = sys.modules.get(f"{__package__}.retrieval") or retrieval_exposure
    eligible = [x for x in pool if x["text"] and gate(x)]
    for x in eligible:
        if x.get("actor_match") is None:
            cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
            am = classify_actor(q_actors, cand_actor, full_texts.get(x["chunk_id"], x["text"]))
            x["actor_match"] = am
            x["actor_mismatch"] = am in HARD_ACTOR_CONFLICTS
    all_eligible = list(eligible)
    vetoed_count = 0
    vetoed_best_rr = 0.0
    vetoed_best_margin = None
    if q_actors:
        if purpose == "auto":
            vetoed = [x for x in all_eligible if x["actor_mismatch"]]
            vetoed_count = len(vetoed)
            if vetoed:
                vetoed_best_rr = max((x["rr"] for x in vetoed if x.get("rr") is not None), default=0.0)
                vetoed_best_margin = max((x["rr_margin"] for x in vetoed if x.get("rr_margin") is not None), default=None)
            eligible = [x for x in all_eligible if not x["actor_mismatch"]]
        elif purpose == "active":
            has_match_peer = any(x["actor_match"] in ("match_speaker", "match_3p_mention") for x in eligible)
            if has_match_peer:
                for x in eligible:
                    if x["actor_match"] == "conflict_self_report":
                        cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
                        if not _has_raw_actor_mention(q_actors, cand_actor, full_texts.get(x["chunk_id"], x["text"])):
                            x["final"] *= 0.70
    raw_cos_map = {}
    for x in all_eligible:
        rc = x.get("raw_cos")
        if isinstance(rc, bool) or not (isinstance(rc, (int, float)) and math.isfinite(rc)):
            rc = x.get("cos")
        if not isinstance(rc, bool) and isinstance(rc, (int, float)) and math.isfinite(rc):
            raw_cos_map[x["chunk_id"]] = float(rc)
    pred_cov_map = _predicate_coverage(query, q_actors, all_eligible, full_texts, raw_cos=raw_cos_map) if all_eligible else {}
    best = 0.0
    if meta["rerank_model_used"]:
        if purpose == "active":
            q_spans = bitemporal.resolve_date_spans(query, now if now is not None else time.time())
            if q_spans:
                for x in eligible:
                    if (x.get("rr") or 0.0) >= 0.20:
                        ref_d = ref_for_anchor(x)
                        src_txt = (x.get("heading_full") or x.get("subject") or "") + " " + full_texts.get(x["chunk_id"], x["text"])
                        ov = bitemporal.temporal_overlap(q_spans, bitemporal.resolve_date_spans(src_txt, ref_d))
                        if ov > 0.0:
                            x["temporal_overlap"] = ov
                            x["final"] += 0.05 * ov
        best = max((x["rr"] for x in eligible), default=0.0)
        best_margin = max((x["rr_margin"] for x in eligible if x.get("rr_margin") is not None), default=None)
        for x in eligible:
            other_margins = [o["rr_margin"] for o in eligible if o["source"] != x["source"] and o.get("rr_margin") is not None]
            best_other_margin = max(other_margins) if other_margins else None
            x_margin = x.get("rr_margin")
            margin_over_other = (
                x_margin - best_other_margin
                if x_margin is not None and best_other_margin is not None
                else None
            )
            pred_cov = pred_cov_map.get(x["chunk_id"], 1.0)
            veto_gap = (
                vetoed_best_margin - x_margin
                if vetoed_best_margin is not None and x_margin is not None
                else None
            )
            veto_dominated = bool(
                purpose == "auto"
                and vetoed_count > 0
                and vetoed_best_rr >= 0.50
                and veto_gap is not None
                and veto_gap >= 1.0
                and ((x.get("rr") or 0.0) < 0.72 or pred_cov < 0.50)
            )
            x["veto_dominated"] = veto_dominated
            if purpose == "auto":
                x["_digit_conflict"] = retrieval._has_digit_conflict(
                    query, (x.get("heading_full") or x.get("heading") or "") + "\n" + (x.get("text") or "")
                )
            x["rr_evidence"] = dict(
                best=best,
                pool_size=len(eligible),
                best_other_source=max((o["rr"] for o in eligible if o["source"] != x["source"]), default=0),
                has_pending_correction=any(
                    o["kind"] == "correction" and o["rr"] >= .50 and conflicts(x, o, successors) for o in eligible
                ),
                margin=x_margin,
                best_margin=best_margin,
                best_other_margin=best_other_margin,
                margin_over_other_source=margin_over_other,
                temp=rr_temp,
                vetoed_best_rr=vetoed_best_rr,
                vetoed_best_margin=vetoed_best_margin,
                vetoed_count=vetoed_count,
                veto_gap=veto_gap,
                veto_dominated=veto_dominated,
                predicate_cov=round(pred_cov, 4),
                queried_actors=list(q_actors),
            )
        if observe:
            observe("ranked", sorted(eligible, key=lambda x: -x["final"]))
        if count_gray:
            meta["gray_count"] = sum(.18 <= x["rr"] < .25 for x in eligible)
        ordinary = best >= (.20 if purpose == "active" else .25)
        if purpose == "auto":
            def _auto_ok(x):
                if x.get("veto_dominated"):
                    return False
                if x.get("_digit_conflict") and (x.get("rr") or 0.0) < 0.72:
                    return False
                if vetoed_count > 0 and x.get("actor_match") == "ambig_you_only":
                    if (x.get("rr") or 0.0) < 0.72 or pred_cov_map.get(x["chunk_id"], 1.0) < 0.50:
                        return False
                if (
                    vetoed_count > 0
                    and vetoed_best_rr >= 0.35
                    and pred_cov_map.get(x["chunk_id"], 1.0) < 0.35
                    and (x.get("rr") or 0.0) < 0.65
                ):
                    return False
                return True

            keep = [x for x in eligible if ordinary and x["rr"] >= .20 and _auto_ok(x)]
            verified = [
                x for x in eligible
                if x["rr"] >= .20
                and (x.get("fts_rank") or 99) <= 3
                and literal_hit(query, x["text"])
                and not x.get("veto_dominated")
                and x.get("actor_match") != "ambig_you_only"
                and not (x.get("_digit_conflict") and x["rr"] < 0.72)
            ]
        else:
            keep = [x for x in eligible if ordinary and x["rr"] >= .20]
            verified = [x for x in eligible if x["rr"] >= .13 and (x.get("fts_rank") or 99) <= 3
                        and literal_hit(query, x["text"])]
        if verified:
            x = max(verified, key=lambda x: x["final"])
            x["literal_track"] = True
            if x not in keep:
                keep.append(x)
        if purpose == "active":
            distinct_sigs = {_source_day_sig(x) for x in keep if (x.get("rr") or 0.0) >= 0.30}
            has_multi_signal = bool(MULTI_CUE_RE.search(query)) or len(distinct_sigs) >= 3
            target_k = min(8, top_k) if (has_multi_signal and best >= 0.35) else min(3, top_k)
        else:
            target_k = min(3, top_k)
    else:
        level = meta["level"] = "L3" if level == "L3" else "L2"
        for x in eligible:
            x["rr"] = None
            x["rr_margin"] = None
        top = {x["chunk_id"] for x in eligible if (x.get("vec_rank") or 99) <= 10}
        keep = [x for x in eligible if literal_hit(query, x["text"]) or
                level == "L2" and retrieval.degraded_admit(x, query, level, top, terms, strict=True)]
        target_k = min(top_k, 2)
    return keep, target_k, best, level
