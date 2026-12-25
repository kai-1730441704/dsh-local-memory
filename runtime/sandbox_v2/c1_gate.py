"""Actor, temporal, premise and split-conformal margin gates for C1 reranking."""
import math
import re
import sys
import time

from . import bitemporal, retrieval_exposure
from .c1_query import (
    HARD_ACTOR_CONFLICTS,
    MULTI_CUE_RE,
    STOP,
    TOKEN,
    _EN_ACTOR_STOP,
    _has_raw_actor_mention,
    _predicate_coverage,
    _strip_speaker_prefix,
    classify_actor,
)
from .c1_select import _source_day_sig
from .retrieval_index import EN_STOP, FILLER

AUTO_TAU_STRICT = 2.00
AUTO_TAU_CORR = -0.75
AUTO_VETO_MARGIN_BOOST = 1.75
AUTO_PREMISE_MARGIN_BOOST = 1.25

_EXPLICIT_QUOTED_RE = re.compile(
    r'"([^"\r\n]{1,60})"|“([^”\r\n]{1,60})”|「([^」\r\n]{1,60})」|『([^』\r\n]{1,60})』'
)
_ALNUM_ID_RE = re.compile(
    r"\b(?:[A-Za-z]+[-._]?[0-9][A-Za-z0-9._-]*|[0-9]+[-._]?[A-Za-z][A-Za-z0-9._-]*|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+)\b"
)
_ORD_UNIT_RE = re.compile(
    r"^\d+[-.]?(?:st|nd|rd|th|am|pm|hr|hrs|min|mins|sec|secs|ms|kb|mb|gb|tb|px|cm|mm|km|kg|mg|lb|lbs|oz|ml|ft|in|day|days|week|weeks|month|months|year|years|[smhdwy])$",
    re.I,
)
_PROPER_EN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z][a-z]{2,})(?![A-Za-z0-9_])")
_PROPER_STOP = _EN_ACTOR_STOP | frozenset(
    "jan feb mar apr jun jul aug sep sept oct nov dec mon tue tues wed thu thur thurs fri sat sun "
    "italian russian arabic hindi portuguese latin greek dutch swedish vietnamese thai mrs prof "
    "saint god lord earth internet web app pro max plus mini air ultra".split()
)
_STRONG_NEG_EN_ANY = re.compile(
    r"\b(?:never|cannot|can['’]t|won['’]t|wouldn['’]t|refuse[sd]?|hate[sd]?|dislike[sd]?|avoid(?:s|ed)?)\b",
    re.I,
)
_STRONG_NEG_EN_MID = re.compile(r"\b(?:don['’]t|doesn['’]t|didn['’]t|do\s+not|does\s+not|did\s+not)\b", re.I)
_STRONG_NEG_ZH = re.compile(r"(?:从不|从没|从来不|从来没|绝不|决不|不喜欢|讨厌|不吃|不喝|不用|不要|拒绝|禁止)")
_QUERY_NEG_IGNORE_EN = re.compile(
    r"\b(?:can['’]t|cannot|don['’]t|didn['’]t|do\s+not|did\s+not)\s+(?:remember|recall|know|find|write|save|catch)\b",
    re.I,
)
_QUERY_NEG_IGNORE_ZH = re.compile(r"不要(?:忘了|忘记|迟到)")
_CLAUSE_SEP_RE = re.compile(r"[,，。！？!?;；\n]")
_ANY_NEG_RE = re.compile(
    r"\b(?:never|not|no|cannot|refuse[sd]?|hate[sd]?|dislike[sd]?|avoid(?:s|ed)?|quit|stopped|"
    r"allerg(?:y|ic)|intoleran\w+|"
    r"don['’]t|doesn['’]t|didn['’]t|won['’]t|can['’]t|wouldn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t)\b|"
    r"(?:从不|从没|不|没|无|非|别|勿|拒绝|禁止|讨厌|戒|过敏|禁忌|忌口|避开|跳过)",
    re.I,
)
_IS_QUESTION_RE = re.compile(
    r"[?？]\s*$|^\s*(?:do|does|did|is|are|was|were|can|could|would|should|will|what|which|who|when|where|how|why|whether)\b|"
    r"(?:吗|呢|是否|有没有|是不是|什么|哪)",
    re.I,
)
_POS_AFFIRM_RE = re.compile(
    r"\b(?:always|usually|often|love[sd]?|like[sd]?|enjoy(?:s|ed)?|prefer[sd]?|eat[s]?|drink[s]?|use[sd]?)\b|"
    r"(?:总是|经常|习惯|喜欢|爱吃|爱喝|常用|偏好)",
    re.I,
)
_POL_TOKEN_STOP = EN_STOP | STOP | frozenset(
    "never cannot can't won't wouldn't don't doesn't didn't refuse refused refuses hate hated hates "
    "dislike disliked dislikes avoid avoids avoided always usually often love loved loves like liked "
    "likes enjoy enjoyed enjoys prefer prefers preferred really very just also still ever".split()
)


def _score_to_margin(score, temp=2.5):
    p = min(1.0 - 1e-6, max(1e-6, float(score)))
    return float(temp * math.log(p / (1.0 - p)))


def _extract_query_proper_entities(query, q_actors):
    if not query:
        return []
    actor_lows = {a.casefold() for a in q_actors}
    found, seen = [], set()

    def add(ent, is_strict):
        clean = ent.strip()
        low = clean.casefold()
        if len(clean) < 2 or low in actor_lows or low in seen:
            return
        seen.add(low)
        found.append((clean, is_strict))

    for m in _EXPLICIT_QUOTED_RE.finditer(query):
        span = next((g for g in m.groups() if g is not None), "")
        add(span, True)
    unquoted = _EXPLICIT_QUOTED_RE.sub(" ", query)
    for m in _ALNUM_ID_RE.finditer(unquoted):
        tok = m.group(0)
        if not _ORD_UNIT_RE.match(tok):
            add(tok, True)
    for m in _PROPER_EN_RE.finditer(unquoted):
        word = m.group(1)
        prefix = unquoted[:m.start()].rstrip()
        if not prefix or prefix[-1] in ".!?。！？\n:：\"“「『(":
            continue
        if word.casefold() in _PROPER_STOP:
            continue
        add(word, False)
    return found


def _has_unmatched_proper_entity(entities, hay_lower, *, q_has_han):
    if not entities:
        return False
    cand_has_ascii = bool(re.search(r"[a-z]{2,}", hay_lower))
    for ent, is_strict in entities:
        if not is_strict and q_has_han and not cand_has_ascii:
            continue
        low = ent.casefold()
        if low.isascii():
            if not re.search(r"(?<![a-z0-9_])" + re.escape(low) + r"(?:'s|’s|s)?(?![a-z0-9_])", hay_lower):
                return True
        elif low not in hay_lower:
            return True
    return False


def _core_polarity_tokens(text):
    tokens = set()
    for w in TOKEN.findall(text or ""):
        lw = w.lower()
        if len(lw) >= 3 and lw not in _POL_TOKEN_STOP and not lw.isdigit():
            tokens.add(lw)
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", text or ""):
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in FILLER and not any(ch in "不没无非别勿从绝决讨厌拒绝禁止喜欢爱常总" for ch in bg):
                tokens.add(bg)
    return tokens


def _strong_neg_spans(text, *, is_query):
    spans = []
    for m in _STRONG_NEG_EN_ANY.finditer(text):
        if is_query and _QUERY_NEG_IGNORE_EN.match(text, m.start()):
            continue
        spans.append(m.span())
    for m in _STRONG_NEG_EN_MID.finditer(text):
        if is_query and (not text[:m.start()].strip() or _QUERY_NEG_IGNORE_EN.match(text, m.start())):
            continue
        spans.append(m.span())
    for m in _STRONG_NEG_ZH.finditer(text):
        if is_query and (
            (m.start() >= 2 and text[m.start() - 2:m.start()] in ("难道", "不是"))
            or _QUERY_NEG_IGNORE_ZH.match(text, m.start())
        ):
            continue
        spans.append(m.span())
    return spans


def _near_any_token(text, spans, shared_tokens):
    low = text.casefold()
    for lo, hi in spans:
        c_lo = 0
        for m in _CLAUSE_SEP_RE.finditer(low, 0, lo):
            c_lo = m.end()
        m_end = _CLAUSE_SEP_RE.search(low, hi)
        c_hi = m_end.start() if m_end else len(low)
        win = low[max(c_lo, lo - 40):min(c_hi, hi + 48)]
        if any(tok in win for tok in shared_tokens):
            return True
    return False


def _has_polarity_conflict(query, cand_body):
    if not query or not cand_body:
        return False
    q_negs = _strong_neg_spans(query, is_query=True)
    c_negs = _strong_neg_spans(cand_body, is_query=False)
    if not q_negs and not c_negs:
        return False
    shared = _core_polarity_tokens(query) & _core_polarity_tokens(cand_body)
    if not shared:
        return False
    if q_negs and not _ANY_NEG_RE.search(cand_body):
        return _near_any_token(query, q_negs, shared)
    if c_negs and not _ANY_NEG_RE.search(query) and not _IS_QUESTION_RE.search(query) and _POS_AFFIRM_RE.search(query):
        return _near_any_token(cand_body, c_negs, shared)
    return False


def adjudicate_and_gate(pool, *, query, purpose, q_actors, full_texts, gate, meta, rr_temp,
                        now, successors, observe, count_gray, top_k, level, terms,
                        conflicts, literal_hit, ref_for_anchor, actor_filter="", offset=0):
    retrieval = sys.modules.get(f"{__package__}.retrieval") or retrieval_exposure
    eligible = [x for x in pool if x["text"] and gate(x)]
    if purpose == "active" and actor_filter:
        eligible = [
            x for x in eligible
            if classify_actor(
                [actor_filter],
                x.get("_actor") if "_actor" in x else x.get("actor"),
                full_texts.get(x["chunk_id"], x["text"]),
            ) in ("match_speaker", "match_3p_mention")
        ]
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
        q_explicit_spans = bitemporal.resolve_date_spans(query, None) if purpose == "auto" else []
        proper_entities = _extract_query_proper_entities(query, q_actors) if purpose == "auto" else []
        q_has_han = bool(re.search(r"[\u3400-\u9fff]", query or "")) if purpose == "auto" else False
        premise_flags_map = {}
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
                and veto_gap is not None
                and (
                    (
                        vetoed_best_rr >= 0.50
                        and veto_gap >= 1.0
                        and ((x.get("rr") or 0.0) < 0.72 or pred_cov < 0.50)
                    )
                    or (
                        vetoed_best_rr >= 0.60
                        and veto_gap >= -0.75
                        and x_margin is not None
                        and x_margin < 4.50
                        and (x_margin < 4.10 or pred_cov < 0.80)
                    )
                )
            )
            x["veto_dominated"] = veto_dominated
            premise_flags = None
            if purpose == "auto":
                premise_flags = []
                cand_full = full_texts.get(x["chunk_id"], x["text"])
                head_txt = x.get("heading_full") or x.get("subject") or x.get("heading") or ""
                if q_explicit_spans:
                    ref_d = ref_for_anchor(x)
                    c_spans = bitemporal.resolve_date_spans(head_txt + " " + cand_full, ref_d)
                    if c_spans and bitemporal.temporal_overlap(q_explicit_spans, c_spans) == 0.0:
                        premise_flags.append("temporal_conflict")
                    dc_body = bitemporal.anchor_view(x.get("text") or "", ref_d) if ref_d is not None else (x.get("text") or "")
                else:
                    dc_body = x.get("text") or ""
                x["_digit_conflict"] = retrieval._has_digit_conflict(
                    query, (x.get("heading_full") or x.get("heading") or "") + "\n" + dc_body
                )
                if x["_digit_conflict"]:
                    premise_flags.append("digit_conflict")
                if proper_entities and _has_unmatched_proper_entity(
                    proper_entities, (head_txt + "\n" + cand_full).casefold(), q_has_han=q_has_han
                ):
                    premise_flags.append("unmatched_proper_entity")
                cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
                if _has_polarity_conflict(query, _strip_speaker_prefix(cand_full, cand_actor)):
                    premise_flags.append("polarity_conflict")
                premise_flags_map[x["chunk_id"]] = premise_flags
            ev = dict(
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
            if purpose == "auto":
                ev["premise_flags"] = premise_flags
            x["rr_evidence"] = ev
        if observe:
            observe("ranked", sorted(eligible, key=lambda x: -x["final"]))
        if count_gray:
            meta["gray_count"] = sum(.18 <= x["rr"] < .25 for x in eligible)
        ordinary = best >= (.20 if purpose == "active" else .25)
        if purpose == "auto":
            def _eff_margin(x):
                m = x.get("rr_margin")
                if isinstance(m, (int, float)) and not isinstance(m, bool) and math.isfinite(m):
                    return float(m)
                return _score_to_margin(x["rr"], rr_temp)

            def _auto_ok(x):
                if x.get("veto_dominated"):
                    return False
                pflags = premise_flags_map.get(x["chunk_id"], ())
                x_margin = _eff_margin(x)
                is_high_stakes = x.get("kind") in ("correction", "boundary")
                base_tau = AUTO_TAU_CORR if is_high_stakes else AUTO_TAU_STRICT
                req_tau = base_tau
                if vetoed_count > 0 and vetoed_best_rr >= 0.45 and not is_high_stakes:
                    req_tau += AUTO_VETO_MARGIN_BOOST
                if any(f in pflags for f in ("temporal_conflict", "digit_conflict", "unmatched_proper_entity")):
                    req_tau += AUTO_PREMISE_MARGIN_BOOST
                if "polarity_conflict" in pflags:
                    req_tau += 0.60
                if x_margin < req_tau:
                    return False
                if (
                    vetoed_count > 0
                    and vetoed_best_rr >= 0.45
                    and not is_high_stakes
                    and pred_cov_map.get(x["chunk_id"], 1.0) < 0.45
                    and x_margin < base_tau + AUTO_VETO_MARGIN_BOOST + 1.5
                ):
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
                and _eff_margin(x) >= AUTO_TAU_CORR
                and (x.get("fts_rank") or 99) <= 3
                and literal_hit(query, x["text"])
                and not x.get("veto_dominated")
                and x.get("actor_match") != "ambig_you_only"
                and not ("digit_conflict" in premise_flags_map.get(x["chunk_id"], ()) and _eff_margin(x) < 2.35)
                and not ("temporal_conflict" in premise_flags_map.get(x["chunk_id"], ()) and _eff_margin(x) < 2.35)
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
