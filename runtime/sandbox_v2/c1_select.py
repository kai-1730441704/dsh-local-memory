"""C1 candidate diversity, conflict ordering and final budgeted selection."""
import math
import re
import sys

import numpy as np

from . import retrieval_index as shadow
from ._contracts import markers_py
from .c1_passage import QUOTED, _extract_day, literals, shell
from .c1_query import HARD_ACTOR_CONFLICTS, MULTI_CUE_RE, STOP, TOKEN, classify_actor, queried_actors
from .core import text as core_text

EN_STOP = shadow.EN_STOP
FILLER = shadow.FILLER


def _source_group(item):
    return markers_py.strip_turn_tail(item.get("source"))


def _norm_heading(item):
    h = (item.get("heading_full") or item.get("subject") or item.get("heading") or "").strip()
    h = markers_py.TURN_TAG.sub("", h)
    return core_text.normalize(h)


def _sig_from_sess(skey):
    _, grp, head, day, _ = skey
    if grp == "auto/window":
        return (grp, head or day)
    return (grp, day or head)


def _source_day_sig(item):
    grp = _source_group(item)
    day = _extract_day(item)
    head = _norm_heading(item)
    if grp == "auto/window":
        return (grp, head or day)
    return (grp, day or head)


def _session_key(item):
    return (
        (item.get("source") or "").strip(),
        _source_group(item),
        _norm_heading(item),
        _extract_day(item),
        item.get("mem_id"),
    )


def _session_penalty(item, selected, key_cache=None):
    if not selected:
        return 0.0
    src_x, grp_x, head_x, day_x, mid_x = (
        key_cache[id(item)] if key_cache is not None and id(item) in key_cache else _session_key(item)
    )
    worst = 0.0
    for y in selected:
        src_y, grp_y, head_y, day_y, mid_y = (
            key_cache[id(y)] if key_cache is not None and id(y) in key_cache else _session_key(y)
        )
        same_src = bool(src_x and src_x == src_y)
        same_grp = bool(grp_x and grp_x == grp_y)
        same_head = bool(head_x and head_x == head_y)
        same_day = bool(day_x and day_x == day_y)
        if same_src and (same_head or (mid_x is not None and mid_x == mid_y)):
            pen = 1.0
        elif same_grp and same_day:
            pen = 0.7
        elif same_grp or same_day:
            pen = 0.35
        else:
            pen = 0.0
        if pen > worst:
            worst = pen
            if worst >= 1.0:
                break
    return worst


def _max_vec_sim(item, selected, raw_vec_map):
    if not selected or not raw_vec_map:
        return 0.0
    vx = raw_vec_map.get(item["chunk_id"])
    if vx is None:
        return 0.0
    best_sim = 0.0
    for y in selected:
        vy = raw_vec_map.get(y["chunk_id"])
        if vy is not None and vx.shape == vy.shape:
            val = float(np.dot(vx, vy))
            if math.isfinite(val) and val > best_sim:
                best_sim = min(1.0, val)
    return best_sim


def _build_query_aspects(query, items):
    if not query or not items:
        return {}, {}
    raw_terms = {}
    for w in re.findall(r"[\u3400-\u9fff]{2,}", query):
        for i in range(len(w) - 1):
            bg = w[i:i + 2]
            if bg not in FILLER:
                raw_terms[bg] = max(raw_terms.get(bg, 0.0), 1.0)
    for w in TOKEN.findall(query):
        lw = w.lower()
        if len(lw) > 1 and lw not in EN_STOP and lw not in STOP:
            raw_terms[lw] = max(raw_terms.get(lw, 0.0), 1.0)
    for m in QUOTED.finditer(query):
        qspan = m[1].strip().lower()
        if len(qspan) >= 2:
            raw_terms[qspan] = max(raw_terms.get(qspan, 0.0), 1.5)
    for lit in literals(query):
        norm_lit = core_text.normalize(lit).replace("\\", "/")
        if len(norm_lit) >= 2:
            raw_terms[norm_lit] = max(raw_terms.get(norm_lit, 0.0), 1.5)
    if not raw_terms:
        return {}, {}
    hays = {
        x["chunk_id"]: ((x.get("heading_full") or x.get("subject") or "") + "\n" + (x.get("text") or "")).lower().replace("\\", "/")
        for x in items
    }
    n_docs = len(items)
    weights = {}
    cov_map = {cid: set() for cid in hays}
    for term, boost in raw_terms.items():
        df = 0
        for cid, hay in hays.items():
            if term in hay:
                cov_map[cid].add(term)
                df += 1
        idf = math.log((n_docs + 1.0) / (df + 1.0)) + 0.5
        weights[term] = boost * idf
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {t: w / total_w for t, w in weights.items()}
    return weights, cov_map


def _aspect_gain(item, covered, cov_map, q_weights):
    if not q_weights:
        return 0.0
    terms = cov_map.get(item["chunk_id"])
    if not terms:
        return 0.0
    return sum(q_weights[t] for t in terms if t not in covered)


def _text_bigrams(text):
    norm = core_text.normalize(text or "")
    grams = set()
    for run in re.findall(r"[\u3400-\u9fff]{2,}", norm):
        for i in range(len(run) - 1):
            grams.add(run[i:i + 2])
    words = re.findall(r"[a-z0-9]+", norm)
    if len(words) >= 2:
        for i in range(len(words) - 1):
            grams.add(words[i] + " " + words[i + 1])
    elif words:
        grams.add(words[0])
    return grams


def _grams_jaccard(ga, gb):
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def bigram_jaccard(a, b):
    ga = _text_bigrams(a["text"] if isinstance(a, dict) else a)
    gb = _text_bigrams(b["text"] if isinstance(b, dict) else b)
    return _grams_jaccard(ga, gb)


def conflicts(a, b, links):
    if a is b or a.get("kind") == b.get("kind"):
        return False
    if a["chunk_id"] in links.get(b["chunk_id"], ()) or b["chunk_id"] in links.get(a["chunk_id"], ()):
        return True
    subject = (a.get("subject") or "").strip().casefold()
    return bool(subject and subject == (b.get("subject") or "").strip().casefold()
                and a.get("zone") == b.get("zone"))


def conflict_order(ordered, links):
    """Reassign only the positions of competing answers, retaining other priorities."""
    facade = sys.modules.get(f"{__package__}.c1")
    is_conflict = getattr(facade, "conflicts", conflicts)
    rows = list(ordered)
    for correction in ordered:
        if correction.get("kind") != "correction":
            continue
        indices = [i for i, x in enumerate(rows) if x is correction or is_conflict(correction, x, links)]
        ranked = sorted((rows[i] for i in indices), key=lambda x: (-x["final"], x is not correction))
        for i, x in zip(indices, ranked):
            rows[i] = x
    return rows


def fuse(item, w=.80):
    rr = item["rr"]
    bonus = .05 if item.get("conflicting_correction") and rr >= .35 else 0
    raw = (w*rr + (1-w)*item["base"] + bonus) * (.88 + .12*item["strength"])
    item["raw_final"] = raw * (.75 if item.get("superseded") else 1.)
    item["final"] = item["raw_final"]


def _alg_score(x, *, exclude_facet=False):
    return sum(
        w / (14 + x[k])
        for w, k in (
            (0.45, "vec_prf_rank"),
            (0.35, "vec_perp_rank"),
            (0.20, "vec_diff_rank"),
            (0.25, "vec_facet_rank"),
            (0.30, "bridge_rank"),
        )
        if x.get(k) and not (exclude_facet and k == "vec_facet_rank")
    )


def _has_exp_rank(x):
    return bool(
        x.get("vec_perp_rank")
        or x.get("vec_diff_rank")
        or x.get("vec_facet_rank")
        or x.get("bridge_rank")
    )


def choose(candidates, successors, limit, preferred, *, query="", raw_vec_map=None, purpose="auto",
           q_actors=None, exclude_ids=None):
    rows = {x["chunk_id"]: x for x in candidates if not shell(x["text"])}
    if not rows or limit <= 0:
        return []
    excl = set(exclude_ids) if exclude_ids else set()
    avail = {cid: x for cid, x in rows.items() if cid not in excl}
    if not avail:
        return []
    for key in ("vec_rank", "fts_rank"):
        route = sorted((x for x in rows.values() if x.get(key)), key=lambda x: x[key])
        for i, x in enumerate(route, 1):
            if x["chunk_id"] not in excl:
                x[key] = i
    replaced = {old for new, prior in successors.items() if new in rows for old in prior}
    q_actors = (queried_actors(query) if q_actors is None else list(q_actors)) if (purpose == "active" and query) else []
    hard_conflict_ids = set()
    for cid, x in avail.items():
        x.pop("actor_match", None)
        x.pop("actor_mismatch", None)
    if q_actors:
        for cid, x in avail.items():
            cand_actor = x.get("_actor") if "_actor" in x else x.get("actor")
            am = classify_actor(q_actors, cand_actor, x.get("_raw_text") or x["text"])
            x["actor_match"] = am
            x["actor_mismatch"] = am in HARD_ACTOR_CONFLICTS
            if x["actor_mismatch"]:
                hard_conflict_ids.add(cid)
    alg_map = {}
    for cid, x in avail.items():
        x["base"] = 13 * sum(w / (12 + x[k]) for w, k in ((.65, "vec_rank"), (.35, "fts_rank")) if x.get(k))
        if purpose == "active":
            alg = min(0.35, 6.0 * _alg_score(x, exclude_facet=cid in hard_conflict_ids))
            if q_actors and x.get("vec_facet_rank") and x.get("actor_match") in ("match_speaker", "match_3p_mention"):
                alg = min(0.35, alg * 1.15)
        else:
            alg = 0.0
        alg_map[cid] = alg
        if alg > 0.0 and x["base"] == 0.0:
            x["base"] = alg
        x["superseded"] = cid in replaced
        x["final"] = x["base"]
    multi_actor_first = bool(purpose == "active" and q_actors and MULTI_CUE_RE.search(query))

    def _fill_bucket(bucket_rows, selected, selected_ids, sess_cache, covered, q_weights, cov_map, cap=limit):
        ranked_b = sorted(bucket_rows, key=lambda x: (-x["base"], x["chunk_id"]))
        rem = [x for x in ranked_b if x["chunk_id"] not in selected_ids]
        while len(selected) < cap and rem:
            best_idx = 0
            best_key = None
            for idx, x in enumerate(rem):
                eff_alpha = 0.0 if x.get("superseded") else 0.18
                gain = _aspect_gain(x, covered, cov_map, q_weights) if eff_alpha else 0.0
                red = _max_vec_sim(x, selected, raw_vec_map)
                sess = _session_penalty(x, selected, sess_cache)
                alg_boost = 0.15 * alg_map.get(x["chunk_id"], 0.0)
                delta = x["base"] + alg_boost + eff_alpha * gain - 0.12 * red - 0.06 * sess
                key = (-delta, -x["base"], x["chunk_id"])
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx
            chosen = rem.pop(best_idx)
            selected.append(chosen)
            selected_ids.add(chosen["chunk_id"])
            covered.update(cov_map.get(chosen["chunk_id"], ()))

    primary_rows = [x for cid, x in avail.items() if not (multi_actor_first and cid in hard_conflict_ids)]
    conflict_rows = [x for cid, x in avail.items() if multi_actor_first and cid in hard_conflict_ids]
    ranked = sorted(primary_rows, key=lambda x: (-x["base"], x["chunk_id"]))
    reserved = [x for x in ranked if min(x.get("vec_rank") or 99, x.get("fts_rank") or 99) <= 3]
    linked = [avail[k] for k in successors if k in avail and (not multi_actor_first or k not in hard_conflict_ids)]
    special = [avail[preferred]] if preferred in avail and (not multi_actor_first or preferred not in hard_conflict_ids) else []
    selected = list({x["chunk_id"]: x for x in reserved + special + linked}.values())[:limit]
    selected_ids = {x["chunk_id"] for x in selected}
    if len(selected) < limit:
        all_ranked = sorted(avail.values(), key=lambda x: (-x["base"], x["chunk_id"]))
        q_weights, cov_map = _build_query_aspects(query, all_ranked)
        sess_cache = {id(x): _session_key(x) for x in all_ranked}
        covered = set()
        for x in selected:
            covered.update(cov_map.get(x["chunk_id"], ()))
        reserve_alg = 2 if (purpose == "active" and limit >= 8 and any(
            _has_exp_rank(x) and x["chunk_id"] not in selected_ids
            and x["chunk_id"] not in hard_conflict_ids and not x.get("superseded")
            for x in primary_rows
        )) else 0
        main_cap = max(len(selected), limit - reserve_alg)
        _fill_bucket(primary_rows, selected, selected_ids, sess_cache, covered, q_weights, cov_map, cap=main_cap)
        if reserve_alg and len(selected) < limit:
            sel_sigs = {_sig_from_sess(sess_cache[id(x)]) for x in selected}
            alg_cands = sorted(
                (
                    x for x in primary_rows
                    if x["chunk_id"] not in selected_ids
                    and _has_exp_rank(x)
                    and alg_map.get(x["chunk_id"], 0.0) > 0.0
                    and x["chunk_id"] not in hard_conflict_ids
                    and not x.get("superseded")
                ),
                key=lambda x: (-alg_map[x["chunk_id"]], -x["base"], x["chunk_id"]),
            )
            added_alg = 0
            for x in alg_cands:
                if added_alg >= reserve_alg or len(selected) >= limit:
                    break
                sig = _sig_from_sess(sess_cache[id(x)])
                if sig in sel_sigs:
                    continue
                selected.append(x)
                selected_ids.add(x["chunk_id"])
                sel_sigs.add(sig)
                covered.update(cov_map.get(x["chunk_id"], ()))
                added_alg += 1
        if len(selected) < limit:
            _fill_bucket(primary_rows, selected, selected_ids, sess_cache, covered, q_weights, cov_map, cap=limit)
        if conflict_rows and len(selected) < limit:
            _fill_bucket(conflict_rows, selected, selected_ids, sess_cache, covered, q_weights, cov_map, cap=limit)
    return sorted(selected, key=lambda x: (-x["base"], x["chunk_id"]))


def select_final(keep, *, target_k, best, meta, query, cue, purpose, patterns, level, budget,
                 preferred, successors, raw_vec_map, focus, literal_hit, conflict_order, conflicts,
                 offset=0, pass2_append_only=False):
    eff_offset = offset if (purpose == "active" and isinstance(offset, int) and not isinstance(offset, bool) and offset > 0) else 0
    # Avoid letting a recent, similarly worded record displace an exact identifier.
    # Only break close ties within already authorized, reranked survivors.
    identifiers = {t.lower() for t in literals(query) if len(t) >= 4 and re.search("[a-z]", t, re.I)
                   and re.search("[0-9]", t)}

    def exact_subject(x):
        return (identifiers and x.get("fts_rank") == 1 and not x.get("superseded")
                and x.get("retention_tier") == "L_long" and x.get("rr") is not None
                and x["rr"] >= max(.35, best - .12)
                and identifiers <= set(TOKEN.findall(x["subject"].lower()))
                and identifiers <= set(TOKEN.findall(x["text"].lower())))

    exact_ids = {x["chunk_id"] for x in keep if exact_subject(x)}
    eff_k = min(target_k, len(keep))
    per_item_cap = max(96, int(budget / eff_k)) if (budget and eff_k >= 6) else 0

    def _fit_budget(item, current_used, *, eff_budget=budget, eff_cap=per_item_cap):
        cap_room = None
        if eff_cap and item["tokens"] > eff_cap:
            cap_room = max(64, int(eff_cap / .67))
        if eff_budget and current_used + item["tokens"] > eff_budget:
            rem_room = int((eff_budget - current_used) / .67)
            if rem_room < 64:
                return False
            cap_room = min(cap_room, rem_room) if cap_room is not None else rem_room
        if cap_room is not None:
            has_window = "window" in item
            prev = (item["text"], item.get("window"), item["tokens"])
            focus(item, cue, patterns, cap_room)
            if (not item["text"]
                    or (eff_budget and current_used + item["tokens"] > eff_budget)
                    or ((item.get("literal_track") or level == "L3") and not literal_hit(query, item["text"]))):
                item["text"], prev_window, item["tokens"] = prev
                if has_window:
                    item["window"] = prev_window
                else:
                    item.pop("window", None)
                return False
        return True

    if pass2_append_only:
        p1_ord = conflict_order(
            sorted(
                (x for x in keep if x.get("_pass1", True)),
                key=lambda x: (x["chunk_id"] != preferred, x["chunk_id"] not in exact_ids, -x["final"], x["chunk_id"]),
            ),
            successors,
        )
        p2_ord = conflict_order(
            sorted(
                (x for x in keep if not x.get("_pass1", True)),
                key=lambda x: (x["chunk_id"] != preferred, x["chunk_id"] not in exact_ids, -x["final"], x["chunk_id"]),
            ),
            successors,
        )
        ordered = p1_ord + p2_ord
    else:
        ordered = conflict_order(
            sorted(keep, key=lambda x: (x["chunk_id"] != preferred, x["chunk_id"] not in exact_ids, -x["final"], x["chunk_id"])),
            successors,
        )
    # Protect Pass-1 Slot 1 (0.0pp Single-Hop R@1 regression) without overriding preferred, exact_ids, or conflicting corrections.
    if (
        ordered
        and ordered[0].get("_pass1") is False
        and ordered[0]["chunk_id"] != preferred
        and ordered[0]["chunk_id"] not in exact_ids
    ):
        top_p1 = next((x for x in ordered if x.get("_pass1") is True), None)
        if (
            top_p1 is not None
            and (top_p1.get("rr") or 0.0) >= 0.70
            and ordered[0]["final"] < top_p1["final"] + 0.08
            and not (ordered[0].get("kind") == "correction" and conflicts(ordered[0], top_p1, successors))
        ):
            ordered.remove(top_p1)
            ordered.insert(0, top_p1)

    if target_k <= 0 or not ordered:
        for x in keep:
            x.pop("_pass1", None)
        if purpose == "active" and eff_offset > 0:
            meta["has_more"] = False
            meta["next_offset"] = None
        return [], meta

    sel_limit = min(32, eff_offset + target_k + 1) if eff_offset else target_k
    sel_budget = budget * max(1, math.ceil(sel_limit / max(1, target_k))) if (eff_offset and budget) else budget
    degraded = best == 0.0 and all(x.get("rr") is None for x in ordered)
    picked, used = [], 0
    picked_ids, skipped_ids, picked_sigs = set(), set(), set()

    # Slot 1: strictly emit the first budget-fitting item of ordered (0.0pp Single-Hop R@1 regression).
    for x in ordered:
        if _fit_budget(x, used, eff_budget=sel_budget):
            used += x["tokens"]
            picked.append(x)
            picked_ids.add(x["chunk_id"])
            picked_sigs.add(_source_day_sig(x))
            break
        skipped_ids.add(x["chunk_id"])

    # Slots 2..sel_limit: submodular aspect coverage + Float32 cosine MMR.
    remaining = [x for x in ordered if x["chunk_id"] not in picked_ids and x["chunk_id"] not in skipped_ids]
    if picked and len(picked) < sel_limit and remaining:
        q_weights, cov_map = _build_query_aspects(query, keep)
        sess_cache = {id(x): _session_key(x) for x in (*picked, *remaining)}
        sig_cache = {k: _sig_from_sess(v) for k, v in sess_cache.items()}
        grams_cache = {id(x): _text_bigrams(x["text"]) for x in (*picked, *remaining)}
        covered = set()
        for x in picked:
            covered.update(cov_map.get(x["chunk_id"], ()))
        rr_floor = max(0.20, best - (0.28 if purpose == "auto" else 0.35))
        slot45_rr_min = max(0.28, 0.40 * best) if purpose == "active" else max(0.45, 0.55 * best)
        while len(picked) < sel_limit and remaining:
            if len(picked) >= 3:
                slot_cands = [
                    x for x in remaining
                    if (degraded or (x.get("rr") or 0.0) >= slot45_rr_min)
                    and sig_cache[id(x)] not in picked_sigs
                    and all(_grams_jaccard(grams_cache[id(x)], grams_cache[id(y)]) < 0.55 for y in picked)
                ]
            else:
                slot_cands = remaining
            if pass2_append_only:
                p1_slot_cands = [x for x in slot_cands if x.get("_pass1", True)]
                if p1_slot_cands:
                    slot_cands = p1_slot_cands
            if not slot_cands:
                break
            best_cand = None
            best_key = None
            for x in slot_cands:
                rr_val = x.get("rr")
                below_floor = rr_val is not None and rr_val < rr_floor
                eff_alpha = 0.0 if (x.get("superseded") or below_floor) else 0.14
                gain = _aspect_gain(x, covered, cov_map, q_weights) if eff_alpha else 0.0
                red = _max_vec_sim(x, picked, raw_vec_map)
                sess = _session_penalty(x, picked, sess_cache)
                delta = x["final"] + eff_alpha * gain - 0.16 * red - 0.08 * sess
                key = (-delta, x["chunk_id"] != preferred, x["chunk_id"] not in exact_ids, -x["final"], x["chunk_id"])
                if best_key is None or key < best_key:
                    best_key = key
                    best_cand = x
            remaining.remove(best_cand)
            if not _fit_budget(best_cand, used, eff_budget=sel_budget):
                continue
            used += best_cand["tokens"]
            skey = _session_key(best_cand)
            sess_cache[id(best_cand)] = skey
            sig = _sig_from_sess(skey)
            sig_cache[id(best_cand)] = sig
            grams_cache[id(best_cand)] = _text_bigrams(best_cand["text"])
            picked.append(best_cand)
            picked_ids.add(best_cand["chunk_id"])
            picked_sigs.add(sig)
            covered.update(cov_map.get(best_cand["chunk_id"], ()))

    # Ensure a conflicting eligible correction in keep that beats a picked item is never suppressed by MMR.
    if picked:
        unpicked_corrs = sorted(
            (x for x in keep if x.get("kind") == "correction" and x["chunk_id"] not in picked_ids),
            key=lambda x: (-x["final"], x["chunk_id"]),
        )
        for corr in unpicked_corrs:
            if pass2_append_only and corr.get("_pass1") is False:
                continue
            victims = [
                (i, p) for i, p in enumerate(picked)
                if conflicts(corr, p, successors) and corr["final"] >= p["final"]
            ]
            if not victims:
                continue
            idx, victim = min(victims, key=lambda pair: (pair[1]["final"], -pair[0]))
            trial_used = used - victim["tokens"]
            if _fit_budget(corr, trial_used, eff_budget=sel_budget):
                picked_ids.discard(victim["chunk_id"])
                picked[idx] = corr
                picked_ids.add(corr["chunk_id"])
                used = trial_used + corr["tokens"]
        picked = conflict_order(picked, successors)

    if purpose == "active":
        if eff_offset > 0:
            page_slice = picked[eff_offset : eff_offset + target_k]
            page, page_used = [], 0
            last_kept_idx = None
            for rel_i, x in enumerate(page_slice):
                if _fit_budget(x, page_used, eff_budget=budget):
                    page_used += x["tokens"]
                    page.append(x)
                    last_kept_idx = eff_offset + rel_i
            next_pos = (last_kept_idx + 1) if last_kept_idx is not None else (eff_offset + len(page_slice))
            has_more = bool(next_pos > eff_offset and next_pos <= 24 and len(picked) > next_pos)
            meta["has_more"] = has_more
            meta["next_offset"] = next_pos if has_more else None
            picked = page
        else:
            has_more = False
            if len(picked) > 0 and len(picked) <= 24 and len(keep) > len(picked):
                unpicked = [x for x in ordered if x["chunk_id"] not in picked_ids]
                if len(picked) < 3 or degraded:
                    has_more = bool(unpicked)
                else:
                    slot45_rr_min = max(0.28, 0.40 * best)
                    p_sigs = {_source_day_sig(p) for p in picked}
                    p_grams = [_text_bigrams(p["text"]) for p in picked]
                    has_more = any(
                        (x.get("rr") or 0.0) >= slot45_rr_min
                        and _source_day_sig(x) not in p_sigs
                        and all(_grams_jaccard(_text_bigrams(x["text"]), pg) < 0.55 for pg in p_grams)
                        for x in unpicked
                    )
            if has_more:
                meta["has_more"] = True
                meta["next_offset"] = len(picked)

    for x in keep:
        x.pop("_pass1", None)
    return picked, meta
