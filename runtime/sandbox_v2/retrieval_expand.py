"""RAW vector hydration and algebraic expansion of live retrieval candidates."""
import math

import numpy as np

from . import retrieval_index as shadow
from .core import db as core_db
from .retrieval_candidates import _SearchRoutes


def _hydrate_raw(item, qv, raw_ids, raw_mat, raw_vec_map, *, live, expanded):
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
                if expanded:
                    item["cos"] = max(0.0, val)
                    if "vector" not in item["routes"]:
                        item["routes"].append("vector")


def hydrate_raw_candidates(conn, candidates, qv, raw_vec_map, *, live):
    try:
        raw_ids, raw_mat = shadow.ram_block(conn, shadow.RAW)
    except Exception:
        return None, None
    if raw_ids is not None and raw_ids.size and raw_mat.ndim == 2:
        for item in candidates:
            _hydrate_raw(item, qv, raw_ids, raw_mat, raw_vec_map, live=live, expanded=False)
    return raw_ids, raw_mat


def _algebraic_expand(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                      live, ctx, gate, now, deadline, precise, terms, source_filter, section_filter, allow_private,
                      shell, gather_candidates):
    """Single-GEMM Rocchio PRF + damped orthogonal residual + factored 1-hop diffusion on resident RAW matrix."""
    seeds = []
    for item in candidates:
        cid = item["chunk_id"]
        vec = raw_vec_map.get(cid)
        rc = item.get("raw_cos")
        if vec is not None and rc is not None and math.isfinite(rc) and not shell(item["text"]):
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

    hydrate_expanded_candidates(
        conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
        prf_ranks=prf_ranks, perp_ranks=perp_ranks, diff_ranks=diff_ranks,
        live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
        source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
        gather_candidates=gather_candidates,
    )


def hydrate_expanded_candidates(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                                prf_ranks, perp_ranks, diff_ranks, live, ctx, gate, now, deadline,
                                precise, terms, source_filter, section_filter, allow_private,
                                gather_candidates):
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
    extra = gather_candidates(
        conn, query, exp_hits, live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms
    )
    for item in extra:
        cid = item["chunk_id"]
        _hydrate_raw(item, qv, raw_ids, raw_mat, raw_vec_map, live=True, expanded=True)
        if cid in prf_ranks:
            item["vec_prf_rank"] = prf_ranks[cid]
        if cid in perp_ranks:
            item["vec_perp_rank"] = perp_ranks[cid]
        if cid in diff_ranks:
            item["vec_diff_rank"] = diff_ranks[cid]
        candidates.append(item)
