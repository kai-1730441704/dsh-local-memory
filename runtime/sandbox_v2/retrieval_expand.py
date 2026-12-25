"""RAW vector hydration, algebraic/facet expansion, and DF-gated bridge probing."""
from collections import OrderedDict
import math
import re
import threading
import time

import numpy as np

from . import retrieval_index as shadow
from ._contracts import markers_py
from .c1_query import (
    HARD_ACTOR_CONFLICTS,
    STOP,
    _EN_ACTOR_STOP,
    _ZH_ACTOR_STOP,
    _strip_speaker_prefix,
    classify_actor,
    queried_actors,
    route_embed_mode,
)
from .core import db as core_db, text as core_text
from .retrieval_candidates import _SearchRoutes

_SEMANTIC_FACETS = (
    "outdoor nature travel hiking camping photography adventures 户外自然旅行徒步露营摄影探险",
    "arts crafts music painting drawing pottery creative expression 艺术手工音乐绘画陶艺创作表达",
    "career education profession work workplace studies ambition 职业教育专业工作职场学习发展",
    "family relationships friends marriage parenting pets companionship 家庭亲情友情婚姻育儿宠物陪伴",
    "health fitness exercise sports nutrition cooking food diet 健康健身运动体育营养烹饪饮食",
    "social community volunteering advocacy charity mentoring support 社交社区志愿公益倡导互助支持",
    "technology engineering coding software tools hardware science 技术工程编程软件工具硬件科学",
    "books reading literature films media curiosity learning knowledge 书籍阅读文学影视媒体求知学习",
    "home lifestyle daily routine habits organization minimalism living 居家生活方式日常习惯整理收纳",
    "personal values identity beliefs empathy ethics principles authenticity 个人价值观身份认同共情原则真诚",
    "future plans goals dreams aspirations preferences choices tastes 未来计划目标梦想愿望偏好选择品味",
    "emotional coping resilience humor communication personality style 情绪调节韧性幽默沟通风格性格特点",
)
_FACET_CACHE = OrderedDict()
_DF_CACHE = OrderedDict()
_FACET_LOCK = threading.Lock()
_BRIDGE_EN_STOP = _EN_ACTOR_STOP | STOP | shadow.EN_STOP | frozenset(
    "hey hi hello yeah yes well oh wow really actually maybe thanks thank please sorry "
    "just also still already today yesterday tomorrow photo image great good nice cool "
    "awesome sure okay right true very much many more most some here there then now too "
    "about after before during into onto over under through between while since until "
    "because though although however therefore instead".split()
)
_ZH_BRIDGE_SPLIT = re.compile(
    r"[的了是在有和与跟把被让给对向从为我你您他她它咱这那也都很太就又不没会能要去来到过着吗呢呀啊吧，。！？、；：\s]+"
)
_ID_BRIDGE_RE = re.compile(
    r"\b(?:[A-Za-z]+[-._]?[0-9][A-Za-z0-9._-]*|[0-9]+[-._]?[A-Za-z][A-Za-z0-9._-]*|[A-Za-z]{2,}_[A-Za-z0-9_]+)\b"
)
_EN_ORD_UNIT_RE = re.compile(
    r"^\d+[-.]?(?:st|nd|rd|th|am|pm|hr|hrs|min|mins|sec|secs|ms|kb|mb|gb|tb|px|cm|mm|km|kg|mg|lb|lbs|oz|ml|ft|in|day|days|week|weeks|month|months|year|years|[smhdwy])$",
    re.I,
)
_EN_PHRASE_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,2}\b")
_EN_PROPER_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z][a-z]{2,})(?![A-Za-z0-9_])")
_ZH_QUOTED_RE = re.compile(r'[“「『"]([\u4e00-\u9fff]{2,6})[”」』"]')
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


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


def _top_ranks(vec_scores, raw_ids, min_val, k=24):
    n = vec_scores.size
    if n == 0 or k <= 0:
        return {}
    cand = np.argpartition(-vec_scores, k - 1)[:k] if n > k else np.arange(n)
    idx = sorted(
        (int(i) for i in cand if float(vec_scores[i]) > min_val),
        key=lambda i: (-float(vec_scores[i]), int(raw_ids[i])),
    )
    return {int(raw_ids[i]): r for r, i in enumerate(idx, 1)}


def _is_actor_conflict(item, q_actors):
    if not q_actors:
        return False
    cand_actor = item.get("_actor") if "_actor" in item else item.get("actor")
    return classify_actor(q_actors, cand_actor, item.get("_raw_text") or item["text"]) in HARD_ACTOR_CONFLICTS


def _get_facet_matrix(embedder, dim, deadline):
    model_id = getattr(embedder, "model", None)
    fkey = (type(embedder), model_id if model_id is not None else id(embedder), int(dim))
    with _FACET_LOCK:
        cached = _FACET_CACHE.get(fkey)
        if cached is not None:
            _FACET_CACHE.move_to_end(fkey)
            return cached
    if deadline - time.monotonic() <= 0.20:
        return None
    texts = list(_SEMANTIC_FACETS)
    eff_deadline = min(deadline - 0.05, time.monotonic() + 0.30)
    try:
        try:
            vecs = embedder.embed(texts, kind="document", deadline=eff_deadline)
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise
            try:
                vecs = embedder.embed(texts, kind="document")
            except TypeError:
                vecs = embedder.embed(texts)
    except (TimeoutError, OSError, core_text.BackendUnavailable, ValueError, TypeError, AttributeError):
        return None
    if not isinstance(vecs, (list, tuple)) or len(vecs) != len(texts):
        return None
    try:
        arr = np.asarray(vecs, dtype=np.float32)
    except (ValueError, TypeError):
        return None
    if arr.ndim != 2 or arr.shape != (len(texts), int(dim)) or not np.isfinite(arr).all():
        return None
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 1e-6):
        return None
    f_mat = (arr / norms).astype(np.float32, copy=False)
    f_mat.flags.writeable = False
    with _FACET_LOCK:
        _FACET_CACHE[fkey] = f_mat
        _FACET_CACHE.move_to_end(fkey)
        while len(_FACET_CACHE) > 4:
            _FACET_CACHE.popitem(last=False)
    return f_mat


def _get_df_matrix(raw_mat, raw_ids, f_mat):
    cacheable = not raw_mat.flags.writeable
    dkey = id(f_mat)
    if cacheable:
        with _FACET_LOCK:
            entry = _DF_CACHE.get(dkey)
            if entry is not None:
                c_raw, c_ids, c_f, c_df = entry
                if c_raw is raw_mat and c_ids is raw_ids and c_f is f_mat:
                    _DF_CACHE.move_to_end(dkey)
                    return c_df
    df_mat = (np.asarray(raw_mat, dtype=np.float32) @ f_mat.T).astype(np.float32, copy=False)
    df_mat.flags.writeable = False
    if cacheable:
        with _FACET_LOCK:
            _DF_CACHE[dkey] = (raw_mat, raw_ids, f_mat, df_mat)
            _DF_CACHE.move_to_end(dkey)
            while len(_DF_CACHE) > 4:
                _DF_CACHE.popitem(last=False)
    return df_mat


def _facet_expand_ranks(query, qv, raw_ids, raw_mat, *, embedder, purpose, deadline):
    if (
        purpose != "active"
        or embedder is None
        or qv is None
        or raw_ids is None
        or raw_mat is None
        or not raw_ids.size
        or raw_mat.ndim != 2
        or raw_mat.shape[0] != raw_ids.size
        or raw_mat.shape[1] != qv.shape[0]
        or route_embed_mode(query, purpose) != "open_domain"
        or deadline - time.monotonic() <= 0.20
    ):
        return {}
    f_mat = _get_facet_matrix(embedder, qv.shape[0], deadline)
    if f_mat is None:
        return {}
    df_mat = _get_df_matrix(raw_mat, raw_ids, f_mat)
    p_raw = np.maximum(0.0, f_mat @ np.asarray(qv, dtype=np.float32))
    top_f = np.argsort(-p_raw)[:3]
    p_intent = np.zeros_like(p_raw, dtype=np.float32)
    for fi in top_f:
        if float(p_raw[fi]) > 0.0:
            p_intent[fi] = p_raw[fi]
    p_sum = float(np.sum(p_intent))
    if p_sum <= 1e-6:
        return {}
    p_intent /= p_sum
    facet_scores = np.maximum(0.0, df_mat) @ p_intent
    return _top_ranks(facet_scores, raw_ids, 0.0, k=24)


def _algebraic_expand(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                      live, ctx, gate, now, deadline, precise, terms, source_filter, section_filter, allow_private,
                      shell, gather_candidates, embedder=None, purpose="active", actor_filter=""):
    """Single-GEMM Rocchio PRF + damped orthogonal residual + 1-hop diffusion + open-domain facets."""
    af = actor_filter.strip() if isinstance(actor_filter, str) else ""
    q_actors = [af] if af else (queried_actors(query) if query else [])
    all_seeds = []
    for item in candidates:
        cid = item["chunk_id"]
        vec = raw_vec_map.get(cid)
        rc = item.get("raw_cos")
        if vec is not None and rc is not None and math.isfinite(rc) and not shell(item["text"]):
            all_seeds.append((float(rc), cid, vec, _is_actor_conflict(item, q_actors)))
    all_seeds.sort(key=lambda t: (-t[0], t[1]))
    clean_seeds = [(rc, cid, vec) for rc, cid, vec, cf in all_seeds if not cf]
    conflict_seeds = [(rc, cid, vec) for rc, cid, vec, cf in all_seeds if cf]
    seeds = clean_seeds if clean_seeds else [(rc, cid, vec) for rc, cid, vec, _ in all_seeds]

    cols = []
    prf_col = perp_col = None
    hub_start = hub_end = 0
    hub_weights = None
    if seeds:
        s0, _, v0 = seeds[0]
        s1 = seeds[1][0] if len(seeds) > 1 else 0.0

        # 1. Rocchio PRF: 0.72*q + 0.28*S+ - 0.12*S-, tethered to q_prf·q >= 0.82
        pos_seeds = [(sc, v) for sc, _, v in seeds[:5] if sc >= 0.22]
        if pos_seeds:
            w_pos = np.asarray([max(0.05, sc) for sc, _ in pos_seeds], dtype=np.float32)
            s_plus = np.sum([w * v for w, (_, v) in zip(w_pos, pos_seeds)], axis=0)
            n_plus = float(np.linalg.norm(s_plus))
            if n_plus > 1e-6:
                s_plus /= n_plus
                v_prf = 0.72 * qv + 0.28 * s_plus
                neg_vecs = [v for _, _, v in conflict_seeds[:5]] if clean_seeds else []
                if not neg_vecs and len(seeds) >= 8:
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
        if s0 >= 0.28:
            hubs = [(sc, v) for sc, _, v in seeds[:6] if sc >= 0.28]
            if hubs:
                hub_start = len(cols)
                raw_w = np.asarray([max(0.05, sc - 0.20) for sc, _ in hubs], dtype=np.float32)
                hub_weights = raw_w / float(np.sum(raw_w))
                for _, hv in hubs:
                    cols.append(hv.astype(np.float32, copy=False))
                hub_end = len(cols)

    prf_ranks, perp_ranks, diff_ranks = {}, {}, {}
    if cols:
        # Single GEMM over resident RAW matrix.
        proj = np.stack(cols, axis=1)
        scores_mat = raw_mat @ proj
        if prf_col is not None:
            prf_ranks = _top_ranks(scores_mat[:, prf_col], raw_ids, 0.25)
        if perp_col is not None:
            perp_ranks = _top_ranks(scores_mat[:, perp_col], raw_ids, 0.25)
        if hub_weights is not None and hub_end > hub_start:
            hub_sims = scores_mat[:, hub_start:hub_end]
            diff_scores = (np.maximum(0.0, hub_sims - 0.50) ** 2) @ hub_weights
            diff_ranks = _top_ranks(diff_scores, raw_ids, 0.0)

    facet_ranks = _facet_expand_ranks(
        query, qv, raw_ids, raw_mat, embedder=embedder, purpose=purpose, deadline=deadline
    )
    if not (prf_ranks or perp_ranks or diff_ranks or facet_ranks):
        return

    hydrate_expanded_candidates(
        conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
        prf_ranks=prf_ranks, perp_ranks=perp_ranks, diff_ranks=diff_ranks, facet_ranks=facet_ranks,
        q_actors=q_actors,
        live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
        source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
        gather_candidates=gather_candidates,
    )


def _extract_bridge_terms(seeds, query, q_actors):
    q_norm = core_text.normalize(query or "").casefold()
    actor_lows = {a.casefold() for a in q_actors}
    stats = {}

    def record(term, prio, seen_seed):
        clean = term.strip()
        if not clean or len(clean) > 48:
            return
        low = clean.casefold()
        if low in actor_lows or low in _BRIDGE_EN_STOP:
            return
        if clean.isascii():
            if len(clean) < 3 or re.search(r"(?<![a-z0-9_])" + re.escape(low) + r"(?![a-z0-9_])", q_norm):
                return
        elif low in q_norm:
            return
        if low in seen_seed:
            return
        seen_seed.add(low)
        prev = stats.get(low)
        if prev is None:
            stats[low] = [prio, 1, clean]
        else:
            prev[0] = max(prev[0], prio)
            prev[1] += 1

    for item in seeds:
        cand_actor = item.get("_actor") if "_actor" in item else item.get("actor")
        raw = markers_py.TURN_TAG.sub("", item.get("_raw_text") or item["text"] or "")
        body = _strip_speaker_prefix(raw, cand_actor)
        seen_seed = set()
        phrase_words = set()
        for m in _ID_BRIDGE_RE.finditer(body):
            tok = m.group(0)
            if len(tok) >= 3 and not _EN_ORD_UNIT_RE.match(tok):
                record(tok, 3, seen_seed)
        for m in _ZH_QUOTED_RE.finditer(body):
            span = m.group(1)
            if span not in shadow.FILLER and span not in _ZH_ACTOR_STOP:
                record(span, 3, seen_seed)
        for m in _EN_PHRASE_RE.finditer(body):
            parts = m.group(0).split()
            while parts and parts[0].casefold() in _BRIDGE_EN_STOP:
                parts.pop(0)
            if len(parts) >= 2 and any(p.casefold() not in _BRIDGE_EN_STOP and p.casefold() not in actor_lows for p in parts):
                phrase = " ".join(parts)
                record(phrase, 3, seen_seed)
                if phrase.casefold() in seen_seed:
                    phrase_words.update(p.casefold() for p in parts)
        for m in _EN_PROPER_RE.finditer(body):
            word = m.group(1)
            if word.casefold() in phrase_words:
                continue
            prefix = body[:m.start()].rstrip()
            mid_sent = bool(prefix and prefix[-1] not in ".!?。！？\n:：\"“「『(")
            record(word, 2 if mid_sent else 1, seen_seed)
        for run in _ZH_RUN_RE.findall(body):
            for seg in _ZH_BRIDGE_SPLIT.split(run):
                if 2 <= len(seg) <= 6 and seg not in shadow.FILLER and seg not in _ZH_ACTOR_STOP:
                    record(seg, 2, seen_seed)
                elif len(seg) > 6:
                    for off in range(0, len(seg) - 1, 3):
                        sub = seg[off:off + 3]
                        if len(sub) >= 2 and sub not in shadow.FILLER and sub not in _ZH_ACTOR_STOP:
                            record(sub, 2, seen_seed)

    ranked = sorted(stats.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -len(kv[1][2]), kv[0]))
    return [entry[2] for _, entry in ranked[:6]]


def _bridge_expand(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                   live, ctx, gate, now, deadline, precise, terms, source_filter, section_filter, allow_private,
                   shell, gather_candidates, actor_filter=""):
    """DF-gated single-hop bridge-entity clean_fts probe for multi-hop/partial active queries."""
    if not live or not candidates or deadline - time.monotonic() <= 0.15:
        return
    af = actor_filter.strip() if isinstance(actor_filter, str) else ""
    q_actors = [af] if af else (queried_actors(query) if query else [])
    valid = [x for x in candidates if not shell(x["text"]) and not _is_actor_conflict(x, q_actors)]
    if not valid:
        return

    def _seed_key(x):
        rrf = sum(w / (12 + x[k]) for w, k in ((0.65, "vec_rank"), (0.35, "fts_rank")) if x.get(k))
        sim = x.get("raw_cos") if isinstance(x.get("raw_cos"), (int, float)) else (x.get("cos") or 0.0)
        return (-rrf, -float(sim or 0.0), x["chunk_id"])

    seeds = sorted(valid, key=_seed_key)[:6]
    cand_terms = _extract_bridge_terms(seeds, query, q_actors)
    if not cand_terms:
        return
    try:
        row = conn.execute("SELECT COUNT(*) FROM retrieval_features").fetchone()
        total_live = int(row[0]) if row else 0
    except Exception:
        total_live = 0
    max_df = max(12, min(40, int(total_live * 0.08)))
    kept_terms = []
    for term in cand_terms:
        if len(kept_terms) >= 4 or deadline - time.monotonic() <= 0.08:
            break
        df = len(shadow.search_clean_fts(conn, term, limit=max_df + 1, precise=True))
        if 1 <= df <= max_df:
            kept_terms.append(term)
    if not kept_terms:
        return
    probe_scores = shadow.search_clean_fts(conn, " ".join(kept_terms), limit=32, precise=True)
    if not probe_scores:
        return
    bridge_ranks = {
        int(cid): r
        for r, (cid, _) in enumerate(sorted(probe_scores.items(), key=lambda kv: (-kv[1], kv[0])), 1)
    }
    hydrate_expanded_candidates(
        conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map,
        bridge_ranks=bridge_ranks, q_actors=q_actors,
        live=live, ctx=ctx, gate=gate, now=now, deadline=deadline, precise=precise, terms=terms,
        source_filter=source_filter, section_filter=section_filter, allow_private=allow_private,
        gather_candidates=gather_candidates,
    )


def hydrate_expanded_candidates(conn, query, qv, candidates, raw_ids, raw_mat, raw_vec_map, *,
                                prf_ranks=None, perp_ranks=None, diff_ranks=None, facet_ranks=None, bridge_ranks=None,
                                q_actors=(), live, ctx, gate, now, deadline,
                                precise, terms, source_filter, section_filter, allow_private,
                                gather_candidates):
    prf_ranks = prf_ranks or {}
    perp_ranks = perp_ranks or {}
    diff_ranks = diff_ranks or {}
    facet_ranks = facet_ranks or {}
    bridge_ranks = bridge_ranks or {}
    seen_ids = {c["chunk_id"] for c in candidates}
    for c in candidates:
        cid = c["chunk_id"]
        if cid in prf_ranks:
            c["vec_prf_rank"] = prf_ranks[cid]
        if cid in perp_ranks:
            c["vec_perp_rank"] = perp_ranks[cid]
        if cid in diff_ranks:
            c["vec_diff_rank"] = diff_ranks[cid]
        if cid in facet_ranks and not _is_actor_conflict(c, q_actors):
            c["vec_facet_rank"] = facet_ranks[cid]
        if cid in bridge_ranks:
            c["bridge_rank"] = bridge_ranks[cid]

    pool_unseen = {}
    for rank_map in (prf_ranks, perp_ranks, diff_ranks, facet_ranks, bridge_ranks):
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
    has_raw = raw_ids is not None and raw_ids.size and raw_mat is not None and raw_mat.ndim == 2
    for item in extra:
        cid = item["chunk_id"]
        other_hit = cid in prf_ranks or cid in perp_ranks or cid in diff_ranks or cid in bridge_ranks
        facet_conflict = cid in facet_ranks and _is_actor_conflict(item, q_actors)
        if facet_conflict and not other_hit:
            continue
        if has_raw:
            _hydrate_raw(item, qv, raw_ids, raw_mat, raw_vec_map, live=True, expanded=True)
        if cid in prf_ranks:
            item["vec_prf_rank"] = prf_ranks[cid]
        if cid in perp_ranks:
            item["vec_perp_rank"] = perp_ranks[cid]
        if cid in diff_ranks:
            item["vec_diff_rank"] = diff_ranks[cid]
        if cid in facet_ranks and not facet_conflict:
            item["vec_facet_rank"] = facet_ranks[cid]
        if cid in bridge_ranks:
            item["bridge_rank"] = bridge_ranks[cid]
            if "fts" not in item["routes"]:
                item["routes"].append("fts")
        candidates.append(item)
