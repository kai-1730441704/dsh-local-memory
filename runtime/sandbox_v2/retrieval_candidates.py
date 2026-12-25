"""Collect search routes, authorize candidates and shape recalled evidence."""
import math
import re
import sys
import time
from dataclasses import dataclass

from . import retrieval_index as shadow
from .c1_query import HARD_ACTOR_CONFLICTS, classify_actor, queried_actors
from .core import db as core_db, security, text as core_text
from .dynamics_engine import retention_strength
from .policy import excluded
from .privacy_guard import forgotten
from .retrieval_exposure import (
    CHUNK_SELECT, _extract_actor, _first_timestamp, _format_speaker, _has_digit_conflict,
    _infer_provenance, effective_privacy, effective_zone, exposure_fields, same_exposure,
    same_turn_exposure,
)


def lexical_scores(conn, query, aliases):
    direct = shadow.search_clean_fts(conn, query, precise=True)
    if aliases:
        extra = shadow.search_clean_fts(conn, " ".join(aliases), 40, precise=True)
        for cid, score in extra.items():
            direct[cid] = direct.get(cid, 0) + .12 * score
    return dict(sorted(direct.items(), key=lambda p: (-p[1], p[0]))[:90])


def successors(conn, ids, query):
    """Only outgoing edges of original seeds. Match obsolete identifiers even after retirement."""
    marks = ",".join("?" for _ in ids) or "NULL"
    pairs = conn.execute(f"""SELECT src_id,dst_id FROM edges WHERE type='supersedes'
        AND src_id IN ({marks})
        UNION SELECT a.id,b.id FROM supersession_links s
        JOIN chunks a ON a.mem_id=s.old_mem_id JOIN chunks b ON b.mem_id=s.new_mem_id
        WHERE a.id IN ({marks}) LIMIT 128""", (*ids, *ids)).fetchall()
    found = {}
    for old, new in pairs:
        found.setdefault(new, set()).add(old)
    for key, cid in conn.execute("""SELECT old_identifier,c.id FROM supersession_links s
            JOIN chunks c ON c.mem_id=s.new_mem_id WHERE length(old_identifier) BETWEEN 2 AND 128
            AND instr(lower(?),lower(old_identifier))>0 AND c.status='live' LIMIT 32""", (query,)):
        if core_text.literal_pattern(core_text.normalize(key)).search(core_text.normalize(query)):
            found.setdefault(cid, set())
    return found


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
                   current_user_text, source_filter, section_filter, allow_private,
                   lexical_scores, successors):
    _, ordinary = core_text.expand_query_with_aliases(query, enabled=True)
    aliases = list(dict.fromkeys((*core_text.contextual_expansions(query), *contextual_terms, *ordinary)))
    links, vector_rank, lexical_rank = {}, {}, {}
    if live:
        lexical = lexical_scores(conn, query, aliases)
        links = successors(conn, list(dict.fromkeys((*lexical, *vectors))), query)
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


def _fuse_candidate(row, fields, hits, *, live, terms, title_patterns, now, shell):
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
        if row["mem_id"] is None and raw.strip() and not shell(raw):
            section = heading.rsplit(" > ", 1)[-1].strip()
            squash = lambda s: re.sub(r"[\s*_\x60]", "", s)
            if section and len(section) <= 96 and squash(section) not in squash(raw):
                item["text"] = section + " " + raw.lstrip()
        item.update(vec_rank=hits.vector_rank.get(cid), fts_rank=hits.lexical_rank.get(cid), title=title_hits)
        if cid in hits.links:
            routes.append("supersedes")
    return item


def _gather_candidates(conn, query, hits, *, live, ctx, gate, now, deadline, precise, terms,
                       fuse_candidate):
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
        item = fuse_candidate(row, fields, hits, live=live, terms=terms,
                               title_patterns=title_patterns, now=now)
        if gate(item, pool=True):
            candidates.append(item)
    return candidates


def _stitch_fragments(conn, item, ctx, *, adjacent, fragment_pair):
    item["stitched_neighbor_ids"] = []
    if (item["chunk_total"] or 1) < 2 or not same_exposure(item, item, ctx):
        return
    for row in adjacent(conn, item, ctx):
        side = row["text"].strip()
        left = row["chunk_index"] < item["chunk_index"]
        if not side or len(side) > 64:
            continue
        a, b = (side, item["text"]) if left else (item["text"], side)
        if not fragment_pair(a, b):
            continue
        item["stitched_neighbor_ids"].append(row["id"])
        if left:
            leaf = item["heading_full"].rsplit(" > ", 1)[-1].strip()
            prefix = leaf + " " if leaf and item["text"].startswith(leaf + " ") else ""
            item["text"] = prefix + side + " " + item["text"][len(prefix):]
        else:
            item["text"] += " " + side


def _shape_recall(conn, picked, metadata, *, query="", ctx, live, patterns, purpose, budget, deadline):
    facade = sys.modules.get(f"{__package__}.retrieval")
    has_digit_conflict = getattr(facade, "_has_digit_conflict", _has_digit_conflict)
    get_adjacent_turns = getattr(facade, "adjacent_turns", adjacent_turns)
    level = metadata["level"]
    if metadata.get("prewarm_rerank_hit"):
        metadata["rerank_ms"] = 0.0
    q_actors = queried_actors(query)
    allow_private = ctx.get("allow_private") is True
    for rank, item in enumerate(picked, 1):
        raw_text = item.pop("_raw_text", item["text"])
        actor = item.pop("_actor", None)
        mem_source_kind = item.pop("_memory_source_kind", None)
        item.pop("_digit_conflict", None)
        am = item.pop("actor_match", None)
        if am is None:
            am = classify_actor(q_actors, actor, raw_text)
        actor_mismatch = bool(item.pop("actor_mismatch", am in HARD_ACTOR_CONFLICTS))
        speaker = _format_speaker(actor, item.get("write_actor"),
                                  privacy=item.get("privacy"), allow_private=allow_private)
        provenance = _infer_provenance(raw_text, item.get("write_actor"), mem_source_kind)
        digit_conflict = has_digit_conflict(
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
            for role, row in get_adjacent_turns(conn, item, ctx):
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
