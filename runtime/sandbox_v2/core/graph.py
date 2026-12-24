"""Bounded, visibility-filtered graph preview for the memory panel."""
import re
from collections import Counter

from . import db, governance

_FIELDS = "c.*, m.kind AS memory_kind, m.importance AS memory_importance, m.*"
_TABLES = "FROM chunks c LEFT JOIN memories m ON c.mem_id=m.id AND m.status='live'"


def _root(worker, params):
    query = f"SELECT {_FIELDS} {_TABLES} WHERE {worker._GRAPH_LIVE}"
    if "chunk_id" in params:
        worker._require_generation(params)
        key = worker._positive_id(params["chunk_id"], "chunk_id")
        return worker._conn.execute(query + " AND c.id = ?", (key,)).fetchone()
    latest = " ORDER BY c.mtime DESC, c.id DESC LIMIT 1"
    if term := worker._text(params, "q", "").strip():
        pattern = "%" + re.sub(r"([!_%])", r"!\1", term) + "%"
        matches = " OR ".join(f"c.{field} LIKE ? ESCAPE '!'" for field in ("heading_full", "heading", "source", "text"))
        found = worker._conn.execute(f"{query} AND ({matches}){latest}", (pattern,) * 4).fetchone()
        if found:
            return found
    return worker._conn.execute(query + latest).fetchone()


def _extend(worker, selected, limit, *, direct):
    if len(selected) >= limit:
        return
    keys = tuple(row["id"] for row in selected)
    marks = db.slots(keys)
    condition = worker._GRAPH_LIVE + f" AND c.id NOT IN ({marks})"
    args = keys * 3
    order = "priority DESC, stamp DESC, key DESC"
    if direct:
        root = selected[0]
        parent = root["parent_id"] or root["id"]
        condition += " AND (links.node IS NOT NULL OR c.id=? OR c.parent_id IN (?,?) OR c.mem_id=? OR c.source=?)"
        args += (parent, parent, root["id"], root["mem_id"], root["source"])
    else:
        order = "linked DESC, position, " + order
    query = f"""WITH neighbors(node, strength) AS (
            SELECT dst_id, weight FROM edges WHERE src_id IN ({marks})
            UNION ALL SELECT src_id, weight FROM edges WHERE dst_id IN ({marks})),
        links AS (SELECT node, max(strength) AS score FROM neighbors GROUP BY node),
        ranked AS (SELECT c.id AS key, c.mtime AS stamp, links.node IS NOT NULL AS linked,
            ifnull(links.score,0) AS priority, row_number() OVER (PARTITION BY c.source ORDER BY
            (links.node IS NOT NULL) DESC, ifnull(links.score,0) DESC, c.mtime DESC, c.id DESC) AS position
            {_TABLES} LEFT JOIN links ON c.id=links.node WHERE {condition})
        SELECT {_FIELDS} {_TABLES} JOIN ranked ON c.id=ranked.key ORDER BY {order} LIMIT ?"""
    selected.extend(worker._conn.execute(query, (*args, limit - len(keys))))


def _relation(root, other):
    parent = root["parent_id"] or root["id"]
    if other["id"] == parent or other["parent_id"] in (parent, root["id"]):
        return "section"
    for field, label in (("mem_id", "memory"), ("source", "source")):
        if root[field] is not None and other[field] == root[field]:
            return label
    return None


def _links(conn, rows):
    keys = tuple(row["id"] for row in rows)
    center = keys[0]
    structural = {row["id"]: relation for row in rows[1:] if (relation := _relation(rows[0], row))}
    result, degrees, seen = [], Counter(), set()

    def connect(left, right, kind):
        pair = frozenset((left, right))
        if pair not in seen:
            seen.add(pair)
            degrees.update(pair)
            result.append(dict(source=f"chunk:{left}", target=f"chunk:{right}", kind=kind))

    marks = db.slots(keys)
    query = f"""WITH pairs AS (
            SELECT min(src_id,dst_id) AS lo, max(src_id,dst_id) AS hi, nullif(trim(type),'') AS label,
                ifnull(weight,0) AS score FROM edges WHERE src_id IN ({marks}) AND dst_id IN ({marks}) AND src_id<>dst_id),
        choices AS (SELECT *, row_number() OVER (PARTITION BY lo,hi ORDER BY
            CASE WHEN label IN ('entity','temporal','semantic') THEN 0 WHEN label IS NULL THEN 2 ELSE 1 END,
            score DESC, label) AS choice FROM pairs)
        SELECT lo,hi,label FROM choices WHERE choice=1 ORDER BY score DESC,lo,hi LIMIT 480"""
    if len(rows) > 1:
        for left, right, kind in conn.execute(query, keys * 2):
            if right == center:
                left, right = right, left
            connect(left, right, kind or (structural.get(right) if left == center else None) or "source")
    for key, label in structural.items():
        connect(center, key, label)
    return result, degrees


def _node(row, degree, generation):
    def clean(field):
        return " ".join(str(row[field] or "").split())
    key, source = row["id"], row["source"]
    short, full = clean("heading"), clean("heading_full")
    title = full or short or clean("source") or f"chunk:{key}"
    kind = str(row["memory_kind"] or "").strip().lower()
    if governance.is_correction_row(dict(row, kind=kind or dict(row).get("kind") or "")):
        kind = "correction"
    elif not kind:
        kind = {"runtime": "hot", "skills": "skill"}.get((source or "").partition("/")[0], "chunk") if "/" in (source or "") else "chunk"
    importance = row["memory_importance"]
    score = min(.85, .25 + .06 * degree) if importance is None else max(.1, min(1., float(importance) / 5))
    floor = {"hot": .76, "correction": .92, "boundary": .72}.get(kind, 0.)
    filename = clean("source").replace("\\", "/").rsplit("/", 1)[-1]
    return dict(chunk_id=key, id=f"chunk:{key}", title=title, label=title if len(title) <= 46 else title[:44] + "…",
                query=(short or full or filename or title)[:64].rstrip(), kind=kind, degree=degree, source=source,
                importance=max(score, floor), updated_at=row["mtime"], index_generation=generation)


def preview(worker, params):
    limit = worker._integer(params, "limit", 48, 1, 200)
    root = _root(worker, params)
    if root is None:
        return dict(center_id=None, nodes=[], edges=[])
    rows = [root]
    for direct in (True, False):
        _extend(worker, rows, limit, direct=direct)
    edges, degrees = _links(worker._conn, rows)
    nodes = [_node(row, degrees[row["id"]], worker._generation) for row in rows]
    return dict(center_id=nodes[0]["id"], nodes=nodes, edges=edges)
