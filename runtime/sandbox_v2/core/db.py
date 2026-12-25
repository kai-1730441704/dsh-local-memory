"""SQLite transactions, local indexes and ranked retrieval primitives."""
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from itertools import islice
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import io, security, text

_STRIP_QUOTES = str.maketrans("", "", "\"'")
_SEQUENCES = {"memories", "chunks", "oplog", "cold_archive", "prospective_loops"}
_LIVE = "status = 'live' AND source NOT LIKE 'skills/%'"


@contextmanager
def transaction(conn):
    if conn.in_transaction:
        raise RuntimeError("governance requires a connection with no open transaction")
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        yield


def database_guard(path, deadline=None):
    target = path.resolve()
    return io._file_lock(target.parent / ("." + target.name + ".lock"), deadline)


def db_path(conn):
    for _, name, database in conn.execute("PRAGMA database_list"):
        if name == "main" and database:
            return Path(database).resolve()
    return Path(__file__).resolve().parents[1] / "mem_v2.sqlite"


def index_generation(conn):
    return conn.execute("SELECT value FROM governance_meta WHERE key = ?", ("index_generation",)).fetchone()[0]


def renew_index_generation(conn):
    conn.execute("UPDATE governance_meta SET value = ? WHERE key = ?", (uuid4().hex, "index_generation"))


def next_row_id(conn, table):
    if table not in _SEQUENCES:
        raise ValueError("unknown key sequence")
    erased = conn.execute("SELECT v FROM meta WHERE k = ?", (f"erased_max:{table}",)).fetchone()
    if erased is None:
        return None
    highest, = conn.execute(f"SELECT max(id) FROM {table}").fetchone()
    return 1 + max(highest or 0, int(erased[0]))


def oplog(conn, op, target, payload=None):
    commit = not conn.in_transaction
    encoded = None if payload is None else json.dumps(payload, ensure_ascii=False)
    conn.execute("INSERT INTO oplog (id, ts, op, target, payload) VALUES (?, ?, ?, ?, ?)",
                 (next_row_id(conn, "oplog"), io.now(), op, str(target), encoded))
    if commit:
        conn.commit()


def unpack_vec(blob):
    return np.frombuffer(blob, dtype="<f4")


def put_vector(conn, chunk_id, backend, vec):
    values = np.asarray(vec, dtype="<f4")
    conn.execute("REPLACE INTO vectors (chunk_id, backend, dim, vec) VALUES (?, ?, ?, ?)",
                 (chunk_id, backend, values.size, values.tobytes()))


def _load_vector_block(conn, backend, *, refresh=False, identity=None):
    """Only read SQLite. Sandbox callers manage their own versioned sidecar."""
    restriction = "" if backend.startswith("local") else " AND c.privacy = 'normal'"
    rows = conn.execute(f"""SELECT v.chunk_id, v.dim, v.vec FROM vectors v JOIN chunks c ON v.chunk_id = c.id
        WHERE v.backend = ? AND c.status = 'live' AND c.source NOT LIKE 'skills/%' {restriction}
        ORDER BY v.chunk_id""", (backend,)).fetchall()
    if not rows:
        return np.empty(0, np.int64), np.empty((0, 0), np.float32)
    dimension = Counter(int(row[1]) for row in rows).most_common(1)[0][0]
    ids, vectors = zip(*((key, unpack_vec(blob)) for key, size, blob in rows if int(size) == dimension))
    matrix = np.stack(vectors).astype(np.float32, copy=False)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.where(lengths == 0, 1, lengths)
    return np.asarray(ids, dtype=np.int64), matrix


def _fts_query(tokens, mode):
    separator = " AND " if mode == "and" else " OR "
    cleaned = (word.translate(_STRIP_QUOTES) for word in tokens)
    return separator.join(f'"{term}"' for term in cleaned if term)


def _top(scores, count):
    return {key: scores[key] for key in sorted(scores, key=scores.get, reverse=True)[:count]}


def fts_search(conn, query, top_k=20, *, aliases=()):
    def search(expression):
        if not expression:
            return {}
        try:
            return {key: -score for key, score in conn.execute(f"""
                SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ?
                AND rowid IN (SELECT id FROM chunks WHERE {_LIVE}) ORDER BY 2 LIMIT ?""",
                (expression, max(40, 2 * top_k)))}
        except sqlite3.OperationalError:
            return {}

    words, chars = text.query_terms(query)
    exact = search(_fts_query(words, "and"))
    if len(exact) >= 5:
        return _top(exact, top_k)
    passes = [exact, search(_fts_query(words, "or")), exact, search(_fts_query(chars, "or")),
              search(_fts_query(chars, "and"))]
    groups = {}
    for alias in aliases[:8]:
        eligible = [term for term in text.query_terms(alias)[0] if any(map(str.isalnum, term))
                    and term.strip("._-").casefold() not in text.GENERIC_EXT_TOKENS]
        if expression := _fts_query(eligible[:8], "and"):
            groups[f"({expression})"] = None
    if groups:
        passes.append(search(" OR ".join(groups)))
    scores = defaultdict(float)
    for level, hits in enumerate(passes):
        for rank, key in enumerate(hits, 61):
            scores[key] += (.2 if level == 5 else 1.) / rank
    return _top(scores, top_k)


def time_search(conn, query, top_k=10):
    dates = text.DATE_RE.findall(query)
    hinted = bool(dates or text.TIME_HINT_RE.search(query))
    targets = []
    for date in dates[:2]:
        try:
            targets.append(datetime(*map(int, date)).astimezone())
        except ValueError:
            continue
    relative = re.search("昨天|前天|今天|刚才|今晚", query)
    window = {"刚才": .5, "今天": 1., "今晚": 1., "昨天": 2., "前天": 3.}[relative[0]] if relative else 3.
    extra = "" if hinted else " AND mtime IS NOT NULL"
    scores = {}
    for key, stamp in conn.execute(f"SELECT id, mtime FROM chunks WHERE {_LIVE}{extra} ORDER BY mtime DESC LIMIT ?",
                                   (800 if hinted else 60,)):
        moment = text.parse_ts(stamp)
        if moment is None:
            continue
        if targets:
            distance = min(abs((moment - target).total_seconds()) for target in targets) / 86400
            if distance <= 30:
                scores[key] = 1 - distance / 30
        else:
            days = max(0., (datetime.now().astimezone() - moment).total_seconds() / 86400)
            if days <= (window + 1 if relative else 30):
                scores[key] = math.exp(-days / (window if hinted else 45.))
    return _top(scores, top_k)


def fuse(cos, fts, recency, salience):
    return (.55 * max(0., cos) + .20 * max(0., fts) + .15 * max(0., recency)
            + .10 * min(1., max(0., salience) / 2))


def slots(values):
    return ",".join(["?"] * len(values))


def mark_turn_next_dirty(conn, chunk_ids, *, ctx_backend="local-0.6b-ctx-v1", table_check=False,
                         include_dependencies=False):
    parsed = set()
    for cid in chunk_ids:
        if cid is None or isinstance(cid, bool):
            continue
        try:
            parsed.add(int(cid))
        except (TypeError, ValueError):
            continue
    ids = sorted(parsed)
    if not ids:
        return 0
    if table_check and not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vector_dirty'").fetchone():
        return 0
    has_deps = include_dependencies and (
        not table_check
        or bool(conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_dependencies'").fetchone())
    )
    id_set = set(ids)
    targets = set()
    for offset in range(0, len(ids), 300):
        keys = ids[offset:offset + 300]
        group = f"IN ({slots(keys)})"
        for (dst_id,) in conn.execute(
            f"SELECT e.dst_id FROM edges e JOIN chunks ch ON ch.id = e.dst_id "
            f"WHERE e.src_id {group} AND e.type = 'turn_next' AND ch.status = 'live'",
            keys,
        ):
            if dst_id not in id_set:
                targets.add(int(dst_id))
        if has_deps:
            str_keys = [str(k) for k in keys]
            for (tid,) in conn.execute(
                f"SELECT target_id FROM retrieval_dependencies "
                f"WHERE source_kind='turn_lead' AND source_id IN ({slots(str_keys)}) AND target_kind='ctx_lead'",
                str_keys,
            ):
                try:
                    val = int(tid)
                except (TypeError, ValueError):
                    continue
                if val not in id_set:
                    targets.add(val)
    if not targets:
        return 0
    written = 0
    dep_ids = sorted(targets)
    for offset in range(0, len(dep_ids), 300):
        dkeys = dep_ids[offset:offset + 300]
        dgroup = f"IN ({slots(dkeys)})"
        cur = conn.execute(
            f"INSERT INTO vector_dirty(chunk_id,backend,reason,updated_at) "
            f"SELECT id, ?, 'turn_next', unixepoch() FROM chunks WHERE id {dgroup} AND status = 'live' "
            f"ON CONFLICT DO UPDATE SET reason=excluded.reason, updated_at=excluded.updated_at",
            [ctx_backend, *dkeys],
        )
        written += cur.rowcount
    return written


def rebuild_edges(conn):
    conn.execute("DELETE FROM edges WHERE type IN ('temporal', 'entity', 'supersedes')")
    titles, previous, related = {}, {}, defaultdict(list)

    def link(left, right, kind, weight):
        conn.executemany("REPLACE INTO edges(src_id, dst_id, type, weight) VALUES (?, ?, ?, ?)",
                         [(left, right, kind, weight), (right, left, kind, weight)])

    for key, source, title in conn.execute("""SELECT c.id, c.source, coalesce(nullif(c.heading_full,''),c.heading,'')
            FROM chunks c LEFT JOIN memories m ON m.id=c.mem_id
            WHERE c.status='live' AND (c.mem_id IS NULL OR m.status='live') ORDER BY c.source,c.id"""):
        titles[key] = title
        if source in previous:
            link(previous[source], key, "temporal", 1.)
        previous[source] = key
        for term in text.cjk_bigrams(title):
            if len(term) > 1:
                related[term].append(key)
    for group in related.values():
        if len(group) <= 20:
            for index, key in enumerate(group):
                others = (other for other in group[index + 1:] if titles[other] != titles[key])
                for other in islice(others, 5):
                    link(key, other, "entity", .5)
    text.project_supersessions(conn)


def graph_search(conn, query, top_k=10):
    words = [term for term in text.cjk_bigrams(query) if len(term) > 1][:12]
    scores = defaultdict(float)
    for term in words:
        for key, in conn.execute(f"SELECT id FROM chunks WHERE {_LIVE} AND heading LIKE ? LIMIT 20", (f"%{term}%",)):
            scores[key] += 1. / len(words)
    shadow = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'supersession_links'").fetchone()
    if shadow:
        for key, in conn.execute("""SELECT c.id FROM supersession_links link JOIN chunks c ON c.mem_id=link.old_mem_id
                WHERE trim(link.old_identifier) <> '' AND instr(lower(?),lower(link.old_identifier)) > 0
                AND c.source NOT LIKE 'skills/%' ORDER BY link.id DESC, c.id LIMIT 8""", (query,)):
            scores[key] = 2.
    if not scores:
        return {}
    seeds = _top(scores, 8)
    keys = tuple(seeds)
    params = slots(keys)
    result = {key: min(1., score) for key, score in seeds.items()}
    obsolete = {row[0] for row in conn.execute(
        f"SELECT src_id FROM edges WHERE dst_id IN ({params}) AND type='supersedes'", keys)}
    if shadow:
        obsolete |= {row[0] for row in conn.execute(f"""SELECT old_c.id FROM supersession_links link
            JOIN chunks old_c ON old_c.mem_id = link.old_mem_id
            JOIN chunks new_c ON new_c.mem_id = link.new_mem_id
            WHERE new_c.id IN ({params})""", keys)}
    for left, right, kind, weight in conn.execute(f"""SELECT src_id,dst_id,type,weight FROM edges
            WHERE (src_id IN ({params}) AND type != 'turn_next')
               OR (type NOT IN ('supersedes', 'turn_next') AND dst_id IN ({params}))
            ORDER BY type='supersedes' DESC LIMIT 200""", keys * 2):
        if kind == "supersedes":
            key, score = right, seeds[left] + 1.
        else:
            key = right if left in seeds else left
            score = .5 * (seeds.get(left) or seeds[right]) * float(weight)
        if key not in obsolete:
            result[key] = max(result.get(key, 0.), score)
    if shadow:
        for old_cid, new_cid in conn.execute(f"""SELECT old_c.id, new_c.id FROM supersession_links link
                JOIN chunks old_c ON old_c.mem_id = link.old_mem_id
                JOIN chunks new_c ON new_c.mem_id = link.new_mem_id
                WHERE old_c.id IN ({params}) AND new_c.status = 'live'
                  AND new_c.source NOT LIKE 'skills/%'
                ORDER BY link.id DESC, new_c.id LIMIT 128""", keys):
            if new_cid not in obsolete:
                result[new_cid] = max(result.get(new_cid, 0.), seeds[old_cid] + 1.)
    condition = """ AND (mem_id IS NULL OR EXISTS (
        SELECT 1 FROM memories m LEFT JOIN memory_dynamics d ON m.id=d.mem_id
        WHERE m.id=chunks.mem_id AND m.status='live' AND coalesce(d.quarantine_state,'none')='none'))""" if shadow else ""
    live = {row[0] for row in conn.execute(f"SELECT id FROM chunks WHERE {_LIVE} AND id IN ({slots(result)}){condition}",
                                          tuple(result))}
    return _top({key: score for key, score in result.items() if key in live and key not in obsolete}, top_k)


def _filtered_recall_ids(conn, source, section, *, allow_private, exclude_skills):
    clauses, args = [_LIVE], []
    if not allow_private:
        clauses.append("privacy IS NOT 'private'")
    for column, term in (("source", (source or "").replace("\\", "/")), ("heading_full", section)):
        if term:
            clauses.append(f"{column} LIKE ? ESCAPE '!'")
            args.append("%" + re.sub(r"([!_%])", r"!\1", term) + "%")
    numeric = re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", section)
    boundary = re.compile(rf"(?<![0-9.]){re.escape(section)}(?![0-9A-Za-z]|\.[0-9])") if numeric else None
    rows = conn.execute("SELECT id,heading_full FROM chunks WHERE " + " AND ".join(clauses), args)
    return [key for key, title in rows if not boundary or boundary.search(title or "")]


def _siblings(conn, item, cache, check_privacy):
    mid, parent = item.get("mem_id"), item.get("parent_id")
    if isinstance(mid, str) and mid.startswith("doc:"):
        mid = None
    total = item["chunk_total"]
    args = (item["source"], item["heading_full"], mid, total)
    extra = ""
    if check_privacy:
        extra = " AND (CASE WHEN m.privacy='private' THEN 'private' ELSE c.privacy END)=?"
        args += (item["privacy"],)
    if args not in cache:
        cache[args] = conn.execute(f"""SELECT c.id,c.chunk_index,c.heading,c.text,c.parent_id FROM chunks c
            LEFT JOIN memories m ON m.id=c.mem_id WHERE c.source=? AND c.heading_full=? AND c.mem_id IS ?
            AND c.chunk_total=? AND +c.status='live' AND (c.mem_id IS NULL OR m.status='live'){extra}
            ORDER BY c.chunk_index,c.id""", args).fetchall()
    rows = cache[args]
    anchor = item["chunk_id"] if parent is None else parent
    if parent is not None or any(row[4] == anchor != row[0] for row in rows):
        rows = [row for row in rows if anchor in (row[0], row[4])]
    else:
        rows = [row for row in rows if row[4] is None]
        if len(rows) != total or any(row[1] != pos for pos, row in enumerate(rows, 1)):
            return
    counts = Counter(row[1] for row in rows)
    for key, position, title, body, _ in rows:
        if position in (item["chunk_index"] - 1, item["chunk_index"] + 1) and counts[position] == 1 and body:
            yield key, position, title, body


def _append_post_siblings(conn, items, budget, main_tokens, *, patterns=None, deadline=None, sibling_fields=None):
    seen = {item.get("chunk_id") for item in items}
    cache, spent = {}, 0
    for item in items:
        if (deadline is not None and time.monotonic() + .012 > deadline) or (budget > 0 and main_tokens + spent >= budget):
            break
        count = item.get("chunk_total") or 1
        if (item.get("chunk_id") is None or not item.get("heading_full") or count < 2
                or not 1 <= (item.get("chunk_index") or 0) <= count):
            continue
        previews = []
        for key, position, title, body in _siblings(conn, item, cache, sibling_fields is None):
            if key in seen:
                continue
            details = {}
            if patterns is None:
                snippet = body[-320:] if position < item["chunk_index"] else body[:320]
            else:
                if security.contains_credential(item["source"], item["heading_full"], title, body):
                    continue
                snippet, window = text.focus_window(body, patterns, limit=240)
                if not snippet:
                    continue
                details.update(source=item["source"], privacy=item["privacy"], window=window)
            if sibling_fields is not None:
                fields = sibling_fields(item, key)
                if not fields:
                    continue
                details.update(fields)
                details.setdefault("window", {"excerpt": True})
            cost = text.est_tokens(len(snippet))
            if budget <= 0 or main_tokens + spent + cost <= budget:
                preview = dict(chunk_id=key, chunk_index=position, heading=title or "", text=snippet, tokens=cost)
                previews.append(preview | details)
                seen.add(key)
                spent += cost
        if previews:
            item["sibling_context"] = previews
    return spent
