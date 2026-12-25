"""Permanent erasure. Reversible retirement never calls this module."""
import hashlib
import json
import re
import time
from collections import defaultdict, Counter

from . import privacy_guard as privacy, retrieval_index as shadow, schema
from .core import governance as core_gov, ingest, io as core_io, text as core_text
from .sandbox_guard import check_connection, allowed_path, cache_dir


ALIASES = {
    "mem_id": "memory", "memory_id": "memory", "mem_ids": "memory", "memory_ids": "memory",
    "memoryIds": "memory", "memoryId": "memory",
    "chunk_id": "chunk", "chunk_ids": "chunk", "session_id": "session", "sessionId": "session",
    "window_id": "window", "source_path": "source", "source_ref": "source", "archive_id": "archive",
    "loop_id": "loop", "target_op_id": "oplog", "memories": "memory", "chunks": "chunk",
    "prospective_loops": "loop", "cold_archive": "archive",
    "continuity_flushes": "window", "continuity_snapshots": "snapshot", "memory_windows": "buffer",
    "llm_task_queue": "task", "commitments": "commitment",
}
KEYS = {
    "memory": "mem_id", "chunk": "chunk_id", "session": "session_id", "window": "window_id",
    "archive": "archive_id", "loop": "loop_id", "oplog": "oplog_id",
}


class Targets:
    def __init__(self):
        self.ids = defaultdict(set)
        # Reverse edges block replay only. Do not erase unrelated siblings in a shared window.
        self.replay = set()
        self.text = set()
        self.sessions = set()
        self.origins = set()
        self.visited = set()
        self.chunk_sources = set()

    def add(self, kind, value):
        if value not in (None, ""):
            self.ids[ALIASES.get(kind, kind)].add(str(value))

    def has(self, kind, value):
        return str(value) in self.ids[ALIASES.get(kind, kind)]

    def match(self, obj):
        if isinstance(obj, list):
            return any(map(self.match, obj))
        if isinstance(obj, str):
            if self.replay and privacy.text_digest(obj) in self.replay:
                return True
            if obj.lstrip().startswith(("{", "[")):
                try:
                    return self.match(json.loads(obj))
                except ValueError:
                    pass
            return any(t == obj or (len(t) >= 6 and t in obj) for t in self.text)
        if not isinstance(obj, dict):
            return False
        for k, v in obj.items():
            canonical = {"windowId": "window_id", "turnId": "turn_id", "turn_ids": "turn_id",
                         "turn_digests": "turn_digest", "turnDigest": "turn_digest"}.get(k, k)
            for x in v if isinstance(v, list) else [v]:
                if canonical in ("turn_digest", "quote_digest") and str(x) in self.replay:
                    return True
                if canonical in ("window_id", "turn_id", "task_key") and privacy.digest(canonical, x) in self.replay:
                    return True
            if k in ("source", "source_path", "source_ref") and isinstance(v, str) and v in self.chunk_sources:
                return True
            if k in ALIASES or k in ("loop_instance_id", "source", "content_hash", "target_key"):
                if any(self.has(k, x) for x in (v if isinstance(v, list) else [v])):
                    return True
            if k not in ("session_id", "sessionId", "source_path", "binding_epoch", "profile_id", "identity_scope") and self.match(v):
                return True
        return False

    def expand(self, c):
        while True:
            todo = {(k, v) for k, ids in self.ids.items() for v in ids} - self.visited
            if not todo:
                break
            for kind, value in todo:
                self.visited.add((kind, value))
                if kind == "session":
                    self.sessions.add(value)
                    for row in c.execute("SELECT k,v FROM meta WHERE k LIKE 'material:%'"):
                        if json.loads(row[1]).get("session_id") == value:
                            _, k, ident = row[0].split(":", 2)
                            self.add(k, ident)
                if kind == "source":
                    for table, col, target in (("memories", "source_path", "memory"), ("chunks", "source", "chunk")):
                        for ident, in c.execute(f"SELECT id FROM {table} WHERE {col}=?", (value,)):
                            self.add(target, ident)
                if kind == "memory":
                    for snapshot, in c.execute("SELECT snapshot_json FROM memory_revisions WHERE mem_id=?", (value,)):
                        previous = json.loads(snapshot)
                        self.text.update(previous[k] for k in ("body", "detail") if previous.get(k))
                    for row in c.execute("SELECT * FROM memories WHERE id=?", (value,)):
                        self.add("target_key", core_gov._memory_identity(row))
                        self.add("content_hash", row["content_hash"])
                        self.text.update(x for x in (row["body"], row["detail"]) if x)
                    for cid, in c.execute("SELECT id FROM chunks WHERE mem_id=?", (value,)):
                        self.add("chunk", cid)
                if kind == "chunk":
                    for row in c.execute("SELECT * FROM chunks WHERE id=?", (value,)):
                        self.add("memory", row["mem_id"])
                        if row["source"] != "auto/window" and row["mem_id"] is not None and not c.execute(
                                "SELECT 1 FROM chunks WHERE source=? AND mem_id IS NOT ? LIMIT 1",
                                (row["source"], row["mem_id"])).fetchone():
                            self.chunk_sources.add(row["source"])
                        self.add("target_key", core_gov._chunk_identity(row))
                        self.add("content_hash", row["content_hash"])
                        self.text.add(row["text"])
                if kind == "loop":
                    for body, instance in c.execute("SELECT body,loop_instance_id FROM prospective_loops WHERE id=?", (value,)):
                        self.add("loop_instance_id", instance)
                        self.text.add(body)
                if kind in ("memory", "loop"):
                    sid = privacy.read_origin(c, kind, value).get("session_id")
                    if sid:
                        self.origins.add(sid)
            self.text.discard("")
            for sk, si, tk, ti in c.execute("SELECT source_kind,source_id,target_kind,target_id FROM retrieval_dependencies"):
                if tk in ("memory", "loop") and self.has(tk, ti):
                    if sk in ("quote_hash", "turn_digest", "quote_digest") and re.fullmatch("[0-9a-f]{64}", si):
                        self.replay.add(si)
                    elif sk in ("window", "turn", "task_key"):
                        self.replay.add(privacy.digest({"window": "window_id", "turn": "turn_id"}.get(sk, sk), si))
                        if sk == "window":
                            self.replay.add(privacy.digest("task_key", "window:" + si))
                            for sid in self.origins | self.sessions:
                                key = "window:" + hashlib.sha256(schema.encode([sid, si]).encode()).hexdigest()
                                self.replay.add(privacy.digest("task_key", key))
                if self.has(sk, si):
                    self.add(tk, ti)
            for table, kind in (("prospective_loops", "loop"), ("cold_archive", "archive")):
                for row in c.execute("SELECT * FROM " + table):
                    if self.match(dict(row)) or (kind == "archive" and any(
                            (row["source_ref"] + ":").startswith("memory:" + mid + ":") for mid in self.ids["memory"])):
                        self.add(kind, row["id"])
            for sid, wid, data in c.execute("SELECT session_id,window_id,checkpoint_json FROM continuity_flushes"):
                if self.has("session", sid) or self.has("window", wid):
                    self.add("window", wid)
                elif wid != sid and self.match(data):
                    self.replay.add(privacy.digest("window_id", wid))


def clear_associations(c, t):
    removed = 0
    for ident in t.ids["memory"] | t.ids["target_key"] | t.ids["source"]:
        key = "association:" + ident
        removed += c.execute("DELETE FROM meta WHERE k=? OR instr(k,?)=1", (key, key + ":")).rowcount
    return removed


def _erase(c, t, counts):
    def delete(table, where, *args):
        counts[table] += c.execute(f"DELETE FROM {table} WHERE " + where, args).rowcount

    for aid in t.ids["archive"]:
        delete("cold_reactivation_queue", "archive_id=?", aid)
        delete("cold_fts", "rowid=?", aid)
        delete("cold_archive", "id=?", aid)
    for ident in t.ids["loop"]:
        delete("prospective_loops", "id=?", ident)
    for table in ("continuity_snapshots", "continuity_flushes", "commitments", "memory_windows",
                  "retire_ledger", "oplog", "hot_write_intents", "hot_proposals"):
        for row in c.execute(f"SELECT rowid AS rid,* FROM {table}").fetchall():
            data = dict(row)
            sid = data.get("session_id")
            hit = t.match(data)
            if table == "commitments":
                key = sid + ":" + data["commitment_key"]
                hit |= t.has("commitment", key) or t.has("commitment", data["commitment_key"])
            if table == "memory_windows":
                hit |= t.has("buffer", sid) or sid in t.sessions
            if table == "continuity_snapshots":
                hit |= t.has("snapshot", sid) or sid in t.sessions
            if table == "continuity_flushes":
                hit |= sid in t.sessions or t.has("flush", data["window_id"])
            if table == "retire_ledger":
                hit |= t.has(data["target_type"], data["target_key"])
                if hit:
                    t.add("target_key", data["target_key"])
            if table == "oplog":
                target = str(data["target"] or "")
                k, sep, v = target.partition(":")
                hit |= t.has("oplog", data["id"]) or t.has("target_key", v) or (
                    t.has(k, v) if sep else t.has("memory", target) or t.has("target_key", target))
                if hit:
                    t.add("oplog", data["id"])
            if hit:
                delete(table, "rowid=?", data["rid"])
    for row in c.execute("SELECT * FROM llm_task_queue").fetchall():
        try:
            payload = json.loads(row["payload_json"])
            sid = payload.get("session_id")
            if privacy.digest("window_id", payload.get("window_id")) in t.replay and row["task_key"]:
                t.replay.add(privacy.digest("task_key", row["task_key"]))
        except (ValueError, AttributeError):
            sid = None
        if not (privacy.digest("task_key", row["task_key"]) in t.replay or sid in t.sessions or t.has("task", row["id"]) or t.match(dict(row))):
            continue
        counts["queue"] += c.execute("UPDATE llm_task_queue SET status='rejected',payload_json='{}',"
                                     "task_key=NULL,last_error='forgotten' WHERE id=?", (row["id"],)).rowcount
        abort = privacy.pop_dispatch(c, row["id"])
        if abort:
            try:
                abort()
                counts["aborted"] += 1
            except Exception:
                counts["abort_failed"] += 1
    generated = c.execute("SELECT 1 FROM sqlite_master WHERE name='exp_generated'").fetchone()
    for cid in t.ids["chunk"]:
        c.execute("UPDATE chunks SET parent_id=NULL WHERE parent_id=?", (cid,))
        if generated:
            delete("exp_generated", "chunk_id=?", cid)
        c.execute(
            "INSERT INTO vector_dirty(chunk_id,backend,reason,updated_at) "
            "SELECT e.dst_id, ?, 'turn_next', unixepoch() FROM edges e "
            "JOIN chunks ch ON ch.id=e.dst_id "
            "WHERE e.src_id=? AND e.type='turn_next' AND e.dst_id<>? AND ch.status='live' "
            "ON CONFLICT DO UPDATE SET reason=excluded.reason, updated_at=excluded.updated_at",
            (shadow.CTX, cid, cid),
        )
        delete(
            "retrieval_dependencies",
            "(source_kind='turn_lead' AND source_id=?) OR (target_kind='ctx_lead' AND target_id=?)",
            str(cid),
            str(cid),
        )
        delete("edges", "src_id=? OR dst_id=?", cid, cid)
        delete("chunks_fts", "rowid=?", cid)
        delete("clean_fts", "rowid=?", cid)
        delete("chunks", "id=?", cid)
        for table in ("retrieval_features", "vectors", "vector_inputs", "vector_exclusions", "cfts_dirty", "vector_dirty"):
            delete(table, "chunk_id=?", cid)
        delete("vector_changes", "chunk_id=?", cid)
        delete("governance_retired", "entity='chunk' AND row_id=?", cid)
    for cid in t.ids["chunk"]:
        delete("vector_dirty", "chunk_id=?", cid)
    counts["meta"] += clear_associations(c, t)
    if t.ids["chunk"]:
        c.execute("UPDATE meta SET v=hex(randomblob(16)) WHERE k='shadow_id'")
    for mid in t.ids["memory"]:
        c.execute("UPDATE memories SET superseded_by=NULL WHERE superseded_by=?", (mid,))
        delete("supersession_links", "old_mem_id=? OR new_mem_id=?", mid, mid)
        delete("memory_dynamics", "mem_id=?", mid)
        delete("memory_revisions", "mem_id=?", mid)
        delete("memories", "id=?", mid)
        delete("governance_retired", "entity='memory' AND row_id=?", mid)
    for r in c.execute("SELECT * FROM retrieval_dependencies").fetchall():
        if t.has(r["source_kind"], r["source_id"]) or t.has(r["target_kind"], r["target_id"]):
            delete("retrieval_dependencies", "dep_id=?", r["dep_id"])
    for sid in t.sessions:
        delete("meta", "k=? OR k=?", "scope:" + sid, "privacy:" + privacy.digest("session", sid))
    for kind, ident in t.visited:
        delete("meta", "k=?", f"material:{kind}:{ident}")
    for table in ("clean_fts", "cold_fts", "chunks_fts"):
        c.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")


def cascade_forget(conn, *, mem_id=None, chunk_id=None, source=None, session_id=None, window_id=None, loop_id=None, notify=None):
    from . import retrieval
    retrieval.clear_prewarm_cache()
    if conn.in_transaction:
        raise ValueError("permanent erasure requires an independent transaction")
    path = check_connection(conn)
    t = Targets()
    for k, v in (("memory", mem_id), ("chunk", chunk_id), ("source", source), ("session", session_id), ("loop", loop_id), ("window", window_id)):
        t.add(k, v)
    if not t.ids:
        raise ValueError("missing forget target")
    counts = Counter()
    with privacy.cloud_dispatch_mutex:
        conn.execute("PRAGMA secure_delete=ON")
        with schema.transaction(conn):
            t.expand(conn)
            for table in ("memories", "chunks", "oplog", "cold_archive", "prospective_loops"):
                conn.execute(f"""INSERT INTO meta(k,v) SELECT ?,coalesce(max(id),0) FROM {table} WHERE 1
                    ON CONFLICT(k) DO UPDATE SET v=max(cast(v AS INTEGER),cast(excluded.v AS INTEGER))""",
                    ("erased_max:" + table,))
            version = privacy.epoch(conn) + 1
            conn.execute("INSERT OR REPLACE INTO meta VALUES('forgetEpoch',?)", (str(version),))
            conn.execute("INSERT OR REPLACE INTO meta VALUES('forget_last_at',?)", (str(time.time()),))
            _erase(conn, t, counts)
            hashes = {privacy.digest(KEYS.get(k, k), v) for k, ids in t.ids.items() for v in ids}
            hashes.update(t.replay)
            assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            hashes.update(h for text in t.text for h in privacy.phrase_digests(text))
            hashes.update(privacy.digest("body", core_text.norm_ws(x)) for x in t.text if x)
            hashes.update(privacy.digest("source", s) for s in t.chunk_sources if s.startswith(("auto/", "sidebar/")))
            conn.executemany("INSERT OR REPLACE INTO forget_tombstones VALUES(?,?)",
                             [(h, version) for h in hashes])
            conn.executemany("DELETE FROM meta WHERE k=?", [("forgot:" + h,) for h in hashes])
            info = dict(forgetEpoch=version, memoryIds=sorted(t.ids["memory"]),
                        loopKeys=sorted(t.ids["loop_instance_id"]),
                        sessionIds=sorted(t.sessions))
            catalog = allowed_path(ingest._manual_path(path))
            keys = []
            if catalog.exists():
                items, _ = ingest._read_catalog(catalog)
                keys = [privacy.digest("manual", k) for k, v in items.items()
                        if t.has("target_key", "manual:" + k) or t.match(v)]
            conn.execute("INSERT INTO meta VALUES(?,?)", ("forget_cleanup:" + str(version), json.dumps(keys)))
        if notify:
            notify(info)
        resume_cleanup(conn)
    return dict(ok=not counts["abort_failed"], permanent=True, **info, removed=dict(counts),
                mirrors=4, cache_sessions=sorted(t.sessions), tombstones=len(hashes),
                scope="Local memories, derived chunks, queues, and JSONL mirrors. External chat logs and backups are outside scope.")


def resume_cleanup(conn):
    """Retry from committed state. A crash at any step leaves the marker intact."""
    path = check_connection(conn)
    pending = conn.execute("SELECT k,v FROM meta WHERE k LIKE 'forget_cleanup:%'").fetchall()
    if not pending:
        return
    shadow.clear_ram(path)
    from . import retrieval
    with retrieval._VECTOR_CACHE_LOCK:
        for key in list(retrieval._VECTOR_CACHE):
            if key[0] == path:
                del retrieval._VECTOR_CACHE[key]
    tag = shadow._hash(str(path))[:16]
    for cache in cache_dir(path).glob(f"plan_a_vec_*_{tag}.npz"):
        allowed_path(cache).unlink(missing_ok=True)
    catalog = allowed_path(ingest._manual_path(path))
    if catalog.exists():
        keys = {h for _, data in pending for h in json.loads(data)}
        items, old = ingest._read_catalog(catalog)
        data = ingest._catalog_bytes({k: v for k, v in items.items() if privacy.digest("manual", k) not in keys})
        if data != old:
            core_io.atomic_write_bytes(catalog, data)
    schema.write_mirrors(conn)
    core_gov.flush_retire_ledger(conn, path=allowed_path(path.parent / "retire_ledger.jsonl"))
    with schema.transaction(conn):
        conn.executemany("DELETE FROM meta WHERE k=?", [(k,) for k, _ in pending])
