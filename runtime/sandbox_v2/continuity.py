"""Idempotent worker checkpoints and bounded, normal-only recovery enrichment."""

import hashlib
import json
import sqlite3
import time

from .dynamics_engine import normalize_candidate, store_memory
from .core import security
from .policy import clean_turn, private_text
from .schema import encode, transaction

DAY = 86400


def bounded_text(value, limit, *, private=False):
    if (not isinstance(value, str) or not clean_turn(value) or (not private and private_text(value))):
        return None
    return value.strip()[:limit]


def public_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be an object")
    result = {}
    for key in ("focus", "directory", "cwd", "emotion", "quote_hook"):
        value = bounded_text(snapshot.get(key), 240)
        if value:
            result[key] = value
    if isinstance(values := snapshot.get("constraints"), list):
        result["constraints"] = [text for item in values[:4] if (text := bounded_text(item, 160))]
    if isinstance(values := snapshot.get("todos"), list):
        result["todos"] = []
        for item in values[:5]:
            if isinstance(item, dict):
                if item.get("privacy") == "private" or item.get("zone") == "private":
                    continue
                text = bounded_text(item.get("text"), 160)
                status = item.get("status")
                if text:
                    result["todos"].append({"text": text, "status": status if status in (
                        "done", "in_progress", "pending") else "pending"})
            elif text := bounded_text(item, 160):
                result["todos"].append(text)
    if snapshot.get("zone") in ("global", "work", "daily"):
        result["zone"] = snapshot["zone"]
    return result


def pre_compact_flush(conn, *, session_id, window_id, source_seq_from, source_seq_to,
                      level, rolling_state, active_episode_ver, private_mode=False, now=None, read_scope=None):
    if not isinstance(rolling_state, dict) or level not in {"soft", "hard"} or source_seq_from > source_seq_to:
        raise ValueError("invalid compaction checkpoint")
    if private_mode:
        return {"flushed": False, "private_mode": True}
    now = time.time() if now is None else now
    deadline = time.monotonic() + 1.95
    conn.set_progress_handler(lambda: time.monotonic() >= deadline, 200)
    try:
        with transaction(conn):
            from .privacy_guard import forgotten_payload
            if forgotten_payload(conn,dict(window_id=window_id,session_id=session_id,data=rolling_state)):
                return {"flushed":False,"skipped":"forgotten"}
            prev = conn.execute(
                "SELECT source_seq_to,active_episode_ver,checkpoint_json FROM continuity_flushes "
                "WHERE session_id=? AND window_id=?", (session_id, window_id),
            ).fetchone()
            if prev and (source_seq_to, active_episode_ver) <= (prev["source_seq_to"], prev["active_episode_ver"]):
                return {"flushed": True, "duplicate": True}
            if read_scope and read_scope.get("profile_id") and read_scope.get("identity_scope"):
                from .privacy_guard import scope
                conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)",
                             ("scope:"+session_id,encode(scope(read_scope))))
            data = public_snapshot(rolling_state)
            # Active buffers are checkpointed locally as private data. They
            # never reach fetch_enrichment and do not settle or count a scene.
            if prev and active_episode_ver < prev["active_episode_ver"]:
                active_episode_ver = prev["active_episode_ver"]
                buffer = json.loads(prev["checkpoint_json"]).get("active_episode_buf")
            else:
                buffer = episode_checkpoint(rolling_state.get("active_episode_buf"))
            if buffer is not None:
                data["active_episode_buf"] = buffer
            ids = []
            memories = rolling_state.get("memories", [])
            if isinstance(memories, list) and (not prev or source_seq_to > prev["source_seq_to"]):
                for item in memories[:3]:
                    candidate = normalize_candidate(item)
                    if (candidate and candidate["retention_tier"] in ("T0_1d", "T1_7d")
                            and candidate["privacy"] == "normal"):
                        mid = store_memory(conn, candidate, session_id=session_id, now=now, source_path="auto/continuity")
                        if mid is not None and mid not in ids:
                            from .privacy_guard import save_origin
                            save_origin(conn,"memory",mid,read_scope)
                            from .retrieval_index import depend
                            depend(conn,"window",window_id,"memory",mid)
                            depend(conn,"memory",mid,"flush",window_id)
                            ids.append(mid)
            if not prev or source_seq_to > prev["source_seq_to"]:
                write_commitments(conn, session_id, source_seq_to, rolling_state.get("commitments"), now, read_scope)
            conn.execute(
                "INSERT INTO continuity_flushes VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(session_id,window_id) DO UPDATE SET source_seq_from=excluded.source_seq_from,"
                "source_seq_to=excluded.source_seq_to,active_episode_ver=excluded.active_episode_ver,"
                "checkpoint_json=excluded.checkpoint_json,updated_at=excluded.updated_at",
                (session_id, window_id, source_seq_from, source_seq_to, active_episode_ver, encode(data), now),
            )
            return {"flushed": True, "duplicate": False, "memory_ids": ids,
                    "episode_checkpointed": buffer is not None}
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT):
            return {"flushed": False, "degraded": "deadline_or_busy", "fail_open": True}
        raise
    finally:
        conn.set_progress_handler(None, 0)


def episode_checkpoint(value):
    if isinstance(value, str):
        return bounded_text(value, 4096, private=True)
    if not isinstance(value, dict) or security.contains_credential(encode(value)):
        return None
    buffer = {}
    for key, limit in (("episode_id", 160), ("text", 4096), ("summary", 240)):
        if field := bounded_text(value.get(key), limit, private=True):
            buffer[key] = field
    for key in ("started_at", "ended_at"):
        if type(value.get(key)) in (int, float):
            buffer[key] = value[key]
    if isinstance(value.get("turns"), list):
        buffer["turns"] = [text for item in value["turns"][-8:] if (text := bounded_text(item, 500, private=True))]
    return buffer or None


def write_commitments(conn, session_id, source_seq, values, now, read_scope=None):
    if not isinstance(values, list):
        return
    for value in values[:15]:
        item = value if isinstance(value, dict) else {"body": value}
        body = bounded_text(item.get("body", item.get("text")), 160)
        zone = item.get("zone", "global")
        if zone == "normal":
            zone = "global"
        if not body or item.get("privacy") == "private" or zone not in ("global", "work", "daily"):
            continue
        label = bounded_text(item.get("id"), 160) or body
        key = hashlib.sha256(label.encode("utf-8")).hexdigest()
        from .privacy_guard import save_origin
        save_origin(conn,"commitment",session_id+":"+key,read_scope)
        conn.execute("INSERT INTO commitments VALUES(?,?,?,?,?,?,?) "
                     "ON CONFLICT(session_id,commitment_key) DO UPDATE SET body=excluded.body,zone=excluded.zone,"
                     "source_seq=excluded.source_seq,resolved=excluded.resolved,"
                     "created_at=CASE WHEN commitments.resolved=1 AND excluded.resolved=0 "
                     "THEN excluded.created_at ELSE commitments.created_at END "
                     "WHERE excluded.source_seq>commitments.source_seq",
                     (session_id, key, body, zone, source_seq, now,
                      item.get("resolved") is True or item.get("open") is False))


def sync_snapshot(conn, *, session_id, source_seq, revision, snapshot, private_mode=False, now=None):
    if private_mode:
        return {"accepted": False, "private_mode": True}
    now = time.time() if now is None else now
    with transaction(conn):
        from .privacy_guard import forgotten_payload
        if forgotten_payload(conn,dict(session_id=session_id,data=snapshot)):
            return {"accepted":False,"skipped":"forgotten"}
        cur = conn.execute(
            "INSERT INTO continuity_snapshots VALUES(?,?,?,?,?) "
            "ON CONFLICT(session_id) DO UPDATE SET source_seq=excluded.source_seq,revision=excluded.revision,"
            "snapshot_json=excluded.snapshot_json,updated_at=excluded.updated_at "
            "WHERE (excluded.source_seq,excluded.revision) > (continuity_snapshots.source_seq,continuity_snapshots.revision)",
            (session_id, source_seq, revision, encode(public_snapshot(snapshot)), now),
        )
        head = conn.execute("SELECT source_seq,revision FROM continuity_snapshots WHERE session_id=?",
                            (session_id,)).fetchone()
        return {"accepted": bool(cur.rowcount), "source_seq": head["source_seq"], "revision": head["revision"]}


def fetch_enrichment(conn, *, session_id, kind, zone, max_items, private_mode=False, shielded=False, now=None,
                     profile_id=None, identity_scope=None, binding_epoch=None, auth_version=None):
    now = time.time() if now is None else now
    if zone not in ("normal", "global", "work", "daily", "private") or not isinstance(kind, str):
        raise ValueError("invalid enrichment parameters")
    empty = {"commitments": [], "memories": [], "items": [], "summaries": [], "mode": "off"}
    if private_mode:
        return empty
    deadline = time.monotonic() + 0.145
    conn.set_progress_handler(lambda: time.monotonic() >= deadline, 40)
    try:
        mode, warmth = ("off", 0.0) if shielded else ("isolated", 0.0)
        be = "" if binding_epoch is None else str(binding_epoch)
        across_sessions = bool(kind == "new_session" and profile_id and identity_scope)
        def visible(source, category, ident):
            from .privacy_guard import read_origin, forgotten
            if forgotten(conn,session_id=source) or (category=="memory" and forgotten(conn,mem_id=ident)):
                return False
            if profile_id or identity_scope:
                expected = dict(session_id=str(source), profile_id=str(profile_id or ""),
                                identity_scope=str(identity_scope or ""), binding_epoch=be)
                if not all(expected.values()) or read_origin(conn,category,ident) != expected:
                    return False
            if not source:
                return False
            stored = conn.execute("SELECT v FROM meta WHERE k=?", ("scope:"+source,)).fetchone()
            if not stored:
                return source==session_id and not profile_id and not identity_scope
            return stored[0] == encode([str(profile_id),str(identity_scope),source,be])
        cutoff = now - 2 * DAY
        commitments = [
            {**dict(r), "text": r["body"], "zone": "normal", "timestamp_ms": int(r["created_at"] * 1000)}
            for r in conn.execute(
            "SELECT session_id,commitment_key,body,zone,created_at FROM commitments "
            "WHERE (? OR session_id=?) AND resolved=0 AND created_at>? AND created_at<=? "
            "AND zone IN ('global','work','daily') AND (?='normal' OR zone IN ('global',?)) "
            "ORDER BY created_at DESC LIMIT ?", (across_sessions, session_id, cutoff, now, zone, zone, max_items))
            if visible(r["session_id"],"commitment",r["session_id"]+":"+r["commitment_key"]) and bounded_text(r["body"], 160)]
        rows = conn.execute(
            "SELECT d.last_reinforced_session AS session_id,m.id,m.subject,m.body,m.zone,m.retention_tier,d.last_reinforced_at FROM memories m "
            "JOIN memory_dynamics d ON d.mem_id=m.id WHERE m.status='live' AND m.privacy='normal' "
            "AND coalesce(m.source_kind, '') NOT IN ('derived_facet', 'auto_facet') "
            "AND m.zone IN ('global','work','daily') AND (?='normal' OR m.zone IN ('global',?)) "
            "AND d.quarantine_state='none' AND (d.expires_at IS NULL OR d.expires_at>?) "
            "AND d.last_reinforced_at>? AND d.last_reinforced_at<=? "
            "AND ((? AND d.last_reinforced_session IS NOT NULL) OR "
            "(d.last_reinforced_session=? AND d.retention_tier IN ('T0_1d','T1_7d'))) "
            "AND (?='' OR ? NOT IN ('state','fact','preference','episode') OR m.kind=?) "
            "ORDER BY d.last_reinforced_at DESC,m.id DESC LIMIT ?",
            (zone, zone, now, cutoff, now, across_sessions, session_id, kind, kind, kind, max_items))
        memories = [{**dict(r), "text": r["body"], "timestamp_ms": int(r["last_reinforced_at"] * 1000)}
                    for r in rows if visible(r["session_id"],"memory",r["id"]) and bounded_text(r["body"], 320) and bounded_text(r["subject"], 160)]
        items = [{**row, "zone": "normal"} for row in memories]
        if time.monotonic() >= deadline:
            return {**empty, "degraded": "deadline"}
        return {"authVersion":auth_version,"commitments": commitments, "memories": memories, "items": items, "summaries": items, "mode": mode,
                "warmth": "warm" if warmth >= 0.35 else "fading" if warmth >= 0.25 else "quiet"}
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT):
            return {**empty, "degraded": "deadline_or_busy"}
        raise
    finally:
        conn.set_progress_handler(None, 0)
