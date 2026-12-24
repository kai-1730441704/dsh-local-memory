"""Shared authorization boundary for retrieval, erasure, and archive activation."""
import hashlib
import json
import re
import threading
import time
import unicodedata
from pathlib import Path

from .core import text as core_text
from .core.security import digest, permanently_forgotten
from ._contracts import credentials_py, markers_py, owner_date_py
from .schema import encode, transaction

cloud_dispatch_mutex = threading.RLock()
_inflight = {}
SCOPE = ("profile_id", "identity_scope", "session_id", "binding_epoch")

_FIELDS = json.loads(Path(__file__).with_name("privacy-fields.json").read_bytes())
PRIVATE_FLAGS = tuple(_FIELDS["priv"])
TRACE_FLAGS = tuple(_FIELDS["noTrace"])
LOCK_FLAGS = tuple(key for group in ("workLocked", "bystanderFrozen", "modeOff", "shielded") for key in _FIELDS[group])
FLAG_GROUPS = {"private": PRIVATE_FLAGS, "trace": TRACE_FLAGS, "lock": LOCK_FLAGS}


def permission_flags(params):
    """Resolve aliases by OR. Missing groups do not reset a session restriction."""
    values = {}
    for obj in (params, params.get("policy")):
        if not isinstance(obj, dict):
            continue
        for name, keys in FLAG_GROUPS.items():
            for key in keys:
                if obj.get(key) is not None:
                    if type(obj[key]) is not bool:
                        raise ValueError("invalid privacy flag")
                    values[name] = values.get(name, False) or obj[key]
        if str(obj.get("mode")).lower() == "off":
            values["lock"] = True
    return values


def _no_trace(params):
    return permission_flags(params).get("trace", False)


def _work_locked(params):
    return permission_flags(params).get("lock", False)


def _shielded(params):
    flags = permission_flags(params)
    return flags.get("trace", False) or flags.get("lock", False)


def protected(params):
    return any(permission_flags(params).values())


def protected_payload(payload):
    return protected(payload) or any(protected(t) for t in (payload.get("turns") or ())
                                     if isinstance(t, dict))


NO_RECORD = re.compile(r"(?:不(?:要|许|准|用|能)|别|禁止|不要再).{0,14}(?:写下|记下|记录)|无痕|私密|不要记录")


def matches_private_keyword(text, keywords=()):
    return credentials_py.matches_private_keyword(text, keywords)


def strip_internal_markers(text):
    return markers_py.strip_internal_markers(text)


def eligible(text):
    return (isinstance(text, str) and bool(text.strip()) and not NO_RECORD.search(text)
            and not markers_py.has_internal_marker(text) and not matches_private_keyword(text))


def scope(p):
    return tuple(str(p.get(k, "")) for k in SCOPE)


def origin(params):
    return {k: str(params[k]) for k in SCOPE if params and params.get(k) not in (None, "")}


DESKTOP_OWNER = dict(profile_id="local", identity_scope="owner", binding_epoch="0", session_id="desktop")


def same_owner(a, b):
    return all(a.get(k) and a[k] == b.get(k) for k in SCOPE if k != "session_id")


def session_policy(conn, sid):
    row = conn.execute("SELECT v FROM meta WHERE k=?", ("privacy:" + digest("session", sid) if sid else "privacy:global",)).fetchone()
    return json.loads(row[0]) if row else {}


def source_allowed(conn, source):
    sid = source.get("session_id")
    current = session_policy(conn, sid)
    return bool(sid and not protected(source) and not forgotten(conn, session_id=sid)
                and not session_policy(conn, None).get("blocked") and not current.get("blocked")
                and all(k not in current or str(current[k]) == source.get(k) for k in SCOPE))


def viewer_scope(conn, params):
    scope_map = origin(params)
    sid = scope_map.get("session_id")
    if sid and not all(scope_map.get(k) for k in ("profile_id", "identity_scope", "binding_epoch")):
        saved = origin(session_policy(conn, sid))
        if not saved:
            row = conn.execute("SELECT v FROM meta WHERE k=?", ("scope:" + sid,)).fetchone()
            if row:
                vals = json.loads(row[0])
                if isinstance(vals, list) and len(vals) == len(SCOPE):
                    saved = origin(dict(zip(SCOPE, vals)))
        scope_map = {**saved, **scope_map}
    if any(scope_map.get(k) for k in ("profile_id", "identity_scope", "binding_epoch")):
        return scope_map
    if conn.execute(
        "SELECT 1 FROM meta WHERE k LIKE 'scope:%' "
        "OR (k LIKE 'privacy:%' AND v LIKE '%\"binding_epoch\"%') LIMIT 1"
    ).fetchone():
        return scope_map
    if sid and conn.execute(
        "SELECT 1 FROM meta WHERE k LIKE 'material:%' AND v LIKE '%\"binding_epoch\"%' LIMIT 1"
    ).fetchone():
        return scope_map
    return None


def strict_item_visible(conn, kind, row, viewer):
    if viewer is None:
        return True
    if not all(viewer.get(k) for k in SCOPE):
        return False
    row_dict = dict(row) if not isinstance(row, dict) else row
    ident = row_dict.get("id")
    mat = read_origin(conn, kind, ident) if ident is not None else {}
    if mat.get("denied"):
        return False
    if len(mat) == len(SCOPE):
        return scope(mat) == scope(viewer)
    return bool(
        row_dict.get("session_id") == viewer["session_id"]
        and row_dict.get("identity_scope") == viewer["identity_scope"]
        and str(row_dict.get("binding_epoch") or "") == viewer["binding_epoch"]
    )


def save_origin(conn, kind, ident, params):
    source = origin(params)
    key = f"material:{kind}:{ident}"
    if len(source) != len(SCOPE):
        source = {}
    from .retrieval_index import depend
    if params and conn.execute("SELECT 1 FROM sqlite_master WHERE name='retrieval_dependencies'").fetchone():
        depend(conn, "session", params.get("session_id"), kind, ident)
        depend(conn, "window", params.get("window_id"), kind, ident)
        depend(conn, "task_key", params.get("task_key"), kind, ident)
        for turn in params.get("turns", ()):
            if isinstance(turn, dict):
                depend(conn, "turn", turn.get("turn_id"), kind, ident)
        for tid in (params.get("assistant_turn_ids") or {}).values():
            depend(conn, "turn", tid, kind, ident)
    data = json.dumps(source, sort_keys=True)
    conn.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET "
                 "v=CASE WHEN v=excluded.v THEN v ELSE '{}' END", (key, data))


def read_origin(conn, kind, ident):
    raw = _stored_origin(conn, kind, ident)
    return raw if raw.get("denied") else origin(raw)


def _stored_origin(conn, kind, ident):
    row = conn.execute("SELECT v FROM meta WHERE k=?", (f"material:{kind}:{ident}",)).fetchone()
    return json.loads(row[0]) if row else {}


def rotation_allowed(conn, params, sid):
    if (protected(params) or params.get("forgetFrozen") or params.get("forget_frozen")
            or forgotten(conn, session_id=sid) or session_policy(conn, None).get("blocked")):
        return False
    current = session_policy(conn, sid)
    return not current.get("blocked") and not current.get("forgetFrozen") and all(
        k not in params or k not in current or params[k] == current[k]
        for k in (*SCOPE, "authVersion"))


def rollover_owner_refs(conn, params):
    from . import retrieval
    retrieval.clear_prewarm_cache()
    denied = {"ok": False, "status": "unauthorized", "skipped": "unauthorized"}
    old, new = params.get("old_session_id"), params.get("new_session_id")
    keys = ("profile_id", "identity_scope", "binding_epoch")
    if old == new or any(not isinstance(x, str) or not x.strip() or x != x.strip()
                         for x in (old, new, *(params.get(k) for k in keys))):
        return denied
    owner = {k: params[k] for k in keys}
    with transaction(conn):
        for sid in (old, new):
            target = dict(owner, session_id=sid)
            row = conn.execute("SELECT v FROM meta WHERE k=?", ("scope:" + sid,)).fetchone()
            if row and json.loads(row[0]) != list(scope(target)):
                return denied
            check = dict(params, session_id=sid)
            undo = params.get("undo_rollover") is True
            if undo and sid == old and not row:
                return denied
            provisional = sid == (old if undo else new)
            if provisional and session_policy(conn, sid).get("binding_epoch") == "0":
                if not undo and row:
                    return denied
                check.pop("binding_epoch")
            if not rotation_allowed(conn, check, sid):
                return denied
        loops = conn.execute(
            "SELECT id,loop_instance_id FROM prospective_loops WHERE status='active' "
            "AND session_id=? AND binding_epoch=? AND identity_scope=?",
            (old, owner["binding_epoch"], owner["identity_scope"])).fetchall()

        def migrate_session_dep(kind, ident):
            conn.execute("DELETE FROM retrieval_dependencies WHERE source_kind='session' AND source_id=? "
                         "AND target_kind=? AND target_id=?", (old, kind, str(ident)))
            from .retrieval_index import depend
            depend(conn, "session", new, kind, ident)

        def other_session_deps(kind, ident):
            return conn.execute(
                "SELECT 1 FROM retrieval_dependencies WHERE source_kind='session' AND source_id!=? "
                "AND target_kind=? AND target_id=? LIMIT 1",
                (old, kind, str(ident)),
            ).fetchone() is not None

        def move_origin(kind, ident):
            source = read_origin(conn, kind, ident)
            if source.get("session_id") == old and same_owner(source, owner):
                raw = _stored_origin(conn, kind, ident)
                conn.execute("UPDATE meta SET v=? WHERE k=?",
                             (json.dumps(dict(raw, session_id=new), sort_keys=True), f"material:{kind}:{ident}"))
                migrate_session_dep(kind, ident)
                return True
            return False

        nl = 0
        for ident, instance in loops:
            source = read_origin(conn, "loop", ident)
            if (forgotten(conn, loop_id=ident, loop_instance_id=instance)
                    or other_session_deps("loop", ident)
                    or source and (source.get("session_id") != old or not same_owner(source, owner))):
                continue
            conn.execute("UPDATE prospective_loops SET session_id=? WHERE id=?", (new, ident))
            if not move_origin("loop", ident):
                migrate_session_dep("loop", ident)
            nl += 1
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)",
                     ("scope:" + new, encode(scope(dict(owner, session_id=new)))))
        return {"ok": True, "loops_migrated": nl}


def epoch(conn):
    row = conn.execute("SELECT v FROM meta WHERE k='forgetEpoch'").fetchone()
    return int(row[0]) if row else 0


def forgotten(conn, **refs):
    if permanently_forgotten(conn, **refs):
        return True
    keys = [digest(k, v) for k, v in refs.items() if v not in (None, "")]
    return bool(keys and conn.execute("SELECT 1 FROM meta WHERE k IN (" + ",".join("?" for _ in keys)
                                      + ")", ["forgot:" + k for k in keys]).fetchone())


def matches(obj, refs):
    if isinstance(obj, list):
        return any(matches(x, refs) for x in obj)
    if not isinstance(obj, dict):
        return False
    for k, value in obj.items():
        key = {"memory_id": "mem_id", "mem_ids": "mem_id", "memory_ids": "mem_id",
               "source_path": "source", "sessionId": "session_id"}.get(k, k)
        if key in refs and any(str(v) == str(refs[key]) for v in (value if isinstance(value, list) else [value])):
            return True
        if matches(value, refs):
            return True
    return False


def dispatch_key(conn, task_id):
    return conn.execute("PRAGMA database_list").fetchone()[2], task_id


def register_dispatch(key, abort):
    if not callable(abort):
        raise TypeError("missing abort callback")
    _inflight[key] = abort


def pop_dispatch(conn, task_id):
    return _inflight.pop(dispatch_key(conn, task_id), None)


def unregister_dispatch(key):
    with cloud_dispatch_mutex:
        _inflight.pop(key, None)


def phrase_digests(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    for part in [text, *re.split(r"[,。.!?;:\n、]+", text)]:
        phrase = re.sub(r"[\W_]+", "", part)
        if len(phrase) >= 4:
            yield digest("phrase", phrase)


def text_digest(text):
    return hashlib.sha256(core_text.norm_ws(text).encode("utf8")).hexdigest()


def save_evidence(conn, kind, ident, turn, quote):
    """Only digests, never verbatim evidence, enter the reverse index."""
    from .retrieval_index import depend
    text = turn["text"]
    full = turn.get("turn_digest")
    if full and re.fullmatch("[0-9a-f]{64}", full):
        depend(conn, "turn_digest", full, kind, ident)
    depend(conn, "turn_digest", text_digest(text), kind, ident)
    depend(conn, "quote_digest", text_digest(quote), kind, ident)
    for h in set(phrase_digests(quote)) | set(phrase_digests(text)):
        depend(conn, "quote_hash", h, kind, ident)


def forgotten_turn(conn, text, *, turn_id=None, window_id=None):
    if forgotten(conn, turn_id=turn_id, window_id=window_id):
        return True
    if not isinstance(text, str) or not text.strip():
        return False
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='forget_tombstones'").fetchone():
        return False
    hashes = {text_digest(text), digest("body", core_text.norm_ws(text)), *phrase_digests(text)}
    hashes.update(text_digest(s) for s in re.split(r"[，,。.!！?？;；\n]+", text) if s.strip())
    hashes = list(hashes)
    for i in range(0, len(hashes), 500):
        part = hashes[i:i + 500]
        marks = ",".join("?" for _ in part)
        if conn.execute(f"SELECT 1 FROM forget_tombstones WHERE digest IN ({marks}) LIMIT 1", part).fetchone():
            return True
    return False


def forgotten_payload(conn, obj):
    if isinstance(obj, str):
        return forgotten_turn(conn, obj)
    if isinstance(obj, list):
        return any(forgotten_payload(conn, item) for item in obj)
    if not isinstance(obj, dict):
        return False
    for k, value in obj.items():
        key = {"memory_id": "mem_id", "memory_ids": "mem_id", "mem_ids": "mem_id",
               "source_path": "source", "source_ref": "source", "sessionId": "session_id",
               "turnId": "turn_id", "windowId": "window_id"}.get(k, k)
        key = {"turn_ids": "turn_id", "turn_digests": "turn_digest", "turnDigest": "turn_digest",
               "memoryId": "mem_id", "memoryIds": "mem_id", "loopInstanceId": "loop_instance_id",
               "loop_keys": "loop_instance_id"}.get(key, key)
        if key in ("turn_digest", "quote_digest"):
            for h in value if isinstance(value, list) else [value]:
                if isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) and conn.execute(
                        "SELECT 1 FROM forget_tombstones WHERE digest=?", (h,)).fetchone():
                    return True
        if key in ("mem_id", "source", "session_id", "window_id", "turn_id", "task_key",
                   "chunk_id", "archive_id", "loop_id", "loop_instance_id"):
            if any(forgotten(conn, **{key: v}) for v in (value if isinstance(value, list) else [value])):
                return True
        if forgotten_payload(conn, value):
            return True
    return False


def forget(conn, **refs):
    """Only keyed digests survive. Retire and dispatch use the same lock order."""
    from . import retrieval
    retrieval.clear_prewarm_cache()
    refs = [(key, value) for key, values in refs.items()
            if key in (*SCOPE, "mem_id", "chunk_id", "source", "window_id")
            for value in (values if isinstance(values, list) else [values]) if value not in (None, "")]
    if not refs:
        raise ValueError("missing forget target")
    with cloud_dispatch_mutex, transaction(conn):
        version = epoch(conn) + 1
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('forgetEpoch',?)", (str(version),))
        for k, v in refs:
            conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", ("forgot:" + digest(k, v), str(version)))
        from .forgetting import Targets, clear_associations
        targets = Targets()
        for k, v in refs:
            targets.add(k, v)
        targets.expand(conn)
        clear_associations(conn, targets)
        for table in ("memory_windows", "continuity_snapshots", "continuity_flushes"):
            for row in conn.execute(f"SELECT rowid AS rid,* FROM {table}").fetchall():
                if targets.match(dict(row)):
                    conn.execute(f"DELETE FROM {table} WHERE rowid=?", (row["rid"],))
        for row in conn.execute("SELECT id,payload_json FROM llm_task_queue WHERE status IN "
                                "('pending','running_cloud','running','backoff')").fetchall():
            if not targets.match(json.loads(row[1])):
                continue
            conn.execute("UPDATE llm_task_queue SET status='rejected',payload_json='{}',last_error='forgotten' WHERE id=?", (row[0],))
            abort = _inflight.pop(dispatch_key(conn, row[0]), None)
            if abort:
                try:
                    abort()
                except Exception:
                    pass
        queued = conn.execute("SELECT q.archive_id,a.mem_id,a.source_ref,m.source_path "
                              "FROM cold_reactivation_queue q "
                              "JOIN cold_archive a ON a.id=q.archive_id LEFT JOIN memories m ON a.mem_id=m.id").fetchall()
        for aid, mid, ref, source in queued:
            row_refs = {"mem_id": mid, "source": [source, ref]}
            if any(matches(row_refs, {key: value}) for key, value in refs):
                conn.execute("DELETE FROM cold_reactivation_queue WHERE archive_id=?", (aid,))
        return version


def requested_date(text, now):
    requested = owner_date_py.parse_owner_date(text, now)
    if requested is None and re.search(r"\d[月./-]\d", text):
        return "invalid"
    return requested


def archive_access(conn, row, params):
    from .core import governance as core_gov
    mid = row["mem_id"]
    row_origin = json.loads(row["record_json"] or "{}")
    mem = conn.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone() if mid else None
    source = (mem and mem["source_path"]) or row_origin.get("source_path") or row_origin.get("source") or row["source_ref"]
    ledger_keys = (core_gov._memory_identity(mem), str(mid)) if mem else (str(mid), str(mid))
    if (str(source or "").casefold().startswith("skills/")
            or forgotten(conn, mem_id=mid, archive_id=row["id"], source=source, session_id=params.get("session_id"))
            or (mid and (not mem or mem["status"] not in ("retired", "archived")))
            or conn.execute("SELECT 1 FROM retire_ledger WHERE active=1 AND target_type='memory' "
                            "AND target_key IN (?,?)", ledger_keys).fetchone()):
        return None
    zone = "private" if "private" in (row["zone"], mem and mem["zone"], row_origin.get("zone")) else row["zone"]
    private = "private" in (row["privacy"], mem and mem["privacy"], row_origin.get("privacy"))
    if private and params.get("allow_private") is not True:
        return None
    return {"source": source, "original_source": source, "mem_id": mid, "effective_zone": zone}
