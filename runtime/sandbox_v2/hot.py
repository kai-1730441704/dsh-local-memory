"""Sandbox hot-file transactions using the baseline byte-exact governance format."""

import json
from uuid import uuid4

from .hot_index import reindex
from .core import db as core_db, governance as core_gov, ingest, io as core_io, security, text as core_text
from .policy import excluded
from .sandbox_guard import allowed_path
from .schema import encode, transaction

I = ingest


def _publish(conn, path, intent_id, payload, data, *, replace):
    # Keep the durable intent pending until the document, recall index, proposal
    # and oplog can all become visible in one commit. Recovery uses the same path.
    with transaction(conn):
        counts = reindex(conn, path, data)
        if payload["op"] == "hot_patch":
            changed = conn.execute(
                "UPDATE hot_proposals SET status='applied', resolved_at=? WHERE id=? AND status='pending' "
                "AND base_sha256=? AND canonical_path=?",
                (core_io.now(), payload["proposal_id"], payload["before_sha256"], str(path)),
            ).rowcount
            if changed != 1:
                raise RuntimeError("hot proposal changed while pending")
        core_db.oplog(conn, payload["op"], path.name, {**payload, "intent_id": intent_id})
        conn.execute("UPDATE hot_write_intents SET state='done' WHERE id=?", (intent_id,))

        def recheck():
            if core_gov._hot_state(*core_gov._read_hot(path)) != (payload["existed_before"], payload["before_sha256"]):
                raise RuntimeError("before_sha256_mismatch")

        if replace:
            if payload["exists_after"]:
                core_io.atomic_write_bytes(path, data, before_replace=recheck)
            else:
                recheck()
                path.unlink(missing_ok=True)
                core_io.sync_directory(path.parent)
        if payload["exists_after"]:
            src = ingest.Source(path, f"runtime/{path.name}", "normal", "hot")
            ingest.upsert_doc(conn, src, core_text.sha1_bytes(data), *counts)
    core_gov._sync_proposals_mirror(conn)


def _change(conn, path, *, before, after, payload):
    before_sha256 = core_gov._hot_state(*before)[1]
    raw_before = before[1].decode("utf-8")
    payload = {**payload, "path": str(path), "runtime_dir": str(path.parent),
               "existed_before": before[0], "before_sha256": before_sha256,
               "before_text": raw_before,
               "exists_after": after[0], "after_sha256": core_gov._hot_state(*after)[1]}
    with transaction(conn):
        intent_id = conn.execute("INSERT INTO hot_write_intents(path,state,payload) VALUES(?,'pending',?)",
                                 (str(path), encode(payload))).lastrowid
    _publish(conn, path, intent_id, payload, after[1], replace=True)


def recover(conn, runtime):
    for row in conn.execute("SELECT * FROM hot_write_intents WHERE state='pending'").fetchall():
        payload = json.loads(row["payload"])
        file = payload["target_file"]
        if file not in core_gov.HOT_LIMITS:
            raise ValueError("invalid hot intent target")
        path = allowed_path(runtime / file)
        if str(path) != row["path"] or row["path"] != payload["path"]:
            raise PermissionError("hot intent points outside sandbox runtime")
        with core_gov._hot_lock(path):
            current = core_gov._read_hot(path)
            state = core_gov._hot_state(*current)
            if state == (payload["exists_after"], payload["after_sha256"]):
                _publish(conn, path, row["id"], payload, current[1], replace=False)
            elif state == (payload["existed_before"], payload["before_sha256"]):
                with transaction(conn):
                    conn.execute("UPDATE hot_write_intents SET state='aborted' WHERE id=?", (row["id"],))
            else:
                raise RuntimeError("hot write recovery conflict")


def propose(conn, path, new_text, rationale, *, actor, expected=core_gov._UNSET):
    path = allowed_path(path)
    if path.name not in core_gov.HOT_LIMITS or security.contains_credential(new_text, rationale):
        raise ValueError("invalid hot proposal")
    with core_gov._hot_lock(path):
        exists, current = core_gov._read_hot(path)
        digest = core_gov._hot_state(exists, current)[1]
        if expected is not core_gov._UNSET and expected != (digest if exists else None):
            raise ValueError("file_sha256_mismatch")
        data = new_text.encode("utf-8")
        protected = bool(core_gov._protected_hot_entries(current) - core_gov._protected_hot_entries(data))
        if protected and actor != "user":
            raise PermissionError("correction_invariant_violated")
        unified_diff = core_gov._hot_diff(current, data, path.name)
        proposal = {"id": f"hp_{uuid4().hex}", "target_file": path.name, "rationale": rationale,
                    "base_sha256": digest, "unified_diff": unified_diff,
                    "current_bytes": len(current), "projected_bytes": len(data), "byte_delta": len(data) - len(current),
                    "limit_bytes": core_gov.HOT_LIMITS[path.name], "status": "pending", "created_at": core_io.now(),
                    "actor": actor, "canonical_path": str(path), "existed_before": int(exists)}
        with transaction(conn):
            record = {**proposal, "proposed_text": new_text}
            conn.execute(f"INSERT INTO hot_proposals({','.join(record)}) VALUES({','.join('?' for _ in record)})",
                         tuple(record.values()))
            core_db.oplog(conn, "hot_propose", path.name, {"proposal_id": proposal["id"]})
        core_gov._sync_proposals_mirror(conn)
        return {**proposal, "requires_correction_confirmation": protected}


def apply(conn, runtime, proposal_id, confirm):
    row = conn.execute("SELECT * FROM hot_proposals WHERE id=? AND status='pending'", (proposal_id,)).fetchone()
    if not row or row["target_file"] not in core_gov.HOT_LIMITS:
        raise ValueError("proposal must be pending")
    path = allowed_path(runtime / row["target_file"])
    if str(path) != row["canonical_path"] or row["existed_before"] is None:
        raise ValueError("proposal must target the sandbox runtime")
    with core_gov._hot_lock(path):
        before = core_gov._read_hot(path)
        if core_gov._hot_state(*before) != (bool(row["existed_before"]), row["base_sha256"]):
            raise ValueError("base_sha256_mismatch")
        data = row["proposed_text"].encode("utf-8")
        if len(data) > core_gov.HOT_LIMITS[path.name] or security.contains_credential(row["proposed_text"]):
            raise ValueError("invalid hot patch")
        if core_gov._protected_hot_entries(before[1]) - core_gov._protected_hot_entries(data) and (row["actor"] != "user" or not confirm):
            raise PermissionError("correction_requires_confirm")
        path.parent.mkdir(parents=True, exist_ok=True)
        _change(conn, path, before=before, after=(True, data),
                payload={"op": "hot_patch", "proposal_id": proposal_id, "target_file": path.name})
        return {"ok": True, "proposal_id": proposal_id, "target_file": path.name, "applied_bytes": len(data)}


def restore_target(conn, kind, key):
    def check(*paths):
        for path in paths:
            source = core_io.norm_source_path(path or "").partition("#")[0]
            if excluded(source) or excluded(path):
                raise PermissionError("excluded source")

    from .privacy_guard import permanently_forgotten
    column = {"memory":"mem_id","correction":"mem_id","chunk":"chunk_id","doc":"source"}.get(kind)
    if column and permanently_forgotten(conn,target_key=key,**{column:key}):
        raise PermissionError("permanently_forgotten")
    check(key)
    if kind == "doc" or kind == "chunk" and "#" in key:
        key = core_io.norm_source_path(key)
    ledger = core_gov._find_ledger_target(conn, kind, key)
    target = core_gov._ledger_record(ledger) if ledger else core_gov._target(conn, kind, key)
    check(target["source_path"], target["target_key"])
    mids, cids = core_gov._members(conn, target)
    for cid in cids:
        row = conn.execute("SELECT source,mem_id FROM chunks WHERE id=?", (cid,)).fetchone()
        check(row["source"])
        if row["mem_id"] is not None:
            mids.add(row["mem_id"])
    for mid in mids:
        row = conn.execute("SELECT source_path FROM memories WHERE id=?", (mid,)).fetchone()
        if row:
            check(row["source_path"])
    if (permanently_forgotten(conn,target_key=target["target_key"])
            or any(permanently_forgotten(conn,mem_id=x) for x in mids)
            or any(permanently_forgotten(conn,chunk_id=x) for x in cids)):
        raise PermissionError("permanently_forgotten")
    source = target["source_path"]
    if source:
        doc = conn.execute("SELECT abs_path FROM docs WHERE source=?", (source,)).fetchone()
        if doc:
            check(doc["abs_path"])
    return ledger, mids, cids


def release_retire_barrier(conn,ledger,mids,cids):
    """Remove temporary B1 digests only, regardless of which restore key the caller used."""
    from .privacy_guard import digest
    target = ledger["target_type"]
    refs = set()
    if target=="memory":
        refs.add(("mem_id",ledger["target_key"]))
    if target=="doc":
        refs.add(("source",ledger["source_path"]))
    if target=="chunk":
        for cid in cids:
            refs.add(("chunk_id",cid))
            row = conn.execute("SELECT mem_id,source FROM chunks WHERE id=?",(cid,)).fetchone()
            if row and not row[0]:
                refs.add(("source",row[1]))
    for mid in mids:
        if conn.execute("SELECT 1 FROM memories WHERE id=? AND status='live'",(mid,)).fetchone():
            refs.add(("mem_id",mid))
    conn.executemany("DELETE FROM meta WHERE k=?", [("forgot:"+digest(k,v),) for k,v in refs])


def rollback(conn, runtime, op_id, confirm):
    from .privacy_guard import permanently_forgotten
    if permanently_forgotten(conn,oplog_id=op_id):
        raise PermissionError("permanently_forgotten")
    row = conn.execute("SELECT * FROM oplog WHERE id=?", (op_id,)).fetchone()
    if not row:
        raise LookupError("oplog entry unavailable")
    payload = json.loads(row["payload"] or "{}")
    if row["op"] in ("manual_retire", "retire"):
        with transaction(conn):
            ledger, mids, cids = restore_target(conn, payload["target_type"], payload["target_key"])
            if not ledger or not ledger["active"] or ledger["event_version"] != payload.get("ledger_version"):
                raise LookupError("rollback_conflict: retirement version unavailable")
            result = core_gov._unretire(conn, ledger, reason=f"rollback_op:{op_id}", actor="user")
            release_retire_barrier(conn,ledger,mids,cids)
            core_db.oplog(conn, "rollback", row["target"], {"target_op_id": op_id, "result": result})
        return {"ok": True, "rolled_back_op": op_id, "detail": result}
    if row["op"] != "hot_patch":
        raise ValueError("oplog operation cannot be rolled back")
    if payload.get("before_redacted"):
        raise ValueError("rollback_blocked_forbidden_char")
    if payload.get("target_file") not in core_gov.HOT_LIMITS or "intent_id" not in payload:
        raise ValueError("legacy hot patch has no rollback state")
    path = allowed_path(runtime / payload["target_file"])
    if str(path) != payload["path"]:
        raise PermissionError("hot rollback outside sandbox")
    with core_gov._hot_lock(path):
        latest = conn.execute("SELECT MAX(id) FROM hot_write_intents WHERE path=? AND state='done'",
                              (str(path),)).fetchone()[0]
        before = core_gov._read_hot(path)
        after = bool(payload["existed_before"]), payload["before_text"].encode("utf-8")
        if (latest != payload["intent_id"] or core_gov._hot_state(*before) != (payload["exists_after"], payload["after_sha256"])
                or core_gov._hot_state(*after)[1] != payload["before_sha256"]):
            raise ValueError("rollback_conflict: hot file version changed")
        if core_gov._protected_hot_entries(before[1]) - core_gov._protected_hot_entries(after[1]) and not confirm:
            raise PermissionError("correction_requires_confirm")
        _change(conn, path, before=before, after=after,
                payload={"op": "rollback", "target_file": path.name, "target_op_id": op_id})
        return {"ok": True, "rolled_back_op": op_id, "target_file": path.name}
