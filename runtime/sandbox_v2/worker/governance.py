import time

from .. import dynamics_engine as dynamics, hot
from ..core import governance as core_gov, ingest, security, text as core_text
from ..core.worker_base import HOT_DIVIDER, HOT_SEPARATOR
from ..policy import private_text, turn_context
from ..schema import KINDS, PROTECTED, RETENTION, transaction


def retire_members(conn, kind, key, revision, confirm, reason):
    target = core_gov._target(conn, kind, key)
    mids, cids, protected, current = core_gov._retire_preview(conn, target)
    if revision != current:
        raise RuntimeError("retire_target_changed")
    if protected and not confirm:
        raise PermissionError("correction_requires_confirm")
    before = core_gov.correction_snapshot(conn)
    confirmed = core_gov.correction_versions_for(conn, memory_ids=mids, chunk_ids=cids) if protected else ()
    version = core_gov._write_retire_op(conn, target, reason=reason, actor="user", active=True)
    core_gov._apply_causes(conn)
    core_gov.backfill_parents(conn)
    core_gov.check_correction_invariant(before, core_gov.correction_snapshot(conn), confirmed=confirmed)

    if kind != "memory":
        for batch in core_gov._batches(cids):
            slots = ",".join("?" for _ in batch)
            mids.update(
                row[0]
                for row in conn.execute(
                    f"SELECT DISTINCT mem_id FROM chunks WHERE id IN ({slots}) AND mem_id IS NOT NULL",
                    batch,
                )
            )
    refs = {"mem_id": sorted(mids)}
    if kind == "doc":
        refs["source"] = target["source_path"]
    elif kind == "chunk":
        refs["chunk_id"] = sorted(cids)
    result = {
        "ok": True,
        "target_type": target["target_type"],
        "target_key": target["target_key"],
        "ledger_version": version,
        "chunks_retired": len(cids),
    }
    return result, mids, refs


def handle_memory_edit_or_create(self, params):
    if self._private(params):
        raise PermissionError("private_mode")
    text = self._text(params, "text")
    subject = self._text(params, "subject", "").strip() or core_text.guess_subject(text)
    if not text.strip():
        raise ValueError("text is required")
    if security.contains_credential(text, subject):
        raise ValueError("credential rejected")
    target = self._text(params, "target_type", "memory")
    if target in {"USER.md", "MEMORY.md", "hot", "user_md", "memory_md"}:
        filename = {"user_md": "USER.md", "memory_md": "MEMORY.md"}.get(target, target)
        filename = self._text(params, "target_file", "MEMORY.md") if filename == "hot" else filename
        path = self._hot_file_path(filename)
        exists, before = core_gov._read_hot(path)
        current = before.decode("utf-8")
        expected = core_gov._hot_state(exists, before)[1] if exists else None
        replace_all = self._bool(params, "replace_all")
        if not replace_all and HOT_DIVIDER.search(text.encode("utf-8")):
            raise ValueError("section text contains a section separator")
        if replace_all:
            if params.get("id") is not None:
                raise ValueError("invalid hot section ID or mode")
            if "file_sha256" not in params or params["file_sha256"] != expected:
                raise ValueError("file_sha256_mismatch")
            new_text = text
        elif params.get("id") is not None:
            if params.get("file_sha256") != expected:
                raise ValueError("file_sha256_mismatch")
            sections = self._hot_sections(before)
            for index, (start, end, _) in enumerate(sections):
                if params["id"] == f"hot:{filename}:{index}":
                    if (params.get("byte_start"), params.get("byte_end"), params.get("section_sha256")) != (
                        start,
                        end,
                        core_text.sha256_text(before[start:end].decode("utf-8")),
                    ):
                        raise ValueError("hot_section_mismatch")
                    new_text = (before[:start] + text.encode("utf-8") + before[end:]).decode("utf-8")
                    break
            else:
                raise ValueError("invalid hot section ID")
        else:
            if subject and not text.startswith("#"):
                text = "## " + " ".join(subject.split()) + "\n" + text
            new_text = current + (HOT_SEPARATOR.decode("utf-8") if current.strip() else "") + text + "\n"
        result = self.handle_hot_propose(
            {**params, "target_file": filename, "new_text": new_text, "file_sha256": expected}
        )
        return {**result, "mode": "proposal"}
    if target not in {"memory", "correction"}:
        raise ValueError("unsupported direct edit target")
    kind = self._text(params, "kind", "correction" if target == "correction" else "fact").strip()
    mid = revision = None
    if params.get("id") is not None:
        self._require_generation(params)
        mid = self._positive_id(params["id"], "id")
        revision = self._text(params, "edit_revision")
        if not revision:
            raise ValueError("edit_revision is required")
        old = self._conn.execute("SELECT kind,source_path FROM memories WHERE id=? AND status='live'", (mid,)).fetchone()
        if old is None:
            raise LookupError("memory is no longer live")
        if "kind" not in params:
            kind = old["kind"]
    if kind not in KINDS:
        raise ValueError("unknown memory kind")
    text = text.strip()
    from ..privacy_guard import permanently_forgotten
    if permanently_forgotten(self._conn, body=core_text.norm_ws(text)):
        raise PermissionError("permanently_forgotten")
    if dynamics.bare_reference(text):
        raise ValueError("unresolved reference")
    zone = "private" if private_text(f"{subject}\n{text}") else turn_context(text)[0]
    saved = ingest.write_manual_memory(
        self._conn,
        database=self.db_path,
        kind=kind,
        subject=subject,
        body=core_text.summarize_body(text),
        detail=text,
        importance=self._integer(params, "importance", 3, 1, 5),
        privacy="private" if zone == "private" else "normal",
        private_classifier=private_text,
        memory_id=mid,
        expected_revision=revision,
        confirm_correction=self._bool(params, "confirm_correction"),
    )
    mid = saved["memory_id"]
    row = self._conn.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
    tier = "L_pinned" if row["kind"] in PROTECTED else "T1_7d" if row["kind"] == "state" else "L_long"
    privacy = "private" if zone == "private" else row["privacy"]
    now = time.time()
    with transaction(self._conn):
        self._conn.execute(
            "UPDATE memories SET tier='L1_active',zone=?,write_actor='user',retention_tier=?,privacy=? WHERE id=?",
            (zone, tier, privacy, mid),
        )
        self._conn.execute(
            "UPDATE chunks SET tier='L1_active',kind=?,zone=?,write_actor='user',retention_tier=?,privacy=? WHERE mem_id=?",
            (row["kind"], zone, tier, privacy, mid),
        )
        if privacy == "private":
            self._conn.execute(
                "DELETE FROM vectors WHERE backend NOT LIKE 'local%' "
                "AND chunk_id IN (SELECT id FROM chunks WHERE mem_id=?)",
                (mid,),
            )
        self._conn.execute(
            "INSERT OR REPLACE INTO memory_dynamics(mem_id,retention_tier,half_life_days,"
            "last_reinforced_at,expires_at,write_actor) VALUES(?,?,?,?,?,'user')",
            (mid, tier, RETENTION[tier][0], now, dynamics.expiry(tier, now)),
        )
    self._dirty.set()
    self._backfill_due.set()
    self._wake.set()
    return {"ok": True, "mode": "direct", "id": str(mid), "result": saved, "epoch": self._bump_epoch()}


def handle_hot_propose(self, params):
    if self._private(params):
        raise PermissionError("private_mode")
    actor = self._text(params, "actor", "user")
    if actor not in ("agent", "user"):
        raise ValueError("invalid proposal actor")
    proposal = hot.propose(
        self._conn,
        self._hot_file_path(self._text(params, "target_file", "MEMORY.md")),
        self._text(params, "new_text"),
        self._text(params, "reason", ""),
        actor=actor,
        expected=params.get("file_sha256", core_gov._UNSET),
    )
    return {"ok": True, "proposal": self._proposal_dto(proposal), "epoch": self._bump_epoch()}


def handle_hot_apply(self, params):
    if self._private(params):
        raise PermissionError("private_mode")
    proposal_id = self._text(params, "proposal_id", params.get("id"))
    result = hot.apply(self._conn, self.hot_dir, proposal_id, self._bool(params, "confirm_correction"))
    self._backfill_due.set()
    self._model_wake.set()
    self._dirty.set()
    return {"ok": True, "result": result, "epoch": self._bump_epoch()}


def handle_oplog_rollback(self, params):
    op_id = self._positive_id(params.get("oplog_id", params.get("id")), "oplog_id")
    result = hot.rollback(self._conn, self.hot_dir, op_id, self._bool(params, "confirm_correction"))
    self._backfill_due.set()
    self._model_wake.set()
    self._dirty.set()
    self._notify_memory_updated()
    return {"ok": True, "result": result, "epoch": self._bump_epoch()}


def handle_memory_unretire(self, params):
    key = self._text(params, "target_key")
    target = self._text(params, "target_type", "memory")
    if target not in {"doc", "memory", "chunk", "correction"} or not key:
        raise ValueError("invalid restore target")
    with transaction(self._conn):
        ledger, mids, cids = hot.restore_target(self._conn, target, key)
        result = {"ok": True, "restored_chunks": []}
        if ledger and ledger["active"]:
            result = core_gov._unretire(
                self._conn,
                ledger,
                reason=self._text(params, "reason", "Restored from dsh-memory-panel"),
                actor="user",
            )
            hot.release_retire_barrier(self._conn, ledger, mids, cids)
            self._backfill_due.set()
    self._notify_memory_updated()
    self._wake.set()
    return {"ok": True, "result": result, "epoch": self._bump_epoch()}


def mark_protected_proposals(self, proposals):
    current = {}
    for item in proposals:
        filename = item["target_file"]
        if item["status"] != "pending" or filename not in core_gov.HOT_LIMITS:
            continue
        if filename not in current:
            _, data = core_gov._read_hot(self._hot_file_path(filename))
            current[filename] = core_gov._protected_hot_entries(data)
        proposed = item["proposed_text"].encode("utf-8")
        item["requires_correction_confirmation"] = bool(current[filename] - core_gov._protected_hot_entries(proposed))
