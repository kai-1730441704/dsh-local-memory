"""Reconcile one hot document inside the caller's SQLite write transaction."""

import json
import re
import time

from .core import db as core_db, governance as core_gov, ingest, io as core_io, markdown_chunk, text as core_text
from .policy import TECHNICAL, private_text
from .schema import KINDS, PROTECTED, RETENTION, encode


def _entry(conn, source, text, previous, manual):
    from .privacy_guard import permanently_forgotten
    if permanently_forgotten(conn,source=source,body=core_text.norm_ws(text)):
        return None
    # Hot edits are exact replacements. A fuzzy merge can keep the previous
    # summary or borrow a memory owned by the other hot file.
    if text in previous:
        row = previous[text]
        if row["status"] == "retired":
            # Restore the original identity and its dynamics on rollback. Only
            # rows removed by a hot rewrite are eligible for this transition.
            conn.execute("UPDATE memories SET status='live',meta=json_remove(meta,'$.hot_removed'),"
                         "updated_at=? WHERE id=?", (core_io.now(), row["id"]))
        return row
    kind = "correction" if ingest.is_correction_entry(text) else core_text.classify_kind(text)
    if kind not in KINDS:
        kind = "fact"
    subject, body = core_text.guess_subject(text), core_text.summarize_body(text)
    path = f"{source}#{subject}"
    privacy = "private" if private_text(text) or core_text.is_private_text(text) else "normal"
    zone = "private" if privacy == "private" else "work" if TECHNICAL.search(text) else "global"
    digest = core_text.sha1_text(f"{kind}|{subject}|{core_text.norm_ws(body)}")
    # Match both identities that the baseline importer records for manual edits.
    correction = core_gov.is_correction_row({"kind": kind, "subject": subject, "body": body, "detail": text})
    alternate = core_text.sha1_text(core_gov._json([digest, privacy, text if correction else None]))
    if (path, digest) in manual or (path, alternate) in manual:
        return None
    retention = "L_pinned" if kind in PROTECTED else "T1_7d" if kind == "state" else "L_long"
    prior = core_text.KIND_PRIOR.get(kind, 1.0)
    stamp = core_io.now()
    mid = conn.execute(
        "INSERT INTO memories(id,kind,subject,body,detail,importance,salience,source_path,source_kind,"
        "privacy,created_at,updated_at,content_hash,meta,tier,zone,write_actor,retention_tier) "
        "VALUES(?,?,?,?,?,?,?,?,'hot',?,?,?,?,?,'L0_hot',?,'hot_sync',?)",
        (core_db.next_row_id(conn,"memories"),kind, subject, body, text, core_text.guess_importance(text, kind), prior, path, privacy, stamp, stamp,
         digest, encode({"kind_prior": prior}), zone, retention),
    ).lastrowid
    return conn.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()


def reindex(conn, path, data):
    source = f"runtime/{path.name}"
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    # Use the same boundaries as the hot-file correction guard. Even a short
    # explicit edit is searchable, unlike the bulk importer's eight-character cutoff.
    entries = dict.fromkeys(part.strip() for part in re.split(r"(?m)^[^\S\n]*§[^\S\n]*$", text) if part.strip())
    old_rows = ingest._source_memories(conn, source, live_only=False)
    previous = {row["detail"]: row for row in old_rows
                if row["status"] == "retired" and json.loads(row["meta"] or "{}").get("hot_removed")}
    previous.update((row["detail"], row) for row in old_rows if row["status"] == "live")
    manual = {tuple(json.loads(row[0])) for row in conn.execute(
        "SELECT manual_origin FROM memories WHERE manual_origin IS NOT NULL")}
    memories = {entry: _entry(conn, source, entry, previous, manual) for entry in entries}
    keep = {row["id"] for row in memories.values() if row}
    # Remove stale FTS, edges, parent links and vectors before reusing chunk keys.
    stale = [cid for cid, mid in conn.execute("SELECT id,mem_id FROM chunks WHERE source=?", (source,))
             if mid not in keep]
    core_gov.cascade_retire_chunk_ids(conn, stale, reason="hot_rewrite", delete_chunks=True)
    for row in old_rows:
        if row["status"] == "live" and row["id"] not in keep:
            # A legacy import could share one memory between the two hot files.
            # Keep that memory available for any remaining linked document.
            conn.execute("UPDATE memories SET status='retired',updated_at=?,"
                         "meta=json_set(COALESCE(NULLIF(meta,''),'{}'),'$.hot_removed',1) "
                         "WHERE id=? AND NOT EXISTS (SELECT 1 FROM chunks WHERE mem_id=memories.id)",
                         (core_io.now(), row["id"]))

    records, chunks = [], set()
    now = time.time()
    for index, (entry, row) in enumerate(memories.items()):
        if row is None:
            continue
        mid, retention = row["id"], row["retention_tier"]
        half, days, _ = RETENTION[retention]
        conn.execute("UPDATE memories SET tier='L0_hot',write_actor='hot_sync' WHERE id=?", (mid,))
        conn.execute("INSERT OR IGNORE INTO memory_dynamics(mem_id,retention_tier,half_life_days,"
                     "last_reinforced_at,expires_at,write_actor) VALUES(?,?,?,?,?,'hot_sync')",
                     (mid, retention, half, now, now + days * 86400 if days else None))
        clauses = ingest.split_hot_clauses(entry)
        drafts = []
        for clause in clauses if len(clauses) > 1 else [entry]:
            if len(clause) > core_text.MAX_CHUNK_CHARS:
                drafts.extend(markdown_chunk.chunk_text(clause))
            else:
                drafts.append(core_text.ChunkDraft(row["subject"], clause))
        parts = []
        chunk_kind = row["kind"] if row["kind"] in KINDS else "fact"
        for draft, number, total in ingest.with_siblings(drafts):
            cid = ingest.insert_chunk(conn, source=source, heading=draft.heading or row["subject"],
                                 text=draft.text, mtime=core_io.now(), privacy=row["privacy"], mem_id=mid,
                                 chunk_index=number, chunk_total=total)
            conn.execute("UPDATE chunks SET tier='L0_hot',kind=?,zone=?,write_actor='hot_sync',"
                         "retention_tier=? WHERE id=?", (chunk_kind, row["zone"], retention, cid))
            parts.append({"id": cid, "text": draft.text})
            chunks.add(cid)
        records.append({"idx": index, "mem_id": mid, "text": entry, "rows": parts})
    obsolete = [cid for cid, in conn.execute("SELECT id FROM chunks WHERE source=?", (source,)) if cid not in chunks]
    core_gov.cascade_retire_chunk_ids(conn, obsolete, reason="hot_rechunk", delete_chunks=True)
    ingest.apply_paragraph_supersede(conn, source, records)
    if conn.execute("SELECT 1 FROM retire_ledger WHERE active=1 LIMIT 1").fetchone():
        core_gov.apply_retire_ledger_on_ingest(conn)
    conn.execute("""
        WITH roots AS (
            SELECT id, MIN(id) OVER (PARTITION BY COALESCE(section_prefix,'')) AS root
            FROM chunks WHERE source=? AND status='live'
        )
        UPDATE chunks SET parent_id=(SELECT NULLIF(root,id) FROM roots WHERE roots.id=chunks.id)
        WHERE source=?
    """, (source, source))
    # The schema's vector_revision triggers invalidate cached vectors on chunk changes.
    conn.execute("DELETE FROM docs WHERE source=?", (source,))
    return conn.execute("SELECT count(*),COALESCE(sum(n_chars),0) FROM chunks WHERE source=? AND status='live'",
                        (source,)).fetchone()
