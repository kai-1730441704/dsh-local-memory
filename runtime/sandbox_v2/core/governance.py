"""Retirement ownership, correction protection and hot-file metadata."""
import difflib
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from itertools import batched
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from . import db, io, text
from ..migrations.statements import CTX

HOT_LIMITS = {"USER.md": 8192, "MEMORY.md": 17408}
_UNSET = object()
_CORRECTION = re.compile("correction|〔教训·勿再犯〕|禁令|绝不|永不|不许|铁律|硬规则")
_CONTEXT = re.compile("旧规矩|原来的?|之前|以前|旧版|旧的|原话")


def is_correction_entry(entry):
    strong = re.search("作废|已废弃|整条废弃|已撤销|撤回|废掉|删掉这条|废弃了", entry)
    return bool(strong or _CONTEXT.search(entry) and re.search("改为|改成|不默认|不再", entry))


def is_correction_row(row):
    data = dict(row) if row is not None else {}
    label = data.get("kind") or data.get("mem_kind") or ""
    return str(label).lower() == "correction" or any(
        _CORRECTION.search(str(data.get(field) or "")) for field in ("subject", "body", "detail", "text"))


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _digest(values):
    return text.sha256_text(_json(values))


def legacy_manual_id(row):
    data = dict(row)
    if data.get("manual_id"):
        return data["manual_id"]
    source = io.norm_source_path(data.get("source_path"))
    if re.match(r"^sidebar(?:[#/]|\Z)", source):
        seed = ["sidebar", source, data.get("content_hash"), *[data[key] for key in ("kind", "subject", "body")]]
        return uuid5(NAMESPACE_URL, _json(seed)).hex
    return None


def _memory_identity(row):
    if key := legacy_manual_id(row):
        return "manual:" + key
    return row["content_hash"] or _digest([row[field] for field in ("source_path", "kind", "subject", "body")])


def _chunk_identity(row):
    body_hash = text.sha256_text(text.norm_ws(row["text"] or ""))
    return io.norm_source_path(row["source"]) + "#" + body_hash


def _memory_version(row):
    return _digest([row[key] for key in "kind subject body detail privacy".split()])


def _chunk_version(row):
    return _digest([row[key] for key in "source heading_full text privacy".split()])


def _version(kind, row):
    if kind == "chunk":
        return kind, _chunk_identity(row), _chunk_version(row)
    return kind, _memory_identity(row), _memory_version(row)


def _corrections(conn):
    protected = set()
    for row in conn.execute("SELECT * FROM memories WHERE status = 'live'"):
        if is_correction_row(row):
            protected.add(row["id"])
            yield row["id"], _version("memory", row)
    for row in conn.execute("SELECT * FROM chunks WHERE status = 'live'"):
        if row["mem_id"] in protected or is_correction_row(row):
            yield row["id"], _version("chunk", row)


def correction_snapshot(conn):
    return {token for _, token in _corrections(conn)}


def correction_versions_for(conn, *, memory_ids=(), chunk_ids=()):
    wanted = {"memory": set(memory_ids), "chunk": set(chunk_ids)}
    return {token for key, token in _corrections(conn) if key in wanted[token[0]]}


def check_correction_invariant(before, after, *, confirmed=()):
    lost = before.difference(after, confirmed)
    if lost:
        raise RuntimeError(f"correction_invariant_violated: {sorted(lost)[:8]}")
    return dict(ok=True, before=len(before), after=len(after))


def memory_has_protected_content(conn, row):
    if is_correction_row(row):
        return True
    chunks = conn.execute("SELECT text FROM chunks WHERE mem_id = ?", (row["id"],))
    return any(map(is_correction_row, chunks))


def _batches(ids, size=300):
    yield from map(list, batched(sorted(set(ids)), size))


def cascade_retire_chunk_ids(conn, chunk_ids, *, reason="manual_retire", delete_chunks=False,
                             preserve_ledger_ownership=False):
    total = 0
    has_vdirty = None
    for keys in _batches(chunk_ids):
        if has_vdirty is None:
            has_vdirty = bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vector_dirty'").fetchone()
            )
        total += len(keys)
        group = f"IN ({db.slots(keys)})"
        conn.execute(f"DELETE FROM chunks_fts WHERE rowid {group}", keys)
        conn.execute(f"DELETE FROM vectors WHERE chunk_id {group}", keys)
        if has_vdirty:
            conn.execute(
                f"INSERT INTO vector_dirty(chunk_id,backend,reason,updated_at) "
                f"SELECT e.dst_id, ?, 'turn_next', unixepoch() FROM edges e "
                f"JOIN chunks ch ON ch.id = e.dst_id "
                f"WHERE e.src_id {group} AND e.type = 'turn_next' AND e.dst_id NOT {group} AND ch.status = 'live' "
                f"ON CONFLICT DO UPDATE SET reason=excluded.reason, updated_at=excluded.updated_at",
                [CTX, *keys, *keys],
            )
        conn.execute(f"DELETE FROM edges WHERE src_id {group} OR dst_id {group}", keys * 2)
        conn.execute(f"UPDATE chunks SET parent_id = NULL WHERE parent_id {group}", keys)
        if not preserve_ledger_ownership:
            conn.execute(f"DELETE FROM governance_retired WHERE entity = 'chunk' AND row_id {group}", keys)
        if delete_chunks:
            conn.execute(f"DELETE FROM chunks WHERE id {group}", keys)
        else:
            conn.execute(f"UPDATE chunks SET status='retired' WHERE status IS NOT 'retired' AND id {group}", keys)
            conn.execute(f"UPDATE chunks SET parent_id=NULL WHERE parent_id IS NOT NULL AND id {group}", keys)
    return total


def record_supersession(conn, old, new_id, identifier, reason):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'supersession_links'").fetchone():
        return False
    conn.execute("INSERT OR IGNORE INTO supersession_links (old_mem_id, new_mem_id, old_identifier, reason) "
                 "VALUES (?, ?, ?, ?)", (old["id"], new_id, identifier, reason))
    return (old["tier"] == "L0_hot" or old["retention_tier"] == "L_pinned" or old["kind"] in {"boundary", "correction"}
            or old["write_actor"] in {"seed", "user", "hot_sync"} or memory_has_protected_content(conn, old))


def _memory(conn, key):
    return conn.execute("SELECT * FROM memories WHERE id = ?", (key,)).fetchone()


def _chunk(conn, key):
    return conn.execute("SELECT * FROM chunks WHERE id = ?", (key,)).fetchone()


def _release(conn, kind, key):
    conn.execute("DELETE FROM governance_retired WHERE entity = ? AND row_id = ?", (kind, key))


def retire_memory_automatically(conn, mid, reason, *, superseded_by=None):
    record = _memory(conn, mid)
    if record is None or superseded_by and record_supersession(conn, record, superseded_by, record["subject"], reason):
        return 0
    if memory_has_protected_content(conn, record):
        raise PermissionError("correction_requires_confirm")
    _release(conn, "memory", mid)
    conn.execute("UPDATE memories SET status = 'retired', superseded_by = ?, updated_at = ? WHERE id = ?",
                 (superseded_by, io.now(), mid))
    ids = (key for key, in conn.execute("SELECT id FROM chunks WHERE mem_id = ?", (mid,)))
    retired = cascade_retire_chunk_ids(conn, ids, reason=reason)
    db.oplog(conn, "memory_retire", f"memory:{mid}", dict(why=reason, chunks=retired))
    return retired


def _fts_source(row):
    title = row["heading"] or ""
    if row["fts_demark"]:
        title += " " + text.demark_heading(row["heading_full"])
    elif row["index_heading"]:
        title += " " + row["index_heading"]
    return row["text"] or "", title


def index_chunk(conn, row):
    key = row["id"]
    conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (key,))
    conn.execute("INSERT INTO chunks_fts (rowid, text, heading) VALUES (?, ?, ?)",
                 (key, *map(text.fts_segment, _fts_source(row))))


def rebuild_fts(conn):
    conn.execute("DELETE FROM chunks_fts")
    for chunk in conn.execute("SELECT * FROM chunks WHERE status = 'live'"):
        index_chunk(conn, chunk)


def backfill_parents(conn):
    conn.execute("""WITH sections AS (
        SELECT id, CASE WHEN status = 'live' THEN nullif(min(CASE WHEN status = 'live' THEN id END)
            OVER (PARTITION BY source, ifnull(section_prefix,'')), id) END AS root
        FROM chunks WHERE parent_id IS NOT NULL OR status = 'live')
        UPDATE chunks SET parent_id = sections.root FROM sections
        WHERE chunks.id = sections.id AND chunks.parent_id IS NOT sections.root""")
    return conn.execute("SELECT count(parent_id) FROM chunks").fetchone()[0]


def _ledger_record(row):
    result = dict(row)
    result["meta"] = json.loads(result.pop("meta_json") or "{}")
    return result


def _chunk_matches(row, hashes):
    return row["content_hash"] in hashes or _chunk_identity(row).rsplit("#", 1)[1] in hashes


def _target(conn, target_type, target_key):
    kind = target_type.strip().lower()
    key = str(target_key).strip()
    if kind == "doc":
        source = io.norm_source_path(key)
        if not source:
            raise ValueError("empty document target")
        return dict(source_path=source, target_key=source, target_type=kind, meta={}, content_hash=None)
    if kind == "chunk":
        if key.isdecimal():
            row = _chunk(conn, int(key))
        else:
            if "#" not in key:
                raise ValueError("chunk target must contain a source and digest")
            path, digest = key.rsplit("#", 1)
            candidates = conn.execute("SELECT * FROM chunks WHERE source = ? ORDER BY id", (io.norm_source_path(path),))
            row = next((chunk for chunk in candidates if _chunk_matches(chunk, {digest})), None)
        if row is None:
            raise ValueError(f"chunk target unavailable: {key}")
        identity = _chunk_identity(row)
        source, digest = identity.rsplit("#", 1)
        return dict(target_type=kind, source_path=source, content_hash=digest, target_key=identity,
                    meta=dict(chunk_sha1=row["content_hash"]))
    if kind not in {"correction", "memory"}:
        raise ValueError(f"unsupported target type: {target_type}")
    if key.isdecimal():
        filters = [("id", int(key))]
    elif key.startswith("manual:"):
        filters = [("manual_id", key[7:])]
    else:
        filters = [("content_hash", key), ("subject", key)]
    for column, value in filters:
        rows = conn.execute(f"SELECT * FROM memories WHERE {column} = ? LIMIT 2", (value,)).fetchall()
        if rows:
            break
    if len(rows) != 1:
        raise ValueError(f"memory target missing or ambiguous: {key}")
    record = rows[0]
    meta = {name: record[name] for name in ("subject", "body", "kind")}
    return dict(target_type="memory", target_key=_memory_identity(record), content_hash=record["content_hash"],
                source_path=record["source_path"], meta=dict(manual_id=legacy_manual_id(record), **meta))


def _members(conn, target):
    kind, key, meta = (target[name] for name in ("target_type", "target_key", "meta"))
    if kind == "doc":
        return set(), {cid for cid, in conn.execute("SELECT id FROM chunks WHERE source = ?", (key,))}
    if kind == "chunk":
        path, _, digest = key.rpartition("#")
        hashes = set(filter(None, [digest, target["content_hash"], meta.get("chunk_sha1")]))
        chunks = conn.execute("SELECT * FROM chunks WHERE source = ?", (target["source_path"] or path,))
        return set(), {row["id"] for row in chunks if _chunk_matches(row, hashes)}
    if kind != "memory":
        raise ValueError(f"unsupported ledger target type: {kind}")
    if meta.get("manual_id") or key.startswith("manual:"):
        rows = conn.execute("SELECT id FROM memories WHERE manual_id = ?", (meta.get("manual_id") or key[7:],))
    else:
        rows = conn.execute("""SELECT id FROM memories WHERE content_hash = ? OR
            (subject = ? AND body = ? AND (kind = ? OR ? IS NULL))""",
            (target["content_hash"] or key, meta.get("subject"), meta.get("body"), meta.get("kind"), meta.get("kind")))
    mids = {mid for mid, in rows}
    cids = {cid for group in _batches(mids) for cid, in conn.execute(
        f"SELECT id FROM chunks WHERE mem_id IN ({db.slots(group)})", group)}
    return mids, cids


def _active_members(conn):
    memories, chunks = set(), set()
    totals = dict(doc=0, chunk=0, memory=0)
    for event in conn.execute("SELECT * FROM retire_ledger WHERE active = 1"):
        mids, cids = _members(conn, _ledger_record(event))
        memories |= mids
        chunks |= cids
        kind = event["target_type"]
        totals[kind] += len(mids if kind == "memory" else cids)
    return memories, chunks, totals


def _apply_causes(conn):
    blocked, hidden, stats = _active_members(conn)
    owned = set(map(tuple, conn.execute("SELECT entity,row_id FROM governance_retired")))
    claim = "INSERT OR IGNORE INTO governance_retired VALUES (?, ?)"
    for mid, status in conn.execute("SELECT id,status FROM memories").fetchall():
        if mid in blocked:
            if status != "live":
                continue
            conn.execute(claim, ("memory", mid))
            state = "retired"
        elif ("memory", mid) in owned:
            _release(conn, "memory", mid)
            state = "live"
        else:
            if status != "live":
                blocked.add(mid)
            continue
        conn.execute("UPDATE memories SET status = ?, updated_at = ? WHERE id = ?", (state, io.now(), mid))
    retired, restored = [], []
    for cid, mid, status in conn.execute("SELECT id,mem_id,status FROM chunks"):
        if cid in hidden or mid in blocked:
            retired.append(cid)
            if status == "live":
                conn.execute(claim, ("chunk", cid))
        elif ("chunk", cid) in owned:
            restored.append(cid)
    cascade_retire_chunk_ids(conn, retired, preserve_ledger_ownership=True)
    for cid in restored:
        _release(conn, "chunk", cid)
        conn.execute("UPDATE chunks SET status = 'live' WHERE id = ?", (cid,))
        index_chunk(conn, _chunk(conn, cid))
    return stats, restored


def apply_retire_ledger_on_ingest(conn):
    stats, _ = _apply_causes(conn)
    return stats


def _find_ledger_target(conn, target_type, target_key):
    kind = "memory" if target_type == "correction" else target_type
    key = io.norm_source_path(target_key) if kind == "doc" else str(target_key)
    lookup = "SELECT * FROM retire_ledger WHERE target_type = ? AND target_key = ?"
    event = conn.execute(lookup, (kind, key)).fetchone()
    if event is None:
        canonical = _target(conn, kind, key)
        event = conn.execute(lookup, (kind, canonical["target_key"])).fetchone()
    return event


def _keys(target):
    return {field: target[field] for field in ("target_type", "target_key")}


def _retire_preview(conn, target):
    mids, cids = _members(conn, target)
    versions, protected = [], False
    for mid in sorted(mids):
        record = _memory(conn, mid)
        versions.append((*_version("memory", record), record["status"]))
        protected |= memory_has_protected_content(conn, record)
    for cid in sorted(cids):
        chunk = _chunk(conn, cid)
        versions.append((*_version("chunk", chunk), chunk["status"]))
        protected |= is_correction_row(chunk)
        if chunk["mem_id"] is not None and (record := _memory(conn, chunk["mem_id"])) is not None:
            protected |= is_correction_row(record)
            versions.append((*_version("linked", record), record["status"]))
    keys = tuple(_keys(target).values())
    prior = conn.execute("SELECT event_version FROM retire_ledger WHERE target_type = ? AND target_key = ?", keys).fetchone()
    revision = _digest([db.index_generation(conn), *keys, prior[0] if prior else None, sorted(versions)])
    return mids, cids, protected, revision


def retire_preview(conn, *, target_type, target_key):
    record = _target(conn, target_type, target_key)
    *_, protected, revision = _retire_preview(conn, record)
    return dict(**_keys(record), requires_confirmation=protected, target_revision=revision)


def _write_retire_op(conn, target, *, reason, actor, active, superseded_by=None):
    keys, version = _keys(target), uuid4().hex
    event = dict(source_path=target["source_path"], content_hash=target["content_hash"], retired_at=io.now(),
                 retired_reason=reason, actor=actor, superseded_by=superseded_by, active=int(active),
                 meta_json=_json(target["meta"]), event_version=version)
    columns = keys | event
    assignments = ", ".join(f"{name}=excluded.{name}" for name in event)
    conn.execute(f"INSERT INTO retire_ledger ({','.join(columns)}) VALUES ({db.slots(columns)}) "
                 f"ON CONFLICT(target_type,target_key) DO UPDATE SET {assignments}", tuple(columns.values()))
    op = "manual_retire" if active else "manual_unretire"
    db.oplog(conn, op, ":".join(keys.values()), dict(**keys, ledger_version=version, reason=reason, actor=actor))
    return version


def retire_target(conn, *, target_type, target_key, reason="manual_retire", actor="user",
                  confirm_correction=False, superseded_by=None, expected_revision=None):
    if not isinstance(confirm_correction, bool):
        raise ValueError("confirm_correction must be a JSON boolean")
    with db.transaction(conn):
        record = _target(conn, target_type, target_key)
        mids, cids, sensitive, revision = _retire_preview(conn, record)
        if expected_revision not in (None, revision):
            raise RuntimeError("retire_target_changed")
        if sensitive and not (confirm_correction and actor == "user"):
            raise PermissionError("correction_requires_confirm")
        snapshot = correction_snapshot(conn)
        allowed = correction_versions_for(conn, memory_ids=mids, chunk_ids=cids) if sensitive else set()
        version = _write_retire_op(conn, record, actor=actor, active=True, reason=reason, superseded_by=superseded_by)
        _apply_causes(conn)
        backfill_parents(conn)
        check_correction_invariant(snapshot, correction_snapshot(conn), confirmed=allowed)
    return dict(ok=True, **_keys(record), ledger_version=version, chunks_retired=len(cids))


def _unretire(conn, row, *, reason, actor):
    event = _ledger_record(row)
    version = _write_retire_op(conn, event, active=False, actor=actor, reason=reason)
    _, chunks = _apply_causes(conn)
    backfill_parents(conn)
    db.rebuild_edges(conn)
    return dict(ok=True, **_keys(event), ledger_version=version, restored_chunks=chunks)


def flush_retire_ledger(conn, *, path=None):
    if conn.in_transaction:
        raise RuntimeError("flush the retire mirror after commit")
    destination = path or io.companion_path(db.db_path(conn), "retire_ledger.jsonl")
    records = conn.execute("SELECT * FROM retire_ledger ORDER BY id ASC")
    content = "".join(_json({"v": 2, **_ledger_record(event)}) + "\n" for event in records).encode()
    if not destination.exists() or content != destination.read_bytes():
        io.atomic_write_bytes(destination, content)


def _hot_lock(path):
    folder = Path(tempfile.gettempdir(), "dsh-hot-locks")
    digest = text.sha256_text(os.path.normcase(os.fspath(path.resolve())))
    return io._file_lock(folder / f".hot-{digest}.lock")


def _read_hot(path):
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return False, b""
    content.decode()
    return True, content


def _hot_state(exists, data):
    return bool(exists), hashlib.sha256(data).hexdigest()


def _protected_hot_entries(data):
    normalized = re.sub(r"\r\n?", "\n", data.decode())
    sections = map(str.strip, re.split(r"^[^\S\n]*§[^\S\n]*$", normalized, flags=re.M))
    return Counter(text.sha256_text(part) for part in sections if _CORRECTION.search(part) or is_correction_entry(part))


def _hot_diff(before, after, name):
    def display(content):
        return [_json(line) for line in re.findall(r"[^\r\n]*(?:\r\n?|\n)|[^\r\n]+$", content.decode())]
    diff = difflib.unified_diff(display(before), display(after), "a/" + name, "b/" + name, lineterm="")
    return "\n".join(diff)


def _sync_proposals_mirror(conn):
    rows = conn.execute("""SELECT id, target_file, rationale, base_sha256, current_bytes, projected_bytes,
        byte_delta, limit_bytes, status, created_at, resolved_at, reject_reason, actor
        FROM hot_proposals ORDER BY created_at DESC LIMIT 200""")
    target = io.companion_path(db.db_path(conn), "hot_proposals.json")
    try:
        io.atomic_write_bytes(target, (_json(list(map(dict, rows))) + "\n").encode())
    except OSError:
        pass


def _audit_fts(conn, verified):
    successes = set()
    live = missing = wrong = 0
    rows = conn.execute("""SELECT c.text, c.heading, c.fts_demark, c.heading_full, c.index_heading, f.rowid, f.*
        FROM chunks c LEFT JOIN chunks_fts f ON c.id = f.rowid WHERE c.status = 'live'""")
    for row in rows:
        live += 1
        if row[5] is None:
            missing += 1
            continue
        source, indexed = _fts_source(row), row[6:]
        signature = None
        if verified is not None and all(isinstance(value, str) for value in source + indexed):
            signature = tuple(hashlib.sha256(value.encode()).digest() for value in source + indexed)
            if signature in verified:
                successes.add(signature)
                continue
        if tuple(map(text.fts_segment, source)) != indexed:
            wrong += 1
        elif signature:
            successes.add(signature)
    if verified is not None:
        verified.clear()
        verified.update(successes)
    return live, missing, wrong


def governance_audit(conn, *, verified_fts=None):
    vectors = "vectors v LEFT JOIN chunks c ON v.chunk_id = c.id "
    edges = "edges e LEFT JOIN chunks a ON e.src_id = a.id LEFT JOIN chunks b ON e.dst_id = b.id "
    checks = {
        "orphan_vectors": vectors + "WHERE c.id IS NULL",
        "retired_with_vectors": vectors + "WHERE c.status <> 'live'",
        "private_cloud_vectors": vectors + """LEFT JOIN memories m ON c.mem_id = m.id
            WHERE substr(v.backend, 1, 5) <> 'local' AND (c.privacy <> 'normal' OR m.privacy <> 'normal')""",
        "orphan_edges": edges + "WHERE a.id IS NULL OR b.id IS NULL",
        "retired_edges": edges + "WHERE a.id IS NOT NULL AND b.id IS NOT NULL AND (a.status <> 'live' OR b.status <> 'live')",
        "dangling_parents": """chunks c LEFT JOIN chunks p ON c.parent_id = p.id
            WHERE c.parent_id IS NOT NULL AND (p.id IS NULL OR c.id = p.id OR p.status <> 'live'
            OR c.status <> 'live' OR c.source IS NOT p.source OR ifnull(c.section_prefix,'') <> ifnull(p.section_prefix,''))""",
        "live_chunks_with_invalid_memory": """chunks c LEFT JOIN memories m ON c.mem_id = m.id
            WHERE c.mem_id IS NOT NULL AND c.status = 'live' AND (m.id IS NULL OR m.status <> 'live')""",
        "extra_fts": "chunks_fts f LEFT JOIN chunks c ON f.rowid = c.id WHERE c.id IS NULL OR c.status <> 'live'",
    }
    counts = {key: conn.execute("SELECT count(*) FROM " + source).fetchone()[0] for key, source in checks.items()}
    live, missing, wrong = _audit_fts(conn, verified_fts)
    counts.update(missing_fts=missing, wrong_fts_text=wrong)
    failures = [f"{name}={value}" for name, value in counts.items() if value]
    corrections = sum(map(is_correction_row, conn.execute("SELECT * FROM memories WHERE status = 'live'")))
    return dict(**counts, ok=not failures, issues=failures, live_chunks=live, correction_count=corrections,
                fts_rows=conn.execute("SELECT count(*) FROM chunks_fts").fetchone()[0],
                fts_mismatch=counts["extra_fts"] + missing + wrong,
                retire_ledger_active=conn.execute("SELECT count(*) FROM retire_ledger WHERE active = 1").fetchone()[0])
