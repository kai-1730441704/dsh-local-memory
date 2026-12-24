"""Hot document ingestion and versioned sidebar memory catalog."""
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from quantities import quantities

from . import db, governance, io, security, text as lexical
from .governance import is_correction_entry
from .markdown_chunk import chunk_text

_INDEX = re.compile(r"第[一二三四五六七八九十百0-9]+\s*[次版卷轮回条]?|20\d{2}[-/年.]\d{1,2}(?:[-/月.]\d{1,2})?"
                    r"|\d{1,2}\s*月\s*\d{1,2}\s*[日号]|\d{1,2}:\d{2}")
_CHINESE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]{2,}")
_MEMORY = "kind subject body detail importance salience source_path source_kind privacy created_at updated_at use_count status content_hash meta".split()
_CHUNK = "source heading heading_full text mtime privacy chunk_index chunk_total status".split()


@dataclass
class Source:
    path: Path
    rel: str
    privacy: str
    source_kind: str


def upsert_doc(conn, src, sha1, n_chunks, n_chars):
    conn.execute("""REPLACE INTO docs (source, abs_path, mtime, sha1, n_chunks, privacy, n_chars, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", (src.rel, str(src.path), src.path.stat().st_mtime, sha1,
                                           n_chunks, src.privacy, n_chars, io.now()))


def _source_memories(conn, rel, *, live_only=True):
    live = " AND status = 'live'" if live_only else ""
    return conn.execute("SELECT * FROM memories WHERE manual_id IS NULL AND (source_path=? OR instr(source_path,?)=1)"
                        + live, (rel, rel + "#")).fetchall()


def with_siblings(drafts):
    if os.getenv("MEM_NO_SIB_INDEX"):
        return [(draft, 0, 1) for draft in drafts]
    groups = defaultdict(list)
    for draft in drafts:
        groups[draft.heading or ""].append(draft)
    return [(draft, position, len(group)) for group in groups.values() for position, draft in enumerate(group, 1)]


def insert_chunk(conn, *, source, heading, text, mtime, privacy, mem_id=None, heading_full=None,
                 chunk_index=0, chunk_total=1):
    if source.replace("\\", "/").casefold().startswith("skills/"):
        raise ValueError("DSH skills are outside the memory index")
    full = (heading if heading_full is None else heading_full) or source.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    title = lexical.clean_heading(heading) or lexical.clean_heading(full)
    index = " ".join(dict.fromkeys("".join(value.split()) for value in _INDEX.findall(full)))
    prefix = full.strip().rsplit(" > ", 1)[0] if os.getenv("MEM_OLD_PREFIX") else " > ".join(full.strip().split(" > ")[:2])
    digest = lexical.sha1_text(lexical.norm_ws(text))
    fields = dict(heading=title, heading_full=full, index_heading=index, section_prefix=prefix,
                  chunk_index=chunk_index, chunk_total=chunk_total, privacy=privacy,
                  fts_demark=int(bool(os.getenv("MEM_FTS_DEMARK"))))
    match = conn.execute("""SELECT id, privacy, heading FROM chunks WHERE source=?
        AND coalesce(heading_full, heading, '')=? AND content_hash=? ORDER BY id LIMIT 1""",
        (source, full, digest)).fetchone()
    if match:
        cid, previous, old_title = match
        fields["privacy"] = "private" if "private" in (privacy, previous) else "normal"
        if title != old_title or previous != fields["privacy"]:
            conn.execute("DELETE FROM vectors WHERE chunk_id = ?", (cid,))
        setters = ", ".join(f"{field}=?" for field in fields)
        conn.execute(f"UPDATE chunks SET mem_id=ifnull(mem_id,?), {setters} WHERE id=?", (mem_id, *fields.values(), cid))
    else:
        fields.update(id=db.next_row_id(conn, "chunks"), mem_id=mem_id, doc_id=None, source=source,
                      text=text, n_chars=len(text), mtime=mtime, content_hash=digest,
                      fts_text=lexical.fts_segment(text), created_at=io.now(), status="live")
        cid = conn.execute(f"INSERT INTO chunks ({','.join(fields)}) VALUES ({db.slots(fields)})",
                           tuple(fields.values())).lastrowid
    _VALID_CHUNK_KINDS = ("correction", "boundary", "preference", "howto", "fact", "episode",
                          "state", "relation")
    chunk = governance._chunk(conn, cid)
    if chunk["mem_id"] is not None and "kind" in chunk.keys():
        owner = conn.execute("SELECT kind FROM memories WHERE id = ?", (chunk["mem_id"],)).fetchone()
        if owner and owner[0] in _VALID_CHUNK_KINDS and owner[0] != chunk["kind"]:
            conn.execute("UPDATE chunks SET kind = ? WHERE id = ?", (owner[0], cid))
    if chunk["status"] == "live":
        governance.index_chunk(conn, chunk)
    return cid


def detect_conflict(old, new):
    negatives = "不许 不准 不要 不得 别 禁止 永不 绝不 严禁 never".split()
    return any((marker in old) != (marker in new) for marker in negatives) or quantities(old) != quantities(new)


def split_hot_clauses(entry, min_len=20):
    parts = []
    for group in re.split(r"(?=[①-⑳])", entry.strip()):
        if group.strip():
            clauses = [value.strip() for value in re.split("[；;]", group) if value.strip()]
            split = len(clauses) > 1 and min(map(len, clauses)) >= min_len
            parts.extend(clauses if split else [group.strip()])
    merged, prefix = [], ""
    for part in parts:
        if part.endswith((":", "：")) and len(part) <= 40:
            prefix += part
        elif not prefix and merged and len(part) < min_len:
            merged[-1] = merged[-1].rstrip("；;") + "；" + part
        else:
            merged.append(prefix + part)
            prefix = ""
    return [part for part in merged if len(part) >= 8]


def _anchors(entry):
    quoted, fallback = [], []
    for part in re.split(r"(?<=[。！？；;\n])", entry):
        if re.search("保留|仍然|不变|照旧|继续|有效", part) or not re.search("作废|废弃|撤销|撤回|旧规矩|删掉|不再|不默认|改为|改成", part):
            continue
        for value in re.findall(r'[「『“"]([^」』”"\n]{2,40})[」』”"]', part):
            if len(value.strip()) >= 2:
                quoted.append(value.strip())
                if match := _CHINESE.search(value):
                    quoted.append(match[0])
        if governance._CONTEXT.search(part):
            if match := _CHINESE.search(re.sub("旧规矩|原来|之前|以前|旧版|旧的", "", part)):
                fallback.append(match[0])
    return list(dict.fromkeys(quoted or fallback))


def _supersede(conn, source, older, replacement, anchors):
    mid = older["mem_id"]
    memory = governance._memory(conn, mid)
    if (not memory or memory["status"] != "live" or governance.legacy_manual_id(memory)
            or governance.memory_has_protected_content(conn, memory)):
        return 0, 0
    matched = [chunk for chunk in older["rows"] if any(term in chunk["text"] for term in anchors)
               and conn.execute("SELECT 1 FROM chunks WHERE id = ? AND mem_id = ? AND status = 'live'",
                                (chunk["id"], mid)).fetchone()]
    if not matched:
        return 0, 0
    identifier = next(term for term in anchors if any(term in chunk["text"] for chunk in matched))
    if governance.record_supersession(conn, memory, replacement, identifier, "paragraph_supersede"):
        return 0, 0
    log = dict(superseded_by_memory=replacement, source=source)
    for row in matched:
        governance.cascade_retire_chunk_ids(conn, [row["id"]], reason="paragraph_supersede")
        db.oplog(conn, "para_supersede", f"chunk:{row['id']}", log)
    original = memory["detail"] or ""
    remaining = "".join(piece for piece in re.split(r"(?<=[。！？；;])", original) if not any(key in piece for key in anchors))
    if remaining == original:
        return len(matched), 0
    try:
        meta = json.loads(memory["meta"] or "{}")
    except (TypeError, ValueError):
        meta = {}
    meta.setdefault("superseded_fragments", []).append(dict(by_memory=replacement, anchors=anchors[:4], source=source))
    meta.setdefault("original_detail", original)
    conn.execute("UPDATE memories SET detail = ?, meta = ?, updated_at = ? WHERE id = ?",
                 (remaining, json.dumps(meta, ensure_ascii=False), io.now(), mid))
    if len(remaining) < 40 or not conn.execute("SELECT 1 FROM chunks WHERE mem_id = ? AND status = 'live'", (mid,)).fetchone():
        governance.retire_memory_automatically(conn, mid, "paragraph_supersede", superseded_by=replacement)
    db.oplog(conn, "para_supersede_memory", f"memory:{mid}", log)
    return len(matched), 1


def apply_paragraph_supersede(conn, src_rel, entries):
    chunks = memories = 0
    for change in entries:
        if not is_correction_entry(change["text"]) or not (anchors := _anchors(change["text"])):
            continue
        for previous in entries:
            if previous["idx"] < change["idx"] and previous["mem_id"] != change["mem_id"]:
                removed, edited = _supersede(conn, src_rel, previous, change["mem_id"], anchors)
                chunks += removed
                memories += edited
    return dict(chunks_retired=chunks, memories_superseded=memories)


def _manual_path(database):
    return io.companion_path(database, "manual_memories.jsonl")


def _catalog_bytes(items):
    return b"".join(governance._json(items[key]).encode() + b"\n" for key in sorted(items))


def _read_catalog(path):
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return {}, None
    catalog = {}
    for number, line in enumerate(content.decode().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = record.get("id") if isinstance(record, dict) else None
        if not (isinstance(key, str) and re.fullmatch("[a-f0-9]{32}", key) and key not in catalog
                and record.get("v") == 1 and isinstance(record.get("memory"), dict)
                and record["memory"].keys() == set(_MEMORY) and isinstance(record.get("chunks"), list)
                and all(isinstance(part, dict) and part.keys() == set(_CHUNK) for part in record["chunks"])):
            raise ValueError(f"invalid manual catalog record at line {number}")
        catalog[key] = record
    return catalog, content


def _chunks(conn, mid):
    return conn.execute("SELECT * FROM chunks WHERE mem_id = ? ORDER BY id", (mid,)).fetchall()


def _bootstrap(conn, catalog):
    def original(row, kind, fields):
        result = {field: row[field] for field in fields}
        if conn.execute("SELECT 1 FROM governance_retired WHERE entity = ? AND row_id = ?", (kind, row["id"])).fetchone():
            result["status"] = "live"
        return result

    for row in conn.execute("SELECT * FROM memories"):
        key = governance.legacy_manual_id(row)
        if key is None or key in catalog:
            continue
        if row["manual_revision"] is not None:
            raise RuntimeError(f"manual catalog is missing durable record {key}")
        parts = [original(part, "chunk", _CHUNK) for part in _chunks(conn, row["id"])]
        catalog[key] = dict(v=1, id=key, memory=original(row, "memory", _MEMORY), chunks=parts, origin=None, replaces=[])


def _lookup(conn, item):
    key, origin = item["id"], item.get("origin")
    record = conn.execute("SELECT * FROM memories WHERE manual_id = ?", (key,)).fetchone()
    if record is not None:
        return record
    digests = (item["memory"]["content_hash"], origin[1] if origin else None)
    for row in conn.execute("SELECT * FROM memories WHERE manual_id IS NULL AND content_hash IN (?, ?)", digests):
        if origin == [row["source_path"], row["content_hash"]] or governance.legacy_manual_id(row) == key:
            return row
    return None


def _fingerprints(chunks):
    return {(part["source"], lexical.norm_ws(part["text"] or ""), lexical.clean_heading(part["heading_full"] or part["heading"]))
            for part in chunks}


def _apply_manual_record(conn, item):
    previous = _lookup(conn, item)
    memory, key = item["memory"], item["id"]
    revision = governance._digest(item)
    fields = {name: memory[name] for name in _MEMORY}
    fields.update(manual_id=key, manual_revision=revision,
                  manual_origin=governance._json(item["origin"]) if item.get("origin") else None)
    allowed = set()
    if previous is None:
        fields["id"] = db.next_row_id(conn, "memories")
        mid = conn.execute(f"INSERT INTO memories ({','.join(fields)}) VALUES ({db.slots(fields)})",
                           tuple(fields.values())).lastrowid
    else:
        mid = previous["id"]
        old = _chunks(conn, mid)
        if _fingerprints(old) == _fingerprints(item["chunks"]):
            if revision == previous["manual_revision"]:
                return mid, allowed
            if (previous["manual_id"] is None and governance.legacy_manual_id(previous) == key
                    and governance._memory_version(previous) == governance._memory_version(memory)):
                conn.execute("UPDATE memories SET manual_id = ?, manual_revision = ? WHERE id = ?", (key, revision, mid))
                return mid, allowed
        ids = [chunk["id"] for chunk in old]
        confirmed = set(map(tuple, item.get("replaces", [])))
        allowed = governance.correction_versions_for(conn, memory_ids=[mid], chunk_ids=ids) & confirmed
        governance.cascade_retire_chunk_ids(conn, ids, delete_chunks=True, reason="manual_edit")
        governance._release(conn, "memory", mid)
        updates = ",".join(f"{field}=?" for field in fields)
        conn.execute(f"UPDATE memories SET superseded_by=NULL,{updates} WHERE id=?", (*fields.values(), mid))
    for part in item["chunks"]:
        cid = insert_chunk(conn, mem_id=mid, **{name: part[name] for name in _CHUNK if name != "status"})
        if governance._chunk(conn, cid)["mem_id"] != mid:
            raise RuntimeError("manual catalog chunk has conflicting ownership")
        if part["status"] != "live":
            governance.cascade_retire_chunk_ids(conn, [cid], reason="manual_catalog_base_status")
    return mid, allowed


def restore_manual_memories(conn, *, database):
    path = _manual_path(database)
    catalog, prior = _read_catalog(path)
    _bootstrap(conn, catalog)
    confirmed = set()
    for key, item in list(catalog.items()):
        if security.permanently_forgotten(conn, target_key="manual:" + key, body=lexical.norm_ws(item["memory"]["body"])):
            del catalog[key]
        else:
            confirmed.update(_apply_manual_record(conn, item)[1])
    encoded = _catalog_bytes(catalog)
    if prior != encoded:
        io.atomic_write_bytes(path, encoded)
    return confirmed


def manual_edit_preview(conn, *, memory_id):
    record = governance._memory(conn, memory_id)
    if not record or record["status"] != "live":
        raise ValueError("manual edit requires a live memory")
    parts = [[governance._chunk_identity(part), governance._chunk_version(part), part["status"], part["index_revision"]]
             for part in _chunks(conn, memory_id)]
    version = [db.index_generation(conn), governance._memory_identity(record), governance._memory_version(record), parts]
    return dict(target_revision=governance._digest(version), requires_confirmation=governance.memory_has_protected_content(conn, record))


def _edit_context(conn, mid, expected, confirmed):
    if mid is None:
        return {}, uuid4().hex, None, []
    preview = manual_edit_preview(conn, memory_id=mid)
    if preview["target_revision"] != expected:
        raise RuntimeError("manual_edit_target_changed")
    if preview["requires_confirmation"] and not confirmed:
        raise PermissionError("correction_requires_confirm")
    prior = dict(governance._memory(conn, mid))
    key = governance.legacy_manual_id(prior)
    origin = None if key else [prior["source_path"], prior["content_hash"]]
    if prior["manual_origin"]:
        origin = json.loads(prior["manual_origin"])
    versions = []
    if confirmed:
        ids = [row["id"] for row in _chunks(conn, mid)]
        versions = sorted(governance.correction_versions_for(conn, memory_ids=[mid], chunk_ids=ids))
    return prior, key or uuid4().hex, origin, versions


def write_manual_memory(conn, *, database, kind, subject, body, detail, importance, privacy, memory_id=None,
                        expected_revision=None, confirm_correction=False, private_classifier=None, manual_key=None):
    if not isinstance(confirm_correction, bool):
        raise ValueError("confirm_correction must be a JSON boolean")
    if type(importance) is not int or importance not in range(1, 6):
        raise ValueError("importance must be an integer between 1 and 5")
    if not all(value.strip() for value in (kind, subject, body)) or privacy not in ("private", "normal"):
        raise ValueError("manual memory requires a kind, subject, body and valid privacy")
    with db.transaction(conn):
        snapshot = governance.correction_snapshot(conn)
        restored = restore_manual_memories(conn, database=database)
        governance.apply_retire_ledger_on_ingest(conn)
        governance.check_correction_invariant(snapshot, governance.correction_snapshot(conn), confirmed=restored)
    with db.transaction(conn):
        snapshot = governance.correction_snapshot(conn)
        path = _manual_path(database)
        catalog, _ = _read_catalog(path)
        if manual_key is not None:
            existing = conn.execute("SELECT id,kind,subject FROM memories WHERE manual_id=?", (manual_key,)).fetchone()
            if existing:
                if existing["kind"] != kind or existing["subject"] != subject:
                    raise RuntimeError("manual_edit_target_changed")
                memory_id = existing["id"]
                expected_revision = manual_edit_preview(conn, memory_id=memory_id)["target_revision"]
                confirm_correction = False
        prior, key, origin, versions = _edit_context(conn, memory_id, expected_revision, confirm_correction)
        if manual_key is not None and memory_id is None:
            key = manual_key
        classify = lexical.is_private_text if private_classifier is None else private_classifier
        if classify("\n".join([subject, body, detail])) or prior.get("privacy", "normal") != "normal":
            privacy = "private"
        stamp, source = io.now(), "sidebar/" + key
        digest = lexical.sha1_text(governance._json(["manual", key, kind, subject, body, detail]))
        record = dict(kind=kind, subject=subject, body=body, detail=detail, importance=importance,
                      salience=lexical.KIND_PRIOR.get(kind, 1.), source_path="sidebar#" + key, source_kind="sidebar",
                      privacy=privacy, created_at=prior.get("created_at", stamp), updated_at=stamp,
                      use_count=prior.get("use_count", 0), status="live", content_hash=digest, meta=prior.get("meta", "{}"))
        drafts = chunk_text(detail or body, source_name=source) or [lexical.ChunkDraft(subject, detail or body)]
        parts = []
        for draft, position, count in with_siblings(drafts):
            title = draft.heading or subject
            parts.append(dict(source=source, heading=title, heading_full=title, text=draft.text, mtime=stamp,
                              privacy=privacy, chunk_index=position, chunk_total=count, status="live"))
        item = dict(v=1, id=key, memory=record, chunks=parts, origin=origin, replaces=versions)
        mid, allowed = _apply_manual_record(conn, item)
        governance.apply_retire_ledger_on_ingest(conn)
        governance.backfill_parents(conn)
        db.rebuild_edges(conn)
        governance.check_correction_invariant(snapshot, governance.correction_snapshot(conn), confirmed=allowed)
        revision = governance._digest(item)
        db.oplog(conn, "manual_memory_write", "manual:" + key, dict(revision=revision, memory_id=mid))
        catalog[key] = item
        io.atomic_write_bytes(path, _catalog_bytes(catalog))
    return dict(ok=True, memory_id=mid, manual_id=key, target_revision=revision)
