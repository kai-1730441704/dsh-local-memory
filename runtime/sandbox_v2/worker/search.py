import json
import re
import time

from .. import dynamics_engine as dynamics, hot
from ..core import ingest, io as core_io, security, text as core_text
from ..core import governance as core_gov
from ..policy import HISTORY, excluded, private_text
from ..privacy_guard import permanently_forgotten

PRIVATE_TAG = re.compile(
    r"\[private\]|#private\b|privacy\s*[:=]\s*private|zone\s*[:=]\s*private|<!--\s*private\s*-->",
    re.I | re.ASCII,
)
HEADING = re.compile(r"^[ \t]*(#{1,6})(?=\s|private\b|\[).*", re.I | re.M | re.ASCII)


def hot_sections(data, split_sections):
    sections = split_sections(data)
    if not any(PRIVATE_TAG.search(text) for _, _, text in sections):
        return sections
    result = []
    for start, end, text in sections:
        cursor, offset = 0, start
        for match in HEADING.finditer(text):
            if match.start() == 0:
                continue
            segment = text[cursor:match.start()]
            left = segment.rstrip()
            result.append((offset, offset + len(left.encode()), left))
            offset += len(segment.encode())
            cursor = match.start()
        result.append((offset, end, text[cursor:]))
    return result


def visible_hot_items(self, query, terms, permitted):
    hidden = {}
    for item in self._hot_search("", terms):
        source, text = item["source"], item["text"]
        heading = HEADING.match(text)
        if heading and len(heading[1]) <= hidden.get(source, 6):
            if PRIVATE_TAG.search(heading[0]):
                hidden[source] = len(heading[1])
            else:
                hidden.pop(source, None)
        if query and query.casefold() not in text.casefold() and query.casefold() not in item["target_type"].casefold():
            continue
        if permanently_forgotten(self._conn, source=source, body=core_text.norm_ws(text)):
            continue
        sensitive = source in hidden or PRIVATE_TAG.search(text) or private_text(text)
        if not security.contains_credential(text) and (permitted or not sensitive):
            yield {**item, "privacy": "private" if sensitive else "normal"}


def handle_memory_search(self, params):
    session = self._session(params, optional=True)
    query = self._text(params, "q", "").strip()
    limit = self._integer(params, "limit", 50, 1, 200)
    selection = self._text(params, "filter_type", "all")
    if selection not in {"all", "correction", "chunk", "hot", "retired"}:
        raise ValueError("invalid filter_type")
    if self._private(params) or security.contains_credential(query):
        return {"items": [], "total": 0}
    shielded = self._shielded(params)
    allow_private = not shielded and params.get("allow_private", params.get("allowPrivate", True)) is True
    access = {**params}
    confirmation = params.get("reactivate_archive_id")
    if confirmation is not None:
        if (self._no_trace(params) or self.read_only or shielded or params.get("shadow")
                or params.get("paused") or params.get("enabled") is False):
            return {"items": [], "total": 0, "reactivation_queued": False}
        aid = self._positive_id(confirmation, "reactivate_archive_id")
        queued = dynamics.request_reactivation(self._conn, aid, allow_private=allow_private, access=access)
        self._wake.set()
        return {"items": [], "total": 0, "reactivation_queued": queued}
    cold = (
        dynamics.cold_search(self._conn, query, allow_private=allow_private, access=access, limit=min(limit, 5))
        if selection == "all"
        else []
    )
    like = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    terms = query.split()
    items = []
    if selection == "retired":
        return self._retired_search(like, terms, limit, allow_private)
    if selection in {"all", "correction"}:
        rows = self._conn.execute(
            "SELECT m.* FROM memories m LEFT JOIN memory_dynamics d ON d.mem_id=m.id "
            "WHERE m.status='live' AND m.source_path NOT LIKE 'skills/%' AND COALESCE(d.quarantine_state,'none')='none' "
            "AND (? OR m.privacy='normal') "
            "AND (?='' OR COALESCE(m.detail,m.body) LIKE ? ESCAPE '\\' OR m.subject LIKE ? ESCAPE '\\') "
            "ORDER BY m.updated_at DESC,m.id DESC LIMIT ?",
            (allow_private, query, like, like, limit * 3),
        )
        for row in rows:
            text = row["detail"] or row["body"]
            if permanently_forgotten(self._conn, mem_id=row["id"], body=core_text.norm_ws(text), source=row["source_path"]):
                continue
            if (selection == "correction" and not core_gov.is_correction_row(row)
                    or security.contains_credential(row["subject"], text) or excluded(row["source_path"])
                    or (row["privacy"] == "private" and not allow_private)):
                continue
            item = {
                "id": str(row["id"]),
                "kind": row["kind"],
                "text": text,
                "subject": row["subject"],
                "privacy": row["privacy"],
                "zone": row["zone"],
                "source": row["source_path"],
                "importance": row["importance"],
                "updated_at": row["updated_at"],
                "retired": False,
                "spans": self._compute_spans(text, terms),
            }
            item.update(self._target_dto("memory", str(row["id"])))
            item["edit_revision"] = ingest.manual_edit_preview(self._conn, memory_id=row["id"])["target_revision"]
            items.append(item)
            if len(items) >= limit:
                break
    if selection in {"all", "chunk"} and len(items) < limit:
        if params.get("semantic") is True and query:
            recalled = self.handle_recall_query(
                {**params, "query": query, "purpose": "active", "autonomous": True, "k": min(12, limit - len(items))}
            )
            if recalled.get("recall_state") == "stale":
                return {"items": [], "cold_items": [], "total": 0, "epoch": self._index_epoch, "recall_state": "stale"}
            candidates = recalled["items"]
        else:
            candidates = list(
                self._conn.execute(
                    "SELECT c.*,c.id AS chunk_id FROM chunks c LEFT JOIN memories m ON m.id=c.mem_id "
                    "LEFT JOIN memory_dynamics d ON d.mem_id=c.mem_id WHERE c.status='live' AND c.source NOT LIKE 'skills/%' "
                    "AND COALESCE(d.quarantine_state,'none')='none' "
                    "AND (? OR (c.privacy='normal' AND (m.id IS NULL OR m.privacy='normal'))) "
                    "AND (?='' OR c.text LIKE ? ESCAPE '\\' OR c.source LIKE ? ESCAPE '\\' "
                    "OR c.heading_full LIKE ? ESCAPE '\\') ORDER BY c.id DESC LIMIT ?",
                    (allow_private, query, like, like, like, limit * 2),
                )
            )
        for r in candidates:
            row = dict(r)
            if permanently_forgotten(
                self._conn, chunk_id=row["chunk_id"], body=core_text.norm_ws(row["text"]), source=row["source"]
            ):
                continue
            if excluded(row["source"]) or security.contains_credential(row["text"], row["heading_full"]):
                continue
            item = {
                **row,
                "id": f"chunk:{row['chunk_id']}",
                "kind": "chunk",
                "retired": False,
                "subject": row["heading_full"] or row["source"],
                "spans": self._compute_spans(row["text"], terms),
            }
            item.update(self._target_dto("chunk", str(row["chunk_id"])))
            items.append(item)
            if len(items) >= limit:
                break
    if selection in {"all", "hot"} and len(items) < limit:
        items.extend(visible_hot_items(self, query, terms, allow_private))
    for item in cold:
        item.update(id=f"cold:{item['archive_id']}", retired=False, can_retire=False, spans=self._compute_spans(item["text"], terms))
    if cold:
        items = items[: max(0, limit - len(cold))] + cold
    return {"items": items[:limit], "cold_items": cold, "total": len(items), "epoch": self._index_epoch}


def _retired_search(self, like, terms, limit, allow_private):
    conn = self._conn
    items, covered_chunks = [], set()
    for row in conn.execute(
        "SELECT * FROM retire_ledger WHERE active=1 AND (target_key LIKE ? ESCAPE '\\' OR "
        "source_path LIKE ? ESCAPE '\\' OR retired_reason LIKE ? ESCAPE '\\' OR "
        "meta_json LIKE ? ESCAPE '\\') ORDER BY id DESC",
        (like,) * 4,
    ):
        kind, key = row["target_type"], row["target_key"]
        try:
            _, mids, cids = hot.restore_target(conn, kind, key)
        except (PermissionError, ValueError):
            continue
        covered_chunks.update(cids)
        if any(
            conn.execute(
                f"SELECT 1 FROM {table} WHERE id=? AND (?=0 AND privacy='private')",
                (item_id, allow_private),
            ).fetchone()
            for table, ids in (("memories", mids), ("chunks", cids))
            for item_id in ids
        ):
            continue
        meta = json.loads(row["meta_json"] or "{}")
        subject = meta.get("subject") or row["source_path"] or key
        body = meta.get("body") or meta.get("text_head") or row["retired_reason"] or key
        if security.contains_credential(subject, body) or (private_text(f"{subject}\n{body}") and not allow_private):
            continue
        items.append({
            "id": f"ledger:{row['id']}",
            "target_type": kind,
            "target_key": key,
            "kind": meta.get("kind") or "retired",
            "subject": subject,
            "text": body,
            "retired": True,
            "can_restore": True,
            "updated_at": row["retired_at"],
            "spans": self._compute_spans(body, terms),
        })
        if len(items) >= limit:
            break
    if len(items) < limit:
        for row in conn.execute(
            "SELECT c.* FROM chunks c LEFT JOIN memories m ON m.id=c.mem_id WHERE c.status='retired' "
            "AND (? OR (c.privacy='normal' AND COALESCE(m.privacy,'normal')='normal')) "
            "AND NOT EXISTS (SELECT 1 FROM cold_archive a WHERE a.mem_id=c.mem_id AND a.reactivated_at IS NULL) "
            "AND (c.text LIKE ? ESCAPE '\\' OR c.source LIKE ? ESCAPE '\\') ORDER BY c.id DESC",
            (allow_private, like, like),
        ):
            if (row["id"] in covered_chunks or excluded(row["source"])
                    or permanently_forgotten(
                        conn,
                        chunk_id=row["id"],
                        mem_id=row["mem_id"],
                        body=core_text.norm_ws(row["text"]),
                        source=row["source"],
                    )
                    or core_io.norm_source_path(row["source"]).casefold() in HISTORY
                    or security.contains_credential(row["source"], row["heading_full"], row["text"])
                    or (row["privacy"] == "private" and not allow_private)):
                continue
            items.append({
                "id": f"retired_chunk:{row['id']}",
                "kind": "retired",
                "source": row["source"],
                "subject": row["heading_full"] or row["source"],
                "text": row["text"],
                "retired": True,
                "can_restore": False,
                "updated_at": row["mtime"],
                "spans": self._compute_spans(row["text"], terms),
            })
            if len(items) >= limit:
                break
    return {"items": items, "cold_items": [], "total": len(items), "epoch": self._index_epoch}
