"""Stateless wire protocol and panel handlers for the sandbox worker."""
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time

from . import db, governance, io
from .graph import preview

HOT_SEPARATOR = "\n§\n".encode()
HOT_DIVIDER = re.compile(rb"^[ \t]*\xc2\xa7[ \t]*(?:\r?\n|\Z)", re.M)
_LOCAL_RERANK = object()
_MAX_FRAME = 1 << 20
_IDENT = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*(?:[._-][a-zA-Z0-9]+)+\b")


class JsonRpcError(Exception):
    def __init__(self, code, message, data=None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


class WorkerCore:
    """Request helpers. The host owns all connections, locks and background work."""

    _GRAPH_LIVE = ("c.status = 'live' AND c.privacy = 'normal' AND "
                   "(c.mem_id IS NULL OR (m.id IS NOT NULL AND m.privacy = 'normal'))")

    def _check_external_rebuild(self):
        if self._conn is None:
            raise RuntimeError("Database handler called outside its request guard")

    def _require_generation(self, params):
        generation = params.get("index_generation")
        if type(generation) is not str or generation != self._generation:
            raise JsonRpcError(-32003, "Index changed or index_generation is missing",
                               dict(index_generation=self._generation))

    def _bump_epoch(self):
        with self._state_lock:
            self._index_epoch += 1
            return self._index_epoch

    @staticmethod
    def _requested_rerank_model(params):
        selection = params.get("rerank_model")
        if selection not in (None, "0.6b", "4b"):
            raise JsonRpcError(-32602, "rerank_model must be 0.6b or 4b")
        return selection

    @staticmethod
    def _text(params, key, default=None):
        raw = params.get(key, default)
        if type(raw) is not str or chr(0) in raw:
            raise JsonRpcError(-32602, f"{key} must be a string")
        if re.search(r"[\ud800-\udfff]", raw):
            raise JsonRpcError(-32602, f"{key} contains invalid Unicode")
        return raw

    @staticmethod
    def _integer(params, key, default, low, high):
        number = params.get(key, default)
        if type(number) is int and low <= number <= high:
            return number
        raise JsonRpcError(-32602, f"{key} must be an integer from {low} to {high}")

    @staticmethod
    def _positive_id(value, key):
        number = int(value) if type(value) is str and re.fullmatch("[0-9]{1,19}", value) else value
        if type(number) is int and 0 < number < 1 << 63:
            return number
        raise JsonRpcError(-32602, f"Invalid {key}")

    @staticmethod
    def _bool(params, key):
        flag = params.get(key, False)
        if isinstance(flag, bool):
            return flag
        raise JsonRpcError(-32602, f"{key} must be a JSON boolean")

    @staticmethod
    def _deadline(params, *, default_seconds=None, required=False):
        now = time.time()
        cap = now + default_seconds if default_seconds is not None else None
        for key, scale, unit in (("deadline_ts", 1, "seconds"), ("deadline_ms", 1000., "milliseconds")):
            if key in params:
                stamp = params[key]
                if type(stamp) not in (float, int) or not 0 < stamp < scale * 10**11:
                    raise JsonRpcError(-32602, f"{key} must be Unix epoch {unit}")
                seconds = stamp if scale == 1 else stamp / scale
                cap = seconds if cap is None else min(seconds, cap)
                break
        else:
            if required:
                raise JsonRpcError(-32602, "deadline_ts is required")
        return (None, None) if cap is None else (time.monotonic() + (cap - now), cap)

    @staticmethod
    def _check_deadline(expires):
        if expires is not None and expires <= time.monotonic():
            raise JsonRpcError(-32005, "Request deadline expired")

    @staticmethod
    def _reject_json_constant(value):
        raise ValueError("Non-finite JSON number")

    @classmethod
    def _parse_json_float(cls, value):
        number = float(value)
        if math.isfinite(number):
            return number
        return cls._reject_json_constant(value)

    @staticmethod
    def _rpc_error(request_id, code, message, data=None):
        details = dict(code=code, message=message)
        if data is not None:
            details.update(data=data)
        return dict(jsonrpc="2.0", id=request_id, error=details)

    def dispatch(self, raw_line, *, submit_one=None):
        try:
            line = raw_line.decode() if isinstance(raw_line, bytes) else raw_line
            parsed = json.loads(line, parse_float=self._parse_json_float, parse_constant=self._reject_json_constant)
        except (RecursionError, ValueError):
            return self._rpc_error(None, -32700, "Parse error")
        if not isinstance(parsed, list):
            return (submit_one or self._dispatch_one)(parsed)
        if not parsed:
            return self._rpc_error(None, -32600, "Invalid Request")
        return [reply for entry in parsed if (reply := self._dispatch_one(entry)) is not None] or None

    def write_response(self, response):
        frame = json.dumps(response, allow_nan=False, separators=(",", ":"))
        with self._stdout_lock:
            sys.stdout.write(frame + "\n")
            sys.stdout.flush()

    def serve_forever(self):
        def frame():
            return sys.stdin.buffer.readline(_MAX_FRAME + 1)
        while data := frame():
            if len(data) > _MAX_FRAME:
                while data and not data.endswith(b"\n"):
                    data = frame()
                self.write_response(self._rpc_error(None, -32700, "NDJSON frame too large"))
            elif data.strip() and (reply := self._dispatch_served(data)) is not None:
                self.write_response(reply)

    def _hot_file_path(self, filename):
        name = filename.strip()
        if name in governance.HOT_LIMITS:
            return self.hot_dir / name
        raise JsonRpcError(-32602, f"Invalid hot file target: {filename}")

    def _read_hot_bytes(self, filename):
        try:
            return len(self._hot_file_path(filename).read_bytes())
        except FileNotFoundError:
            return 0

    def _read_hot_text(self, filename):
        try:
            return self._hot_file_path(filename).read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    @staticmethod
    def _hot_sections(data):
        result, offset = [], 0
        for divider in [*HOT_DIVIDER.finditer(data), None]:
            end = divider.start() if divider else len(data)
            section = data[offset:end].decode()
            if body := section.strip():
                start = end - len(section.lstrip().encode())
                result.append((start, start + len(body.encode()), body))
            offset = divider.end() if divider else end
        return result

    @staticmethod
    def _compute_spans(text, terms):
        if not text:
            return []
        spans = [dict(start=hit.start(), end=hit.end(), kind="identifier") for hit in _IDENT.finditer(text)]
        folded = text.lower()
        for term in terms:
            if needle := term.strip().lower():
                spans.extend(dict(start=hit.start(), end=hit.end(), kind="query")
                             for hit in re.finditer(re.escape(needle), folded))
        return sorted(spans, key=lambda hit: (hit["start"], hit["end"], hit["kind"] != "query"))

    def _hot_search(self, q, terms):
        matches, needle = [], q.casefold() if q else ""
        for name in governance.HOT_LIMITS:
            try:
                with self._hot_file_path(name).open("rb") as stream:
                    content, modified = stream.read(), os.fstat(stream.fileno()).st_mtime
            except FileNotFoundError:
                continue
            digest = hashlib.sha256(content).hexdigest()
            for index, (start, end, body) in enumerate(self._hot_sections(content)):
                if needle not in name.casefold() and needle not in body.casefold():
                    continue
                title = body.splitlines()[0].lstrip("#* ")[:48]
                matches.append(dict(id=f"hot:{name}:{index}", target_type=name, target_key=f"{name}#{index}",
                    kind="hot", subject=f"{name} · {title}", source=f"runtime/{name}", text=body, importance=5,
                    updated_at=modified, retired=False, can_retire=False, file_sha256=digest,
                    section_sha256=hashlib.sha256(content[start:end]).hexdigest(), byte_start=start, byte_end=end,
                    spans=self._compute_spans(body, terms)))
        return matches

    def _target_dto(self, target_type, target_key):
        info = governance.retire_preview(self._conn, target_type=target_type, target_key=target_key)
        return dict(target_type=info["target_type"], target_key=str(info["target_key"]),
                    target_revision=info["target_revision"], requires_correction_confirmation=info["requires_confirmation"],
                    can_retire=True, index_generation=self._generation)

    def handle_retire_preview(self, params):
        self._require_generation(params)
        kind, key = (self._text(params, field) for field in ("target_type", "target_key"))
        if key and kind in ("doc", "chunk", "memory"):
            return self._target_dto(kind, key)
        raise JsonRpcError(-32602, "Invalid retirement target")

    def _proposal_dto(self, proposal):
        item = dict(proposal)
        for target, source in (("reason", "rationale"), ("diff", "unified_diff")):
            item[target] = item.get(source) or item.get(target) or ""
        limit = item.get("limit_bytes") or governance.HOT_LIMITS["MEMORY.md"]
        return dict(item, overflow=(item.get("projected_bytes") or 0) > limit, index_generation=self._generation)

    def handle_hot_list_proposals(self, params):
        status = self._text(params, "status", "")
        clause, args = ("WHERE status = ?", (status,)) if status else ("", ())
        rows = self._conn.execute(f"SELECT * FROM hot_proposals {clause} ORDER BY created_at DESC LIMIT 100", args)
        return dict(proposals=list(map(self._proposal_dto, rows)))

    def handle_hot_reject(self, params):
        key = params.get("proposal_id", params.get("id"))
        if type(key) not in (int, str) or key == "":
            raise JsonRpcError(-32602, "proposal_id is required")
        reason = self._text(params, "reason", "Rejected from panel")
        with db.transaction(self._conn):
            update = self._conn.execute("""UPDATE hot_proposals SET resolved_at=?, reject_reason=?, status='rejected'
                WHERE status='pending' AND id=?""", (io.now(), reason, str(key)))
            if update.rowcount != 1:
                raise ValueError("proposal must be pending")
            db.oplog(self._conn, "hot_reject", str(key), dict(reason=reason))
        governance._sync_proposals_mirror(self._conn)
        return dict(ok=True, result=dict(ok=True, id=str(key), status="rejected"), epoch=self._bump_epoch())

    def handle_oplog_list(self, params):
        limit = self._integer(params, "limit", 60, 1, 200)
        rows = self._conn.execute("SELECT * FROM oplog ORDER BY id DESC LIMIT ?", (limit,))
        reversible = {"hot_patch", "retire", "manual_retire"}
        return dict(entries=[dict(row, reason=row["payload"] or "", index_generation=self._generation,
                                  can_rollback=row["op"] in reversible) for row in rows])

    def handle_graph_preview(self, params):
        return preview(self, params)

    def handle_health_status(self, params, *, verified_fts=None):
        self._check_external_rebuild()
        self._start_prewarm()
        counts, usage = {}, {}
        for name in ("memories", "chunks", "docs", "vectors", "edges", "oplog", "hot_proposals", "retire_ledger", "retired"):
            table = "retire_ledger" if name == "retired" else name
            if table in self._table_cache:
                clause = " WHERE active=1" if name == "retired" else ""
                try:
                    counts[name] = self._conn.execute(f"SELECT count(*) FROM {table}{clause}").fetchone()[0]
                except sqlite3.Error:
                    counts[name] = 0
        try:
            audit = governance.governance_audit(self._conn, verified_fts=verified_fts)
            counts["corrections"] = audit["correction_count"]
        except Exception as error:
            audit = dict(ok=False, error=str(error), issues=[str(error)])
        for name, limit in governance.HOT_LIMITS.items():
            prefix = name.removesuffix(".md").lower()
            usage[prefix + "_bytes"] = self._read_hot_bytes(name)
            usage[prefix + "_limit"] = limit
        with self._state_lock:
            result = dict(state=self._state, warmup_error=self._warmup_error, backfill_error=self._backfill_error,
                          epoch=self._index_epoch, counts=counts, audit=audit, hot_usage=usage)
        result["db_bytes"] = self.db_path.stat().st_size if self.db_path.exists() else 0
        try:
            import psutil
        except (ImportError, OSError):
            return result
        try:
            process = psutil.Process()
            with process.oneshot():
                result.update(rss_bytes=process.memory_info().rss, num_threads=process.num_threads())
        except (psutil.Error, OSError):
            pass
        return result
