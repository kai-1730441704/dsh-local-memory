#!/usr/bin/env python3
"""Read-only unified health check & privacy-safe trace inspector for dsh-local-memory."""
from __future__ import annotations

import argparse, base64, hashlib, importlib.util, json, math, re, sqlite3, subprocess, sys
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "runtime") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runtime"))

CORE_DEPS, OPTIONAL_DEPS = ("numpy", "pydantic", "markdown_it"), ("torch", "transformers", "httpx", "nltk")
CONTRACT_GROUPS = {
    "credentials.json": ("runtime/sandbox_v2/_contracts/credentials.json", "plugins/dsh-auto-recall/lib/_contracts/credentials.json", "plugins/dsh-continuity/src/_contracts/credentials.json"),
    "owner-date.json": ("runtime/sandbox_v2/_contracts/owner-date.json", "plugins/dsh-auto-recall/lib/_contracts/owner-date.json", "plugins/dsh-continuity/src/_contracts/owner-date.json"),
    "policy.json": ("runtime/sandbox_v2/_contracts/policy.json", "plugins/dsh-auto-recall/lib/_contracts/policy.json", "plugins/dsh-continuity/src/_contracts/policy.json"),
    "markers.json": ("runtime/sandbox_v2/_contracts/markers.json", "plugins/dsh-auto-recall/lib/_contracts/markers.json"),
    "privacy-fields.json": ("runtime/sandbox_v2/privacy-fields.json", "plugins/dsh-auto-recall/lib/_contracts/privacy-fields.json", "plugins/dsh-auto-recall/lib/privacy-fields.json", "plugins/dsh-memory-panel/lib/_contracts/privacy-fields.json", "plugins/dsh-memory-panel/lib/privacy-fields.json"),
    "qwen-single-han.b64": ("runtime/sandbox_v2/_contracts/qwen-single-han.b64", "plugins/dsh-auto-recall/lib/_contracts/qwen-single-han.b64"),
    "sqlite-stores.json": ("runtime/sandbox_v2/_contracts/sqlite-stores.json", "plugins/dsh-continuity/src/_contracts/sqlite-stores.json"),
    "rerank-instructs.json": ("runtime/sandbox_v2/_contracts/rerank-instructs.json",),
}
SLICED_CONTRACT_GROUPS = frozenset({"policy.json", "sqlite-stores.json"})
SAFE_TRACE_FIELDS = (
    "ts", "id", "requestId", "turnId", "channel", "gate", "level", "elapsedMs",
    "embedFallback", "rerankFallback", "fallback", "fallbackReason", "injected", "rejectedReasons",
)


def check_runtime_env() -> dict:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    core = {n: importlib.util.find_spec(n) is not None for n in CORE_DEPS}
    optional = {n: importlib.util.find_spec(n) is not None for n in OPTIONAL_DEPS}
    node_ver, node_ok = None, False
    try:
        out = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=5, check=False)
        if out.returncode == 0 and (m := re.match(r"^v?(\d+)\.(\d+)\.(\d+)", out.stdout.strip())):
            node_ver, node_ok = out.stdout.strip(), (int(m.group(1)), int(m.group(2))) >= (22, 16)
    except OSError:
        pass
    ok = py_ok and all(core.values()) and node_ok
    return {"status": "ok" if ok else "fail", "ok": ok, "python": {"version": py_ver, "ok": py_ok},
            "node": {"version": node_ver, "ok": node_ok}, "core_deps": core, "optional_deps": optional}


def _shared_conflicts(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return any(_shared_conflicts(a[k], b[k]) for k in a.keys() & b.keys())
    return a != b


def _check_sliced_group(name: str, parsed: dict[str, object]) -> tuple[bool, list[str], list[str]]:
    items = list(parsed.items())
    if inv := [rel for rel, obj in items if not isinstance(obj, dict) or not obj]:
        return False, sorted(inv), []
    bad = {r for i, (r1, o1) in enumerate(items) for r2, o2 in items[i + 1:] if _shared_conflicts(o1, o2) for r in (r1, r2)}
    if name == "policy.json":
        for rel, obj in items:
            if not (isinstance(obj.get("ownerTimeZone"), str) and obj["ownerTimeZone"].strip()
                    and isinstance(obj.get("time"), dict) and obj["time"]):
                inv.append(rel)
    if name == "sqlite-stores.json":
        seen: dict[int, tuple[str, str]] = {}
        for rel, obj in items:
            for store, meta in obj.items():
                aid, hx = (meta.get("applicationId"), meta.get("hex")) if isinstance(meta, dict) else (None, None)
                try:
                    ok = type(aid) is int and 0 < aid <= 0x7FFFFFFF and isinstance(hx, str) and int(hx, 16) == aid
                except ValueError:
                    ok = False
                if not ok:
                    inv.append(rel); break
                if (prev := seen.get(aid)) and prev[0] != store:
                    bad.update((prev[1], rel))
                seen[aid] = (store, rel)
    return not inv and not bad, sorted(set(inv)), sorted(bad)


def check_contracts(repo_root: Path = REPO_ROOT) -> dict:
    groups, all_ok = {}, True
    for name, rels in CONTRACT_GROUPS.items():
        digests, parsed, missing, invalid = {}, {}, [], []
        is_b64 = name.endswith(".b64")
        for rel in rels:
            path = repo_root / rel
            if not path.is_file():
                missing.append(rel)
                continue
            raw = path.read_bytes()
            if is_b64:
                try:
                    if len(base64.b64decode(raw.strip(), validate=True)) != 2624:
                        invalid.append(rel); continue
                except ValueError:
                    invalid.append(rel); continue
            else:
                try:
                    parsed[rel] = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    invalid.append(rel)
                    continue
            digests[rel] = hashlib.sha256(raw).hexdigest()
        uniq = sorted(set(digests.values()))
        if name in SLICED_CONTRACT_GROUPS and not missing and not invalid:
            parity_ok, extra_inv, mismatched = _check_sliced_group(name, parsed)
            invalid.extend(extra_inv)
        else:
            parity_ok = not missing and not invalid and len(uniq) == 1
            mismatched = [] if parity_ok else sorted(digests)
        all_ok = all_ok and parity_ok
        groups[name] = {"ok": parity_ok, "copies": len(rels), "sha256": uniq[0] if len(uniq) == 1 else None,
                        "missing": missing, "invalid": invalid, "mismatched": mismatched}
    return {"status": "ok" if all_ok else "fail", "ok": all_ok, "groups": groups}


def _count_tombstone_resurrections(conn: sqlite3.Connection, tables: set[str]) -> int:
    if "forget_tombstones" not in tables:
        return 0
    tombs = {r[0] for r in conn.execute("SELECT digest FROM forget_tombstones")}
    if not tombs:
        return 0
    from sandbox_v2.core.security import digest
    return sum(
        1 for table, keys in (("memories", ("mem_id", "memory")), ("chunks", ("chunk_id", "chunk")))
        if table in tables for (ident,) in conn.execute(f"SELECT id FROM {table} WHERE status='live'")
        if any(digest(k, str(ident)) in tombs for k in keys)
    )


def _open_ro(target: Path) -> sqlite3.Connection:
    wal, shm, jrn = (Path(str(target) + s) for s in ("-wal", "-shm", "-journal"))
    wal_size = wal.stat().st_size if wal.is_file() else 0
    has_shm, has_jrn = shm.exists(), jrn.exists()
    if wal_size > 0 and not has_shm:
        raise sqlite3.OperationalError("non_empty_wal_without_shm")
    uri = target.as_uri() + ("?mode=ro&immutable=1" if (wal_size == 0 and not has_shm and not has_jrn) else "?mode=ro")
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def check_database(db_path: Path | None, *, models_ready: bool = False, expected_model_sig: str | None = None) -> dict:
    if db_path is None:
        return {"status": "skipped", "ok": True, "reason": "not_configured"}
    target = db_path.expanduser().resolve()
    if not target.is_file():
        return {"status": "fail", "ok": False, "path": str(target), "error": "file_not_found"}
    from sandbox_v2.core.governance import governance_audit
    from sandbox_v2.retrieval_index import inspect_index_health

    conn = None
    try:
        conn = _open_ro(target)
        qc = [r[0] for r in conn.execute("PRAGMA quick_check").fetchall()]
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        user_ver = conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        row = conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone() if "meta" in tables else None
        schema_ver = row[0] if row else None
        counts = {
            t: {"live": conn.execute(f"SELECT count(*) FROM {t} WHERE status='live'").fetchone()[0],
                "retired": conn.execute(f"SELECT count(*) FROM {t} WHERE status='retired'").fetchone()[0]}
            for t in ("memories", "chunks") if t in tables
        }
        core_tbls = {"memories", "chunks", "chunks_fts", "vectors", "edges", "retire_ledger"}
        audit = governance_audit(conn) if core_tbls <= tables else {"ok": False, "issues": ["missing_core_tables"]}
        idx = inspect_index_health(conn, expected_model_sig=expected_model_sig)
        tomb_hits = _count_tombstone_resurrections(conn, tables)
        lex_ok = not idx["missingTables"] and idx["dirtyFts"] == 0 and (idx["eligibleChunks"] == 0 or idx["cleanFtsReady"])
        sig_mismatch = bool(idx.get("modelSigMismatch"))
        vec_needed = models_ready and idx["expectedVectors"] > 0
        vec_ok = (not vec_needed) or bool(idx.get("ready"))
        checks_err = (
            (qc != ["ok"], "quick_check_failed"), (user_ver != 4 or schema_ver != "5", "schema_mismatch"),
            (tomb_hits > 0, "tombstone_resurrection"), (sig_mismatch, "model_sig_mismatch"),
            (not vec_ok, "vectors_not_ready"), (not lex_ok, "index_not_ready"),
            (not bool(audit.get("ok")), "governance_audit_failed"),
        )
        err = next((msg for cond, msg in checks_err if cond), None)
        ok = err is None
        res = {
            "status": "ok" if ok else "fail", "ok": ok, "path": str(target),
            "quick_check": qc, "journal_mode": journal, "user_version": user_ver, "schema_version": schema_ver,
            "counts": counts, "tombstone_resurrections": tomb_hits,
            "governance_audit": {k: audit.get(k) for k in ("ok", "issues", "live_chunks", "correction_count", "fts_mismatch")},
            "index_health": {"vectors_ready": bool(idx.get("ready")), "cleanFtsReady": bool(idx.get("cleanFtsReady")),
                             "dirtyFts": idx.get("dirtyFts", 0), "eligibleChunks": idx.get("eligibleChunks", 0),
                             "expectedVectors": idx.get("expectedVectors", 0), "missingTables": idx.get("missingTables", []),
                             "modelSigMismatch": sig_mismatch, "storedModelSig": idx.get("storedModelSig")},
        }
        return {**res, "error": err} if err else res
    except (sqlite3.DatabaseError, OSError) as exc:
        return {"status": "fail", "ok": False, "path": str(target), "error": str(exc)}
    finally:
        if conn is not None:
            conn.close()


def check_hot_layer(hot_dir: Path | None) -> dict:
    if hot_dir is None:
        return {"status": "skipped", "ok": True, "reason": "not_configured"}
    root = hot_dir.expanduser().resolve()
    if not root.is_dir():
        return {"status": "fail", "ok": False, "path": str(root), "error": "dir_not_found"}
    from sandbox_v2.core.governance import HOT_LIMITS
    from sandbox_v2.core.security import contains_credential

    files, all_ok = {}, True
    for name, limit in HOT_LIMITS.items():
        path = root / name
        if not path.is_file():
            files[name] = {"present": False, "limit": limit, "ok": True}
            continue
        raw = path.read_bytes()
        size_ok = len(raw) <= limit
        try:
            text, utf8_ok = raw.decode("utf-8"), True
        except UnicodeDecodeError:
            text, utf8_ok = "", False
        cred_clean = (not contains_credential(text)) if utf8_ok else False
        f_ok = size_ok and utf8_ok and cred_clean
        all_ok = all_ok and f_ok
        files[name] = {"present": True, "bytes": len(raw), "limit": limit, "size_ok": size_ok,
                       "utf8_ok": utf8_ok, "credential_clean": cred_clean, "ok": f_ok}
    return {"status": "ok" if all_ok else "fail", "ok": all_ok, "path": str(root), "files": files}


def check_models(model_root: Path | None) -> dict:
    if model_root is None:
        return {"status": "L3_cpu_mode", "ok": True, "mode": "L3", "reason": "model_root_not_configured"}
    from sandbox_v2.model_supervisor import inspect_model_assets
    r = inspect_model_assets(model_root.expanduser().resolve())
    ready = bool(r.get("ok"))
    return {"status": "L0_ready" if ready else "L3_fallback", "ok": ready, "mode": "L0" if ready else "L3",
            "root": r.get("root"), "checked": r.get("checked", 0), "error": r.get("error"),
            "missing": r.get("missing", []), "mismatched": r.get("mismatched", [])}

def _reject_const(tok: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {tok}")

def _safe_trace_record(raw: dict) -> dict:
    from sandbox_v2.core.security import contains_credential
    out = {}
    for k in SAFE_TRACE_FIELDS:
        if k not in raw:
            continue
        v = raw[k]
        if k == "injected" and isinstance(v, list):
            out[k] = len(v)
        elif k == "rejectedReasons" and isinstance(v, dict):
            agg: dict[str, int] = {}
            for rk, rv in v.items():
                if type(rv) in (int, float) and math.isfinite(rv):
                    sk = "[REDACTED]" if contains_credential(str(rk)) else str(rk)[:48]
                    agg[sk] = agg.get(sk, 0) + int(rv)
            out[k] = agg
        elif isinstance(v, str):
            out[k] = "[REDACTED]" if contains_credential(v) else v[:96]
        elif isinstance(v, bool) or v is None or (type(v) in (int, float) and math.isfinite(v)):
            out[k] = v
    return out

def check_traces(trace_log: Path | None, tail_trace: int | None, request_id: str | None) -> dict:
    if trace_log is None:
        return {"status": "skipped", "ok": True, "reason": "not_configured"}
    if tail_trace == 0 and not request_id:
        return {"status": "skipped", "ok": True, "reason": "tail_disabled"}
    path = trace_log.expanduser().resolve()
    if not path.is_file():
        return {"status": "fail", "ok": False, "path": str(path), "error": "file_not_found"}
    limit = tail_trace if (tail_trace is not None and tail_trace > 0) else (None if request_id else 10)
    buf, matched, total, parse_errors = (deque(maxlen=limit) if limit else []), 0, 0, 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not (line := line.strip()):
                continue
            total += 1
            try:
                rec = json.loads(line, parse_constant=_reject_const)
                if not isinstance(rec, dict):
                    parse_errors += 1; continue
            except ValueError:
                parse_errors += 1; continue
            if request_id and rec.get("requestId") != request_id and rec.get("turnId") != request_id:
                continue
            matched += 1; buf.append(_safe_trace_record(rec))
    return {"status": "ok", "ok": True, "path": str(path), "total_lines": total,
            "matched": matched, "parse_errors": parse_errors, "entries": list(buf)}

def _print_human(report: dict) -> None:
    for name, sec in report["checks"].items():
        tag = "SKIP" if sec.get("status") in ("skipped", "L3_cpu_mode") else ("PASS" if sec.get("ok") else "FAIL")
        print(f"[{tag}] {name}: {sec.get('error') or sec.get('reason') or sec.get('mode') or sec.get('status')}")
    for row in report["checks"].get("traces", {}).get("entries", []):
        print(f"  trace ts={row.get('ts')} req={str(row.get('requestId') or '-')[:12]} lvl={row.get('level') or '-'} gate={row.get('gate') or '-'} ms={row.get('elapsedMs')}")
    if report["ok"] and report.get("scope") == "env_and_contracts_only":
        print("Overall: PASS (env+contracts only; pass --db/--model-root for full check)")
    else:
        print(f"Overall: {'PASS' if report['ok'] else 'FAIL'}")

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Read-only health check & safe trace inspector for dsh-local-memory.")
    for fl in ("--db", "--model-root", "--hot-dir", "--trace-log"):
        p.add_argument(fl, type=Path, default=None)
    p.add_argument("--tail-trace", type=int, default=None); p.add_argument("--request-id", default=None); p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    models = check_models(args.model_root)
    models_ready = models.get("status") == "L0_ready"
    expected_sig = None
    if models_ready and args.model_root is not None:
        from sandbox_v2.retrieval_index import expected_embed_model_sig
        expected_sig = expected_embed_model_sig(args.model_root.expanduser().resolve())
    checks = {"runtime_env": check_runtime_env(), "contracts": check_contracts(),
              "database": check_database(args.db, models_ready=models_ready, expected_model_sig=expected_sig),
              "hot_layer": check_hot_layer(args.hot_dir), "models": models,
              "traces": check_traces(args.trace_log, args.tail_trace, args.request_id)}
    bare = all(v is None for v in (args.db, args.hot_dir, args.model_root, args.trace_log))
    report = {"ok": all(s.get("ok", False) for s in checks.values()),
              "scope": "env_and_contracts_only" if bare else "configured_targets", "checks": checks}
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)) if args.json else _print_human(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
