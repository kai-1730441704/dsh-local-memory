#!/usr/bin/env python3
"""Stdlib-only atomic online WAL backup, strict verify, and safe restore CLI."""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sqlite3, stat, sys, tarfile, tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1].resolve()
MANIFEST_NAME, DB_MEMBER = "backup-manifest.json", "db/mem_v2.sqlite"
HOT_FILES = ("USER.md", "MEMORY.md", "aliases.json", "retire_ledger.jsonl", "hot_proposals.json")
SQLITE_EXTS, SIDECARS = (".sqlite", ".sqlite3", ".db"), ("-wal", "-shm", "-journal")
_CORRUPT_MARKERS = ("not a database", "malformed", "corrupt")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _open_ro(db_path: Path, *, allow_wal: bool = False) -> sqlite3.Connection:
    res = db_path.resolve()
    use_ro = False
    if allow_wal:
        wal, shm, jrn = (Path(str(res) + s) for s in SIDECARS)
        wal_size = wal.stat().st_size if wal.is_file() else 0
        has_shm, has_jrn = shm.exists(), jrn.exists()
        if wal_size > 0 and not has_shm:
            raise sqlite3.OperationalError("non_empty_wal_without_shm")
        use_ro = not (wal_size == 0 and not has_shm and not has_jrn)
    conn = sqlite3.connect(res.as_uri() + ("?mode=ro" if use_ro else "?mode=ro&immutable=1"), uri=True, timeout=5.0)
    conn.execute("PRAGMA query_only = ON")
    return conn

def _quick_check(db_path: Path) -> tuple[int, str | None, int]:
    with closing(_open_ro(db_path)) as conn:
        qc = [r[0] for r in conn.execute("PRAGMA quick_check").fetchall()]
        if qc != ["ok"]:
            raise ValueError(f"PRAGMA quick_check failed: {qc}")
        user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        row = conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone() if "meta" in tables else None
        ep = conn.execute("SELECT v FROM meta WHERE k='forgetEpoch'").fetchone() if "meta" in tables else None
        return user_ver, (str(row[0]) if row and row[0] is not None else None), (int(ep[0]) if ep and ep[0] is not None else 0)

def _read_forget_epoch(db_path: Path) -> int | None:
    try:
        with closing(_open_ro(db_path, allow_wal=True)) as conn:
            has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
            row = conn.execute("SELECT v FROM meta WHERE k='forgetEpoch'").fetchone() if has_meta else None
            return int(row[0]) if row and row[0] is not None else 0
    except sqlite3.OperationalError:
        raise
    except sqlite3.DatabaseError as exc:
        if any(m in str(exc).lower() for m in _CORRUPT_MARKERS):
            return None
        raise

def _post_restore_audit(db_path: Path) -> tuple[bool | None, bool | None]:
    runtime_dir = str(REPO_ROOT / "runtime")
    if runtime_dir not in sys.path:
        sys.path.insert(0, runtime_dir)
    try:
        from sandbox_v2.core.governance import governance_audit
        from sandbox_v2.retrieval_index import inspect_index_health
    except Exception:
        return None, None
    try:
        with closing(_open_ro(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not ({"memories", "chunks", "chunks_fts", "vectors", "edges", "retire_ledger"} <= tables):
                return None, None
            gov_ok = bool(governance_audit(conn).get("ok"))
            idx = inspect_index_health(conn)
            idx_ok = not idx["missingTables"] and idx["dirtyFts"] == 0 and (idx["eligibleChunks"] == 0 or bool(idx["cleanFtsReady"]))
            return gov_ok, idx_ok
    except sqlite3.DatabaseError:
        return False, False

def _online_snapshot(src: Path, dst: Path, *, read_only_src: bool = False) -> tuple[int, str | None, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = _open_ro(src, allow_wal=True) if read_only_src else sqlite3.connect(str(src), timeout=30.0)
    with closing(src_conn), closing(sqlite3.connect(str(dst))) as dst_conn:
        src_conn.backup(dst_conn); dst_conn.commit()
    return _quick_check(dst)


def _atomic_replace(dst: Path, writer) -> None:
    if dst.is_dir():
        raise ValueError(f"Refusing to overwrite directory: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        writer(tmp)
        with tmp.open("r+b") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _validate_member(name: str) -> PurePosixPath:
    if not name or "\x00" in name or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive member name: {name!r}")
    rel = PurePosixPath(name)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Archive path traversal rejected: {name!r}")
    return rel


def _stage_file(src: Path, stage: Path, member: str, staged: list[tuple[str, Path]], *, is_db: bool = False) -> None:
    dst = stage / member
    if is_db:
        _online_snapshot(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    staged.append((member, dst))


def _stage_extra(args: argparse.Namespace, stage: Path, staged: list[tuple[str, Path]]) -> None:
    if args.hot_dir is not None:
        hot_root = args.hot_dir.expanduser().resolve()
        if not hot_root.is_dir():
            raise ValueError(f"Hot directory not found: {hot_root}")
        for name in HOT_FILES:
            src = hot_root / name
            if src.exists() and not src.is_symlink() and stat.S_ISREG(os.lstat(src).st_mode):
                _stage_file(src, stage, f"hot/{name}", staged)
    if args.continuity_dir is not None:
        cont_root = args.continuity_dir.expanduser().resolve()
        if not cont_root.is_dir():
            raise ValueError(f"Continuity directory not found: {cont_root}")
        for cur, dirs, files in os.walk(cont_root, followlinks=False):
            cur_p = Path(cur)
            dirs[:] = sorted(d for d in dirs if not (cur_p / d).is_symlink())
            for fname in sorted(files):
                src = cur_p / fname
                if fname.endswith(SIDECARS) or src.is_symlink() or not stat.S_ISREG(os.lstat(src).st_mode):
                    continue
                _stage_file(src, stage, f"continuity/{src.relative_to(cont_root).as_posix()}", staged, is_db=fname.lower().endswith(SQLITE_EXTS))


def cmd_backup(args: argparse.Namespace) -> dict:
    raw_db = args.db.expanduser()
    if raw_db.is_symlink():
        raise ValueError(f"Refusing symlink source database: {raw_db}")
    src_db, out_path = raw_db.resolve(), args.out.expanduser().resolve()
    if not args.allow_in_repo and (out_path == REPO_ROOT or out_path.is_relative_to(REPO_ROOT)):
        raise ValueError("Refusing to write backup inside repository root (pass --allow-in-repo to override)")
    if not src_db.is_file() or not stat.S_ISREG(os.lstat(raw_db).st_mode):
        raise ValueError(f"Source database must be an existing regular file: {src_db}")
    with tempfile.TemporaryDirectory(prefix="dsh-backup-") as td:
        stage = Path(td)
        db_dst = stage / DB_MEMBER
        user_ver, schema_ver, forget_epoch = _online_snapshot(src_db, db_dst)
        staged: list[tuple[str, Path]] = [(DB_MEMBER, db_dst)]
        _stage_extra(args, stage, staged)
        staged.sort(key=lambda item: item[0])
        manifest = {
            "version": 1, "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "db_member": DB_MEMBER, "db_user_version": user_ver, "db_schema_version": schema_ver,
            "db_forget_epoch": forget_epoch,
            "files": {m: {"sha256": _sha256_file(p), "bytes": p.stat().st_size} for m, p in staged},
        }
        manifest_path = stage / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        def _pack(tmp_arc: Path) -> None:
            with tarfile.open(tmp_arc, "w:gz") as tf:
                tf.add(manifest_path, arcname=MANIFEST_NAME, recursive=False)
                for member, path in staged:
                    tf.add(path, arcname=member, recursive=False)
        _atomic_replace(out_path, _pack)
    return {"ok": True, "action": "backup", "archive": str(out_path), "files": len(manifest["files"]),
            "db_user_version": user_ver, "db_schema_version": schema_ver, "db_forget_epoch": forget_epoch}


def _verify_and_extract(archive: Path, extract_dir: Path) -> tuple[dict, Path, int]:
    arc_path = archive.expanduser().resolve()
    if not arc_path.is_file():
        raise ValueError(f"Archive not found: {arc_path}")
    dest_root, seen, seen_fold, digests = extract_dir.resolve(), set(), set(), {}
    with tarfile.open(arc_path, "r:*") as tf:
        for info in tf.getmembers():
            if info.issym() or info.islnk() or info.isdev() or info.isfifo() or not info.isfile():
                raise ValueError(f"Disallowed tar member type rejected: {info.name!r}")
            rel = _validate_member(info.name)
            member = rel.as_posix()
            folded = member.casefold()
            if member in seen or folded in seen_fold:
                raise ValueError(f"Duplicate or case-colliding tar member rejected: {member!r}")
            seen.add(member); seen_fold.add(folded)
            target = (dest_root / Path(*rel.parts)).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Tar member escapes extraction root: {member!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(info)
            if src is None:
                raise ValueError(f"Unreadable tar member: {member!r}")
            h, nbytes = hashlib.sha256(), 0
            with src, target.open("wb") as out:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    out.write(chunk)
                    h.update(chunk)
                    nbytes += len(chunk)
            digests[member] = (h.hexdigest(), nbytes)
    if MANIFEST_NAME not in seen:
        raise ValueError(f"Missing {MANIFEST_NAME} in archive")
    manifest = json.loads((dest_root / MANIFEST_NAME).read_text(encoding="utf-8"))
    files = manifest.get("files")
    if manifest.get("version") != 1 or not isinstance(files, dict) or (seen - {MANIFEST_NAME}) != set(files):
        raise ValueError("Invalid manifest or member mismatch (missing/extra unmanifested files)")
    for member, meta in files.items():
        if digests[member] != (meta.get("sha256"), meta.get("bytes")):
            raise ValueError(f"Checksum/size mismatch for {member}")
    db_member = manifest.get("db_member", DB_MEMBER)
    if db_member not in files:
        raise ValueError(f"Database member missing from manifest: {db_member}")
    db_file = (dest_root / Path(*PurePosixPath(db_member).parts)).resolve()
    uv, sv, fe = _quick_check(db_file)
    if type(manifest.get("db_user_version")) is not int or manifest.get("db_user_version") != uv or manifest.get("db_schema_version") != sv:
        raise ValueError("Manifest DB version metadata does not match extracted database")
    if "db_forget_epoch" in manifest and (type(manifest["db_forget_epoch"]) is not int or manifest["db_forget_epoch"] != fe):
        raise ValueError(f"Manifest db_forget_epoch ({manifest['db_forget_epoch']!r}) != extracted database ({fe})")
    for member in sorted(files):
        if member.startswith("continuity/") and member.lower().endswith(SQLITE_EXTS):
            _quick_check((dest_root / Path(*PurePosixPath(member).parts)).resolve())
    return manifest, db_file, fe


def cmd_verify(args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="dsh-verify-") as td:
        manifest, _, fe = _verify_and_extract(args.archive, Path(td))
    return {"ok": True, "action": "verify", "archive": str(args.archive.expanduser().resolve()),
            "files": len(manifest["files"]), "db_user_version": manifest.get("db_user_version"),
            "db_schema_version": manifest.get("db_schema_version"), "db_forget_epoch": fe}


def _backup_pre_restore(target_db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pre_bak, idx = target_db.with_name(f"{target_db.name}.pre-restore.{stamp}.bak"), 0
    while pre_bak.exists():
        idx += 1
        pre_bak = target_db.with_name(f"{target_db.name}.pre-restore.{stamp}.{idx}.bak")
    try:
        _atomic_replace(pre_bak, lambda tmp_dst: _online_snapshot(target_db, tmp_dst, read_only_src=True))
    except (sqlite3.DatabaseError, ValueError):
        _atomic_replace(pre_bak, lambda tmp_dst: shutil.copyfile(target_db, tmp_dst))
    return pre_bak


def cmd_restore(args: argparse.Namespace) -> dict:
    target_db = args.db.expanduser().resolve()
    hot_root = args.hot_dir.expanduser().resolve() if args.hot_dir is not None else None
    cont_root = args.continuity_dir.expanduser().resolve() if args.continuity_dir is not None else None
    with tempfile.TemporaryDirectory(prefix="dsh-restore-") as td:
        tmp = Path(td)
        manifest, db_src, archive_epoch = _verify_and_extract(args.archive, tmp)
        plan: list[tuple[Path, Path, bool]] = [(db_src, target_db, True)]
        for member in sorted(manifest["files"]):
            src = (tmp / Path(*PurePosixPath(member).parts)).resolve()
            for prefix, root in (("hot/", hot_root), ("continuity/", cont_root)):
                if member.startswith(prefix) and root is not None:
                    dst = (root / Path(*PurePosixPath(member).relative_to(prefix[:-1]).parts)).resolve()
                    if not dst.is_relative_to(root):
                        raise ValueError(f"Unsafe restore target: {member}")
                    plan.append((src, dst, prefix == "continuity/" and dst.name.lower().endswith(SQLITE_EXTS)))
        if not args.force and (existing := [str(dst) for _, dst, _ in plan if dst.exists()]):
            raise ValueError(f"Refusing to overwrite existing target(s) without --force: {existing}")
        target_epoch = _read_forget_epoch(target_db) if target_db.is_file() else None
        if target_epoch is not None and archive_epoch < target_epoch and not args.allow_forget_rollback:
            raise ValueError(f"Refusing restore: archive forgetEpoch ({archive_epoch}) < target forgetEpoch ({target_epoch}) would resurrect permanently forgotten memories (pass --allow-forget-rollback to override)")
        pre_bak = _backup_pre_restore(target_db) if target_db.is_file() else None
        cleaned = []
        for src, dst, is_sqlite in plan:
            _atomic_replace(dst, lambda tmp_dst, s=src: shutil.copyfile(s, tmp_dst))
            if is_sqlite:
                for suf in SIDECARS:
                    sc = Path(str(dst) + suf)
                    if sc.exists() or sc.is_symlink():
                        sc.unlink()
                        cleaned.append(str(sc))
        _quick_check(target_db)
        gov_ok, idx_ok = _post_restore_audit(target_db)
    return {"ok": True, "action": "restore", "restored_db": str(target_db), "restored_files": len(plan),
            "cleaned_sidecars": cleaned, "pre_restore_backup": str(pre_bak) if pre_bak else None,
            "archive_forget_epoch": archive_epoch, "target_forget_epoch": target_epoch, "governance_ok": gov_ok, "index_ok": idx_ok}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Atomic online WAL backup, verify, and restore for dsh-local-memory.")
    sub = p.add_subparsers(dest="command", required=True)
    b, v, r = sub.add_parser("backup"), sub.add_parser("verify"), sub.add_parser("restore")
    for sp in (b, r):
        sp.add_argument("--db", type=Path, required=True); sp.add_argument("--hot-dir", type=Path, default=None); sp.add_argument("--continuity-dir", type=Path, default=None)
    b.add_argument("--out", type=Path, required=True); b.add_argument("--allow-in-repo", action="store_true")
    for sp in (v, r):
        sp.add_argument("--archive", type=Path, required=True)
    r.add_argument("--force", action="store_true"); r.add_argument("--allow-forget-rollback", action="store_true")
    args = p.parse_args(argv)
    try:
        res = {"backup": cmd_backup, "verify": cmd_verify, "restore": cmd_restore}[args.command](args)
    except Exception as exc:
        print(json.dumps({"ok": False, "action": args.command, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
