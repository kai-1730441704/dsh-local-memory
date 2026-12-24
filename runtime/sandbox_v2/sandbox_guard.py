"""Filesystem boundaries shared by every sandbox entry point."""

import os
import sqlite3
import stat
import tempfile
from contextlib import closing, suppress
from pathlib import Path

from .policy_tuning import owner_date

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "mem.sqlite"
DEFAULT_DB = ROOT / "mem_v2.sqlite"


def require_enabled():
    if os.environ.get("DSH_MEM_SANDBOX") != "1":
        raise PermissionError("DSH_MEM_SANDBOX=1 is required")


def allowed_path(path):
    require_enabled()
    path = Path(path).absolute()
    resolved = path.resolve()
    roots = [ROOT]
    test_root = os.environ.get("DSH_MEM_SANDBOX_TEST_ROOT")
    if test_root:
        temp = Path(tempfile.gettempdir()).resolve()
        root = Path(test_root).resolve()
        if root == temp or not root.is_relative_to(temp):
            raise PermissionError("test root must be a dedicated temporary directory")
        roots.append(root)
    allowed_roots_env = os.environ.get("DSH_MEM_ALLOWED_ROOTS", "")
    if allowed_roots_env:
        temp = Path(tempfile.gettempdir()).resolve()
        baseline_resolved = BASELINE.resolve()
        for raw_entry in allowed_roots_env.split(os.pathsep):
            entry = raw_entry.strip()
            if not entry:
                continue
            cand = Path(entry).resolve()
            if cand == Path(cand.anchor):
                raise PermissionError("allowed root cannot be a filesystem root")
            if cand == temp:
                raise PermissionError("allowed root cannot be the bare temp directory")
            if cand == baseline_resolved or baseline_resolved.is_relative_to(cand):
                raise PermissionError("allowed root cannot cover baseline database")
            roots.append(cand)
    if not any(resolved.is_relative_to(root) for root in roots):
        raise PermissionError("path escapes sandbox_v2")
    if resolved == BASELINE.resolve() or path.is_symlink():
        raise PermissionError("sandbox path aliases another file")
    try:
        info = resolved.stat()
    except FileNotFoundError:
        info = None
    if info and stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise PermissionError("hard-linked sandbox file")
    return resolved


def database_path(path=None):
    path = allowed_path(DEFAULT_DB if path is None else path)
    if path in (ROOT, path.parent) or path.is_dir():
        raise PermissionError("a sandbox database file is required")
    # Resolve the stable database parent, then lstat each leaf once. SQLite
    # may unlink or recreate sidecars during another connection's close.
    for name in (*(path.name + suffix for suffix in ("-wal", "-shm", "-journal", ".lock")),
                 "." + path.name + ".lock"):
        try:
            info = path.with_name(name).lstat()
        except FileNotFoundError:
            continue
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise PermissionError("unsafe sandbox database sidecar")
    return path


def cache_dir(path):
    cache = database_path(path).parent / "cache"
    # A cache junction to another database's directory also breaks isolation.
    if allowed_path(cache) != cache:
        raise PermissionError("cache must be adjacent to the database")
    return cache


def check_connection(conn):
    files = conn.execute("PRAGMA database_list").fetchall()
    if any(row[1] not in ("main", "temp") for row in files):
        raise PermissionError("attached databases are forbidden")
    return database_path(next(row[2] for row in files if row[1] == "main"))


class ShadowConnection(sqlite3.Connection):
    """Publish FTS in the same commit as its source rows on sandbox writers."""
    def _publish(self):
        if (self.in_transaction and not getattr(self, "read_only", False) and self.execute(
                "SELECT 1 FROM sqlite_master WHERE name='cfts_dirty'").fetchone()
                and self.execute("SELECT 1 FROM cfts_dirty LIMIT 1").fetchone()):
            from .retrieval_index import sync_clean_fts_incremental
            sync_clean_fts_incremental(self)

    def _prime_reader(self):
        # SQLite normally advances a shared-memory read mark on the first
        # read of each WAL snapshot. Let the writer take that read. A busy
        # reader slot cannot turn an already durable commit into a failure.
        with suppress(sqlite3.Error):
            self.execute("PRAGMA main.data_version").fetchone()

    def commit(self):
        pending = self.in_transaction
        self._publish()
        super().commit()
        if pending:
            self._prime_reader()

    def __exit__(self, typ, value, tb):
        if typ is None:
            try:
                self._publish()
            except BaseException:
                self.rollback()
                raise
        pending = typ is None and self.in_transaction
        result = super().__exit__(typ, value, tb)
        if pending:
            self._prime_reader()
        return result


def check_schema_target(conn):
    """Allow in-memory migrations, and enforce the sandbox on every file target."""
    files = conn.execute("PRAGMA database_list").fetchall()
    if all(row[1] in ("main", "temp") and not row[2] for row in files):
        return
    if check_connection(conn) == DEFAULT_DB.resolve():
        raise PermissionError("protected baseline DEFAULT_DB cannot be opened writable")


def connect(path=None, *, create=False, read_only=False, timeout=0.15):
    path = database_path(path)
    if not read_only and path.resolve() == DEFAULT_DB.resolve():
        raise PermissionError("protected baseline DEFAULT_DB cannot be opened writable")
    if (read_only or not create) and not path.is_file():
        raise FileNotFoundError(path)
    if create and not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)

    from .migrations.index import ensure_schema, preflight_wal

    wal = path.with_name(path.name + "-wal")
    journal = path.with_name(path.name + "-journal")
    try:
        wal_nonempty = wal.stat().st_size > 0
    except FileNotFoundError:
        wal_nonempty = False
    quiescent = not wal_nonempty and not journal.exists()
    immutable_uri = path.as_uri() + "?mode=ro&immutable=1"
    if read_only:
        # Immutable bypasses the WAL, so only use it for a checkpointed file.
        # Even an empty WAL can belong to a live writer. A reader must see
        # commits made during inference when it rechecks the privacy epoch.
        has_index = path.with_name(path.name + "-shm").exists()
        if wal_nonempty and not has_index:
            # SQLite would have to build a new index before reading this WAL.
            raise sqlite3.OperationalError("read-only WAL requires an existing shared-memory index")
        shared = wal.exists() and has_index and path != DEFAULT_DB
        uri = immutable_uri if quiescent and not shared else path.as_uri() + "?mode=ro"
    else:
        # Even a read of a WAL-mode header through a writer can create sidecars.
        # Check ownership on the immutable image first when no WAL is active.
        if quiescent and path.is_file():
            preflight_wal(path, timeout)
        uri = path.as_uri() + ("?mode=rwc" if create else "?mode=rw")
    conn = sqlite3.connect(uri, uri=True, timeout=timeout, factory=ShadowConnection)
    try:
        conn.read_only = read_only
        if read_only:
            conn.execute("PRAGMA query_only=ON")
        conn.row_factory = sqlite3.Row
        conn.create_function("dsh_owner_date", 1, owner_date)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA temp_store=MEMORY")
        ensure_schema(conn, read_only=read_only, allow_v4=not read_only, check_target=check_schema_target)
        return conn
    except BaseException:
        conn.close()
        raise


def clone_snapshot(source, destination):
    source, destination = database_path(source), database_path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    wal = source.with_name(source.name + "-wal")
    shm = source.with_name(source.name + "-shm")
    journal = source.with_name(source.name + "-journal")
    try:
        wal_size = wal.stat().st_size
    except FileNotFoundError:
        wal_size = None
    if journal.exists() or wal_size:
        raise RuntimeError("snapshot has uncheckpointed SQLite changes")
    # SQLite's backup API takes a consistent read snapshot even when a
    # zero-length WAL and SHM remain from an earlier read-only open.
    clean = (wal_size is None and not shm.exists()) or (source.resolve() == DEFAULT_DB.resolve() and not wal_size)
    reader = sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True) if clean else connect(source, read_only=True)
    with closing(reader):
        with closing(connect(destination, create=True)) as writer:
            reader.backup(writer)

