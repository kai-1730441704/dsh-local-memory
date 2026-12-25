"""Linear physical upgrades for V5 memory databases."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable, TypedDict

from .._contracts.sqlite_migrations_py import SqliteMigrationError, prepare_schema, run_tx
from ..policy_tuning import LOOP_POLICY
from . import execute_all, statements as sql

_PROTECTED_DEFAULT_DB = (Path(__file__).resolve().parent.parent / "mem_v2.sqlite").resolve()


def _guard_default_db(conn):
    files = conn.execute("PRAGMA database_list").fetchall()
    for row in files:
        if row[1] == "main" and row[2] and Path(row[2]).resolve() == _PROTECTED_DEFAULT_DB:
            raise PermissionError("protected baseline DEFAULT_DB cannot be opened writable")


APPLICATION_ID = 0x44534D00
SCHEMA_VERSION = 4
SEMANTIC_VERSION = "5"

MigrationStep = TypedDict("MigrationStep", {
    "from": int, "to": int, "statements": tuple[str, ...], "apply": Callable,
})


class MigrationSpec(TypedDict):
    application_id: int
    schema_version: int
    init_statements: tuple[str, ...]
    migrations: tuple[MigrationStep, ...]
    detect_legacy: Callable
    converge_legacy: Callable
    required_tables: tuple[str, ...]
    required_columns: dict
    post_check: Callable
    disable_wal: bool


def table_info(conn, table):
    return conn.execute("SELECT * FROM pragma_table_info(?, 'main')", (table,)).fetchall()


def table_columns(conn, table):
    return {row[1] for row in table_info(conn, table)}


def _add_columns(conn, table):
    existing = table_columns(conn, table)
    additions = sql.ADDITIONS[table]
    execute_all(conn, tuple(stmt for name, stmt in additions.items() if name not in existing))
    return additions.keys() - existing


def _table_sql(conn, name):
    row = conn.execute("SELECT sql FROM main.sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row[0] if row else ""


def _recognize(conn, semantic):
    if (conn.execute("PRAGMA main.application_id").fetchone()[0] != 0 or
            conn.execute("PRAGMA main.user_version").fetchone()[0] not in (0, 4)):
        return False
    signature = {
        "meta": {"k", "v"},
        "memories": {"id", "subject", "body", "kind", "content_hash", "created_at", "status"},
        "chunks": {"id", "mem_id", "source", "text", "heading_full", "status"},
    }
    if semantic == SEMANTIC_VERSION:
        signature["memories"].update(("zone", "tier", "retention_tier"))
        signature["chunks"].update(("zone", "tier", "kind"))
    for name, required in signature.items():
        if not _table_sql(conn, name) or not required <= table_columns(conn, name):
            return False
    version = conn.execute("SELECT v FROM main.meta WHERE k='schema_version'").fetchone()
    return version is not None and version[0] == semantic


def detect_legacy(conn):
    return _recognize(conn, SEMANTIC_VERSION)


def detect_v4(conn):
    return _recognize(conn, "4")


def _upgrade_core(conn, helpers):
    for table in ("retire_ledger", "hot_proposals", "memories", "chunks"):
        _add_columns(conn, table)
    execute_all(conn, sql.GOVERNANCE + sql.MEMORY)


def ensure_queue_schema(conn):
    _add_columns(conn, "llm_task_queue")


def _upgrade_side(conn, helpers):
    helpers.get("ensure_queue_schema", ensure_queue_schema)(conn)
    if "actor" in _add_columns(conn, "prospective_loops"):
        execute_all(conn, (
            f"""UPDATE prospective_loops SET expires_at=due_at+3600*CASE WHEN kind IN ('lf','pr')
                THEN {LOOP_POLICY['care_grace_hours']} ELSE {LOOP_POLICY['grace_hours']} END
                WHERE status='active' AND expires_at=due_at+6*3600;""",
        ))
    execute_all(conn, sql.LOOPS)


def backfill_loop_instances(conn):
    run_tx(conn, lambda db: execute_all(db, sql.LOOP_INSTANCES))


_SHADOW_ID = ("INSERT OR IGNORE INTO meta(k,v) VALUES('shadow_id',hex(randomblob(16)));",)
_TRIGGERS = sql.RETRIEVAL_TRIGGERS + sql.RECALL_TRIGGERS


def _upgrade_search(conn, helpers):
    columns = table_columns(conn, "clean_fts")
    if columns == {"body", "title"} and "using fts5" in _table_sql(conn, "clean_fts").lower():
        execute_all(conn, ("DROP TABLE clean_fts;", sql.CLEAN_FTS))
    elif not {"body", "title", "keywords"} <= columns:
        raise SqliteMigrationError("UNKNOWN_FTS_LAYOUT")
    execute_all(conn, sql.REFRESH_TRIGGERS + _TRIGGERS + _SHADOW_ID)
    execute_all(conn, (
        """INSERT OR IGNORE INTO cfts_dirty SELECT c.id,'initial',unixepoch() FROM chunks c
            WHERE changes() > 0 OR (
                c.status='live'
                AND (c.mem_id IS NULL OR EXISTS (SELECT 1 FROM memories m WHERE m.id=c.mem_id AND m.status='live'))
                AND (NOT EXISTS (SELECT 1 FROM clean_fts WHERE rowid=c.id)
                     OR NOT EXISTS (SELECT 1 FROM retrieval_features WHERE chunk_id=c.id))
            );""",
    ))


MIGRATIONS: tuple[MigrationStep, ...] = (
    {"from": 0, "to": 1, "statements": sql.CORE + sql.SHADOW, "apply": _upgrade_core},
    {"from": 1, "to": 2, "statements": sql.SIDE, "apply": _upgrade_side},
    {"from": 2, "to": 3, "statements": (), "apply": lambda c, h: None},
    {"from": 3, "to": 4, "statements": sql.SEARCH_INDEXES, "apply": _upgrade_search},
)

INIT_STATEMENTS = (
    *sql.CORE, *sql.GOVERNANCE, *sql.MEMORY, *sql.SIDE, *sql.LOOPS,
    *sql.SHADOW, *sql.SEARCH_INDEXES, *_TRIGGERS, *_SHADOW_ID,
    "INSERT INTO meta(k,v) VALUES('schema_version','5');",
)


def _replay(conn, helpers):
    for step in MIGRATIONS:
        execute_all(conn, step["statements"])
        step["apply"](conn, helpers)


def converge_legacy(conn, helpers):
    if conn.execute("PRAGMA main.user_version").fetchone()[0] == 0:
        return 0
    _replay(conn, helpers)
    return SCHEMA_VERSION


def _finish(conn):
    version = conn.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()
    if not version or version[0] != SEMANTIC_VERSION:
        raise SqliteMigrationError("INVALID_SEMANTIC_VERSION")
    execute_all(conn, (
        "INSERT OR REPLACE INTO meta(k,v) SELECT 'migration_cookie',schema_version FROM pragma_schema_version;",
    ))


SPEC: MigrationSpec = {
    "application_id": APPLICATION_ID, "schema_version": SCHEMA_VERSION,
    "init_statements": INIT_STATEMENTS, "migrations": MIGRATIONS,
    "detect_legacy": detect_legacy, "converge_legacy": converge_legacy, "post_check": _finish,
    "required_tables": ("meta", "memories", "chunks", "vectors", "memory_dynamics", "clean_fts",
                        "cfts_dirty", "retrieval_features", "vector_dirty", "vector_changes",
                        "prospective_loops"),
    "required_columns": {name: tuple(fields) for name, fields in sql.COLUMNS.items()},
    "disable_wal": True,
}


def _identity(conn):
    app = conn.execute("PRAGMA main.application_id").fetchone()[0]
    version = conn.execute("PRAGMA main.user_version").fetchone()[0]
    if app not in (0, APPLICATION_ID):
        raise SqliteMigrationError("FOREIGN_APPLICATION_ID")
    if version > SCHEMA_VERSION:
        raise SqliteMigrationError("FUTURE_SCHEMA_VERSION")
    if version < 0:
        raise SqliteMigrationError("INVALID_SCHEMA_VERSION")
    return app, version


def _current(conn):
    try:
        row = conn.execute("""SELECT
            (SELECT v FROM main.meta WHERE k='schema_version'),
            (SELECT v FROM main.meta WHERE k='migration_cookie') = CAST(schema_version AS TEXT)
            FROM pragma_schema_version WHERE EXISTS (
                SELECT 1 FROM main.sqlite_master WHERE type='table' AND name='chunks')""").fetchone()
    except sqlite3.OperationalError as error:
        if "no such table" not in str(error):
            raise
        raise SqliteMigrationError("MISSING_TABLE", "meta") from error
    if not row:
        raise SqliteMigrationError("MISSING_TABLE", "chunks")
    if row[0] != SEMANTIC_VERSION:
        raise SqliteMigrationError("INVALID_SEMANTIC_VERSION")
    return True, bool(row[1])


def _repair(conn):
    if _identity(conn) != (APPLICATION_ID, SCHEMA_VERSION):
        raise SqliteMigrationError("DATABASE_CHANGED")
    _, intact = _current(conn)
    if not intact:
        _replay(conn, {})
        if conn.execute("PRAGMA main.foreign_key_check").fetchone():
            raise SqliteMigrationError("FOREIGN_KEY_VIOLATION")
        _finish(conn)


def ensure_schema(conn, *, read_only=False, allow_v4=False, check_target=None):
    read_only = (
        read_only
        or getattr(conn, "read_only", False)
        or bool(conn.execute("PRAGMA query_only").fetchone()[0])
    )
    guard = check_target or _guard_default_db
    app, version = _identity(conn)
    if allow_v4 and not app and detect_v4(conn):
        return {"ok": True, "version": version, "read_only": read_only, "needs_migration": True}
    if (app, version) == (APPLICATION_ID, SCHEMA_VERSION):
        _, intact = _current(conn)
        pending = not intact
        if pending and not read_only:
            guard(conn)
            run_tx(conn, _repair)
        return {"ok": True, "version": version, "read_only": read_only, "needs_migration": read_only and pending}
    if not app and not version and conn.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='view' AND NOT EXISTS "
            "(SELECT 1 FROM main.sqlite_master WHERE type='table')").fetchone():
        raise SqliteMigrationError("UNKNOWN_LEGACY_DATABASE")
    return _prepare(conn, {**SPEC, "read_only": read_only}, check_target=guard)


def _prepare(conn, spec, *, check_target=None):
    if not spec.get("read_only") and conn.execute("PRAGMA query_only").fetchone()[0]:
        spec = {**spec, "read_only": True}
    if not spec.get("read_only"):
        (check_target or _guard_default_db)(conn)
        if "db_path" not in spec:
            main_path = next((row[2] for row in conn.execute("PRAGMA database_list").fetchall()
                              if row[1] == "main" and row[2]), None)
            if main_path:
                spec = {**spec, "db_path": main_path}
    result = prepare_schema(conn, spec)
    if not result["read_only"]:
        execute_all(conn, ("PRAGMA main.journal_mode=WAL;",))
    return result


def preflight_wal(path, timeout):
    with path.open("rb") as stream:
        header = stream.read(72)
    if header[18:20] != b"\x02\x02":
        return
    app = int.from_bytes(header[68:72], signed=True)
    version = int.from_bytes(header[60:64], signed=True)
    if app == APPLICATION_ID and 0 <= version <= SCHEMA_VERSION:
        return
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout)) as probe:
        ensure_schema(probe, read_only=True, allow_v4=True)


def add_v4_schema(conn, queue_hook):
    if _identity(conn)[0] or not conn.in_transaction or not detect_v4(conn):
        raise SqliteMigrationError("UNKNOWN_LEGACY_DATABASE")
    _replay(conn, {"ensure_queue_schema": queue_hook})
