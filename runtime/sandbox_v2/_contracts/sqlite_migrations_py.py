"""Linear SQLite schema migrations for raw connections and sandbox shadow connections.

Specs use snake_case keys. A step is a mapping with "from", "to", and a tuple
of complete SQL "statements". Each statement needs its terminating semicolon.
Ownership probes must be read-only. Hooks must leave transaction control here.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import re
import sqlite3
from typing import Any, Protocol, TypeVar


class Connection(Protocol):
    def execute(self, sql: str, parameters: tuple = (), /) -> sqlite3.Cursor: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...


Spec = Mapping[str, Any]
T = TypeVar("T")


class SqliteMigrationError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


def _check(condition: object, code: str, detail: str = "") -> None:
    if not condition:
        raise SqliteMigrationError(code, detail)


def _is_version(value: object) -> bool:
    return type(value) is int and 0 <= value <= 0x7FFF_FFFF


def run_tx(conn: Connection, fn: Callable[[Connection], T]) -> T:
    """Use the connection's commit hook exactly once, at the outer boundary."""
    if getattr(conn, "in_transaction", False):
        # SQLite resolves a repeated savepoint name to the innermost one.
        conn.execute("SAVEPOINT dsh_nested")
        try:
            result = fn(conn)
            conn.execute("RELEASE SAVEPOINT dsh_nested")
            return result
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK TO SAVEPOINT dsh_nested")
                conn.execute("RELEASE SAVEPOINT dsh_nested")
            raise

    # With autocommit=True Python ignores commit() even after an explicit BEGIN.
    automatic = getattr(conn, "autocommit", None) is True
    if automatic:
        conn.autocommit = sqlite3.LEGACY_TRANSACTION_CONTROL
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            result = fn(conn)
            conn.commit()
            return result
        except BaseException:
            conn.rollback()
            raise
    finally:
        if automatic:
            conn.autocommit = True


_TRIVIA = re.compile(r"(?:[\s\ufeff]|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.DOTALL)
_TX_CONTROL = re.compile(r"(?:BEGIN|COMMIT|END|ROLLBACK|SAVEPOINT|RELEASE)\b", re.I)


def _validate_statements(statements: tuple[str, ...]) -> None:
    _check(isinstance(statements, tuple), "INVALID_STATEMENTS")
    for sql in statements:
        _check(isinstance(sql, str) and "\0" not in sql, "INVALID_STATEMENT")
        _check(sqlite3.complete_statement(sql), "INCOMPLETE_STATEMENT")
        start = _TRIVIA.match(sql).end()
        _check(not _TX_CONTROL.match(sql, start), "TRANSACTION_CONTROL_IN_MIGRATION")
        # Ask SQLite where the first complete statement ends. Semicolons in
        # literals, comments and the body of a trigger do not end that statement.
        for delimiter in re.finditer(";", sql):
            end = delimiter.end()
            if sqlite3.complete_statement(sql[:end]):
                _check(_TRIVIA.match(sql, end).end() == len(sql), "MULTIPLE_STATEMENTS")
                break


def validate_migration_chain(migrations: Sequence[Spec], schema_version: int) -> None:
    _check(_is_version(schema_version), "INVALID_SCHEMA_VERSION")
    previous = None
    for step in migrations:
        start, end = step.get("from"), step.get("to")
        _check(
            _is_version(start) and _is_version(end) and end == start + 1
            and (previous is None or previous == start),
            "INVALID_MIGRATION_CHAIN",
        )
        _validate_statements(step.get("statements"))
        previous = end
    _check(previous is None or previous == schema_version, "INVALID_MIGRATION_CHAIN")


def _tables(conn: Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM main.sqlite_master WHERE type = 'table'")
    return {row[0].lower() for row in rows.fetchall()}


def _inspect(conn: Connection, spec: Spec) -> tuple[int, int, set[str], bool]:
    app = conn.execute("PRAGMA main.application_id").fetchone()[0]
    version = conn.execute("PRAGMA main.user_version").fetchone()[0]
    catalog = _tables(conn)
    _check(app in (0, spec["application_id"]), "FOREIGN_APPLICATION_ID")
    _check(version <= spec["schema_version"], "FUTURE_SCHEMA_VERSION")
    _check(_is_version(version), "INVALID_SCHEMA_VERSION")
    fresh = app == 0 and version == 0 and not catalog
    if app == 0 and not fresh:
        detect = spec.get("detect_legacy")
        _check(detect and detect(conn) is True, "UNKNOWN_LEGACY_DATABASE")
    return app, version, catalog, fresh


def _require_tables(catalog: set[str], required: Sequence[str]) -> None:
    for table in required:
        _check(table.lower() in catalog, "MISSING_TABLE", table)


def _post_check(conn: Connection, spec: Spec) -> None:
    catalog = _tables(conn)
    _require_tables(catalog, spec.get("required_tables", ()))
    for table, names in spec.get("required_columns", {}).items():
        _require_tables(catalog, (table,))
        rows = conn.execute("SELECT name FROM pragma_table_xinfo(?, 'main')", (table,))
        columns = {row[0].lower() for row in rows.fetchall()}
        for name in names:
            _check(name.lower() in columns, "MISSING_COLUMN", f"{table}.{name}")
    violation = conn.execute("PRAGMA main.foreign_key_check").fetchone()
    _check(violation is None, "FOREIGN_KEY_VIOLATION", str(violation))
    if hook := spec.get("post_check"):
        _check(hook(conn) is not False, "POST_CHECK_FAILED")


def _backup(conn: Connection, spec: Spec, version: int, file_backed: bool) -> str | None:
    path = spec.get("backup_path")
    if not path and file_backed and spec.get("db_path"):
        base = f"{spec['db_path']}.v{version}.bak"
        path = base
        suffix = 0
        while Path(path).exists():
            suffix += 1
            path = f"{base}.{suffix}"
    if path:
        conn.execute("VACUUM main INTO ?", (str(path),))
        return str(path)
    return None


def _set_version(conn: Connection, version: int) -> None:
    _check(_is_version(version), "INVALID_SCHEMA_VERSION")
    conn.execute(f"PRAGMA main.user_version = {version}")


def _migrate(conn: Connection, spec: Spec, version: int, legacy: bool) -> None:
    target = spec["schema_version"]
    migrations = spec.get("migrations", ())
    helpers = {"run_tx": run_tx, "schema_version": target}
    if legacy and (converge := spec.get("converge_legacy")):
        # An explicit return value overrides the usual chain-start baseline.
        baseline = converge(conn, helpers)
        if baseline is None:
            baseline = max(version, migrations[0]["from"] if migrations else target)
        _check(_is_version(baseline) and version <= baseline <= target, "INVALID_LEGACY_VERSION")
        version = baseline
        _set_version(conn, version)
    for step in migrations:
        if step["from"] < version:
            continue
        _check(step["from"] == version, "MISSING_MIGRATION", str(version))
        for statement in step["statements"]:
            conn.execute(statement)
        if apply := step.get("apply"):
            apply(conn, helpers)
        version = step["to"]
        _set_version(conn, version)
    _check(version == target, "MISSING_MIGRATION", str(version))


def prepare_schema(conn: Connection, spec: Spec) -> dict[str, Any]:
    """Validate identity before changing persistent settings, then migrate atomically.

    Required keys are application_id and schema_version. Supply init_statements
    for a fresh store, migrations for older versions, and required_tables and
    required_columns (a table-to-column-names mapping) for catalog validation.
    db_path opts into automatic backups. backup_path specifies a destination.
    """
    app_id, target = spec["application_id"], spec["schema_version"]
    _check(_is_version(app_id) and app_id != 0, "INVALID_APPLICATION_ID")
    _check(_is_version(target), "INVALID_SCHEMA_VERSION")
    app, version, _, fresh = _inspect(conn, spec)
    if spec.get("read_only") is True:
        return {
            "ok": True, "read_only": True, "version": version,
            "needs_migration": version < target or app == 0,
        }

    _check(not getattr(conn, "in_transaction", False), "TRANSACTION_ALREADY_OPEN")
    _validate_statements(spec.get("init_statements", ()))
    validate_migration_chain(spec.get("migrations", ()), target)
    databases = conn.execute("PRAGMA database_list").fetchall()
    file_backed = any(row[1] == "main" and row[2] for row in databases)
    result = {"ok": True, "read_only": False, "version": target}
    if not fresh and (app == 0 or version < target):
        backup = _backup(conn, spec, version, file_backed)
        if backup:
            result["backup_path"] = backup
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = FULL")
    if file_backed and not spec.get("disable_wal"):
        conn.execute("PRAGMA main.journal_mode = WAL").fetchone()

    def install(db: Connection) -> None:
        current_app, current_version, catalog, empty = _inspect(db, spec)
        if current_app == app_id and current_version == target:
            _require_tables(catalog, spec.get("required_tables", ()))
            return
        if empty:
            for statement in spec.get("init_statements", ()):
                db.execute(statement)
            _set_version(db, target)
        else:
            _migrate(db, spec, current_version, current_app == 0)
        if current_app == 0:
            db.execute(f"PRAGMA main.application_id = {app_id}")
        _post_check(db, spec)

    run_tx(conn, install)
    return result
