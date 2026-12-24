import json
import math
from contextlib import contextmanager
from datetime import datetime, timezone

from .core import db as core_db
from .sandbox_guard import check_connection


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def iso_time(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="milliseconds")


def timestamp(value):
    if type(value) in (int, float):
        if math.isfinite(value):
            return float(value)
        raise ValueError("non-finite timestamp")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


@contextmanager
def transaction(conn):
    check_connection(conn)
    if conn.in_transaction:
        # The outer transaction owns the write, e.g. a queue result or a flush.
        yield
    else:
        with core_db.transaction(conn):
            yield


def check_schema_target(conn):
    """Allow in-memory migrations, and enforce the sandbox on every file target."""
    from .sandbox_guard import DEFAULT_DB

    files = conn.execute("PRAGMA database_list").fetchall()
    if all(row[1] in ("main", "temp") and not row[2] for row in files):
        return
    if check_connection(conn) == DEFAULT_DB.resolve():
        raise PermissionError("protected baseline DEFAULT_DB cannot be opened writable")


def prepare_connection(conn, *, read_only=False):
    """Bootstrap once at open, keeping the offline v4 retag path explicit."""
    from .migrations.index import ensure_schema

    return ensure_schema(conn, read_only=read_only, allow_v4=not read_only, check_target=check_schema_target)


def install_shadow_schema(conn):
    from .migrations.index import ensure_schema

    check_connection(conn)
    ensure_schema(conn, check_target=check_schema_target)


install_retrieval_triggers = install_shadow_schema
install_recall_revision = install_shadow_schema
