"""V5 schema helpers, transaction boundaries, and durable JSONL mirrors."""

from .database_core import check_schema_target, encode, iso_time, timestamp, transaction
from .core import io as core_io
from .migrations import index as migrations
from .migrations.statements import (
    ACTORS, KINDS, PROTECTED, RETENTION, SIDE, TIERS, ZONES, _REVISION_FIELDS, _revision_json,
)
from .retrieval_index import install_retrieval_triggers, install_shadow_schema
from .sandbox_guard import allowed_path, check_connection

SIDE_SCHEMA = "\n".join(SIDE)


def ensure_schema(conn, *, read_only=False):
    return migrations.ensure_schema(conn, read_only=read_only, check_target=check_schema_target)


def _ensure_compatible(conn):
    check_connection(conn)
    ensure_schema(conn)


def ensure_queue_schema(conn):
    check_connection(conn)
    if conn.in_transaction and migrations.detect_v4(conn):
        migrations.ensure_queue_schema(conn)
    else:
        ensure_schema(conn)


ensure_memory_schema = _ensure_compatible
ensure_search_indexes = _ensure_compatible


def ensure_loop_instances(conn):
    _ensure_compatible(conn)
    if not getattr(conn, "read_only", False):
        migrations.backfill_loop_instances(conn)


def add_schema(conn):
    check_connection(conn)
    if conn.in_transaction and migrations.detect_v4(conn):
        migrations.add_v4_schema(conn, ensure_queue_schema)
    else:
        ensure_schema(conn)


def snapshot_merge(conn, mid):
    conn.execute(f"""INSERT INTO memory_revisions(mem_id,snapshot_json)
        SELECT id,{_revision_json('m')} FROM memories m WHERE id=?""", (mid,))


def read_mirror_payloads(conn):
    path = check_connection(conn)
    targets = []
    for privacy in ("normal", "private"):
        auto = conn.execute(
            "SELECT m.*,d.half_life_days,d.quarantine_state,d.last_reinforced_at,d.expires_at "
            "FROM memories m JOIN memory_dynamics d ON d.mem_id=m.id "
            "WHERE m.write_actor='agent_auto' AND m.privacy=? ORDER BY m.id", (privacy,),
        )
        cold = conn.execute("SELECT * FROM cold_archive WHERE privacy=? ORDER BY id", (privacy,))
        targets.append((allowed_path(path.parent / f"auto_memories.{privacy}.jsonl"),
                        "".join(encode(dict(row)) + "\n" for row in auto).encode("utf-8")))
        targets.append((allowed_path(path.parent / f"cold_archive.{privacy}.jsonl"),
                        "".join(encode(dict(row)) + "\n" for row in cold).encode("utf-8")))
    return targets


def write_mirror_payloads(targets):
    for destination, content in targets:
        core_io.atomic_write_bytes(allowed_path(destination), content)


def write_mirrors(conn):
    write_mirror_payloads(read_mirror_payloads(conn))
