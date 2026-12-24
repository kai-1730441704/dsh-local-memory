"""Core regression tests for the DSH Local Memory Python runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = REPO_ROOT / "runtime"
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))


def _make_worker(tmp_path: Path, *, cloud_llm_enabled: bool = False):
    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    from sandbox_v2.worker_v2 import WorkerV2

    db_path = tmp_path / "mem_v2.sqlite"
    hot_dir = tmp_path / "runtime"
    hot_dir.mkdir(parents=True, exist_ok=True)
    worker = WorkerV2(
        db_path,
        hot_dir=hot_dir,
        background=False,
        prewarm=False,
        embedder=None,
        reranker=None,
        retrieval_profile="c1_live",
        cloud_llm_enabled=cloud_llm_enabled,
        route_status="disabled" if not cloud_llm_enabled else "ready",
    )
    return worker, db_path, hot_dir


def _rpc(worker, method: str, params: dict | None = None, rid: int = 1):
    req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
    reply = worker._dispatch_one(req)
    assert reply is not None
    return reply


def test_schema_init_and_health(tmp_path: Path):
    worker, db_path, _ = _make_worker(tmp_path)
    try:
        resp = _rpc(worker, "health.status")
        assert "result" in resp, resp
        res = resp["result"]
        assert res["audit"]["ok"] is True
        assert res["state"] == "READY"
        assert res["index_generation"]
        app_id = worker._anchor.execute("PRAGMA main.application_id").fetchone()[0]
        assert app_id == 0x44534D00
        schema_ver = worker._anchor.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()[0]
        assert schema_ver == "5"
    finally:
        worker.close()


def test_c1_retrieval_and_supersession_resurrection(tmp_path: Path):
    from sandbox_v2.core import governance as core_gov, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        r1 = _rpc(
            worker,
            "memory.edit_or_create",
            {
                "subject": "Kestrel-Redis",
                "text": "Project Kestrel-Redis uses Redis on port 6379 for session cache.",
                "kind": "fact",
                "importance": 4,
            },
        )
        old_id = int(r1["result"]["id"])
        r2 = _rpc(
            worker,
            "memory.edit_or_create",
            {
                "subject": "Kestrel-Postgres",
                "text": "Project Kestrel-Redis migrated from Redis to PostgreSQL 16 UNLOGGED tables on port 5432.",
                "kind": "fact",
                "importance": 5,
            },
        )
        new_id = int(r2["result"]["id"])

        with connect(db_path) as conn:
            with transaction(conn):
                # Mark old memory as agent_auto so automatic supersession retirement is permitted.
                conn.execute("UPDATE memories SET write_actor='agent_auto' WHERE id=?", (old_id,))
                conn.execute("UPDATE chunks SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                conn.execute("UPDATE memory_dynamics SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                retired = core_gov.retire_memory_automatically(
                    conn, old_id, "single_slot_conflict", superseded_by=new_id
                )
                assert retired >= 1
                core_text.project_supersessions(conn, old_id)

        recall = _rpc(
            worker,
            "recall.query",
            {
                "query": "Kestrel-Redis session cache",
                "purpose": "active",
                "mode": "fts",
                "retrieval_profile": "c1_live",
                "k": 5,
            },
        )["result"]
        mem_ids = [item["mem_id"] for item in recall["items"]]
        assert new_id in mem_ids
        assert old_id not in mem_ids
    finally:
        worker.close()


def test_permanent_forget_zero_resurrection(tmp_path: Path):
    worker, _, _ = _make_worker(tmp_path)
    try:
        secret_note = "Temporary project codename NebulaX runs on internal host 10.20.30.40."
        created = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "NebulaX", "text": secret_note, "kind": "fact", "importance": 3},
        )["result"]
        mid = created["id"]
        gen = created["index_generation"]

        preview = _rpc(
            worker,
            "memory.retire_preview",
            {"target_type": "memory", "target_key": mid, "index_generation": gen},
        )["result"]

        forgot = _rpc(
            worker,
            "memory.forget",
            {
                "target_type": "memory",
                "target_key": mid,
                "target_revision": preview["target_revision"],
                "index_generation": gen,
            },
        )["result"]
        assert forgot["forgetEpoch"] >= 1

        # Zero search hits and zero plaintext in forget_tombstones.
        search = _rpc(worker, "memory.search", {"q": "NebulaX"})["result"]
        assert search["items"] == []
        tombstones = [r[0] for r in worker._anchor.execute("SELECT digest FROM forget_tombstones").fetchall()]
        assert len(tombstones) >= 1
        assert all(len(d) == 64 and "NebulaX" not in d for d in tombstones)

        # Re-inserting identical text must be blocked by tombstones.
        retry = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "NebulaX", "text": secret_note, "kind": "fact"},
        )
        assert "error" in retry
        assert "permanently_forgotten" in retry["error"]["message"]
    finally:
        worker.close()


def test_hot_layer_cas_correction_invariant_and_rollback(tmp_path: Path):
    worker, _, hot_dir = _make_worker(tmp_path)
    try:
        mem_md = hot_dir / "MEMORY.md"
        initial = "## Workspace Rule\n〔教训·勿再犯〕Never push directly to main without running CI.\n\n§\n\n## Note\nUse ruff for linting.\n"
        mem_md.write_text(initial, encoding="utf-8")

        # Stale SHA must fail CAS.
        bad_cas = _rpc(
            worker,
            "hot.propose",
            {
                "target_file": "MEMORY.md",
                "new_text": "## Note\nUse ruff for linting.\n",
                "reason": "stale sha check",
                "file_sha256": "0" * 64,
            },
        )
        assert "error" in bad_cas

        # Propose dropping the protected correction section.
        prop = _rpc(
            worker,
            "hot.propose",
            {
                "target_file": "MEMORY.md",
                "new_text": "## Note\nUse ruff for linting.\n",
                "reason": "prune old section",
            },
        )["result"]
        pid = prop["proposal"]["id"]
        gen = prop["index_generation"]

        listed = _rpc(worker, "hot.list_proposals", {"status": "pending"})["result"]["proposals"]
        assert any(p["id"] == pid and p["requires_correction_confirmation"] is True for p in listed)

        # Applying without confirm_correction must be rejected.
        blocked = _rpc(
            worker,
            "hot.apply",
            {"proposal_id": pid, "confirm_correction": False, "index_generation": gen},
        )
        assert "error" in blocked
        assert mem_md.read_text(encoding="utf-8") == initial

        # Applying with explicit confirmation succeeds.
        applied = _rpc(
            worker,
            "hot.apply",
            {"proposal_id": pid, "confirm_correction": True, "index_generation": gen},
        )
        assert "result" in applied, applied
        assert mem_md.read_text(encoding="utf-8") == "## Note\nUse ruff for linting.\n"

        # Rollback via oplog restores exact original bytes.
        ops = _rpc(worker, "oplog.list", {"limit": 10})["result"]["entries"]
        hot_op = next(op for op in ops if op["op"] == "hot_patch")
        rb = _rpc(
            worker,
            "oplog.rollback",
            {
                "oplog_id": hot_op["id"],
                "confirm_correction": True,
                "index_generation": hot_op["index_generation"],
            },
        )
        assert "result" in rb, rb
        assert mem_md.read_text(encoding="utf-8") == initial
    finally:
        worker.close()


def test_dynamics_cold_archive_and_contested_quarantine(tmp_path: Path):
    from sandbox_v2 import dynamics_engine as dynamics
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        with connect(db_path) as conn:
            mids = dynamics.write_window(
                conn,
                [
                    {
                        "subject": "Build Tool",
                        "body": "The user prefers pnpm over npm for TypeScript monorepos.",
                        "kind": "preference",
                        "zone": "work",
                        "retention_tier": "L_long",
                        "importance": 4,
                    }
                ],
                session_id="sess-1",
            )
            assert len(mids) == 1
            mid = mids[0]

            # Archive a separate item to cold_archive and verify sub-50ms FTS search.
            aid = dynamics.archive_row(
                conn,
                source_ref="archive/demo/1",
                subject="Legacy Deployment",
                body="Legacy staging cluster used Nomad 1.7 with Consul Connect service mesh.",
                privacy="normal",
                zone="work",
                now=time.time() - 86400 * 60,
                mem_id=None,
                half_life=14.0,
            )
            assert aid is not None
            cold_hits = dynamics.cold_search(conn, "Nomad Consul Connect", allow_private=False, timeout_ms=50)
            assert len(cold_hits) == 1
            assert cold_hits[0]["archive_id"] == aid

        # Contest via serious denial turn.
        turn = _rpc(
            worker,
            "memory.turn",
            {
                "session_id": "sess-1",
                "text": "你记错了，别再记这条 Build Tool，我从来不用 pnpm",
                "memory_id": mid,
            },
        )["result"]
        assert mid in turn["contested"]

        # Contested memory must be listed in quarantine and hidden from recall.
        qlist = _rpc(worker, "memory.contested_list")["result"]["items"]
        assert any(item["id"] == mid for item in qlist)
        recall_hidden = _rpc(
            worker, "recall.query", {"query": "TypeScript pnpm monorepos", "mode": "fts", "purpose": "active"}
        )["result"]
        assert all(item["mem_id"] != mid for item in recall_hidden["items"])

        # Restore from quarantine -> visible again.
        resolved = _rpc(worker, "memory.contested_resolve", {"memory_id": mid, "action": "restore"})["result"]
        assert resolved["state"] == "restored"
        recall_restored = _rpc(
            worker, "recall.query", {"query": "TypeScript pnpm monorepos", "mode": "fts", "purpose": "active"}
        )["result"]
        assert any(item["mem_id"] == mid for item in recall_restored["items"])
    finally:
        worker.close()


def test_anti_hallucination_cloud_schema_grounding(tmp_path: Path):
    from sandbox_v2 import cloud_schema as contract, windows
    from sandbox_v2.sandbox_guard import connect

    worker, db_path, _ = _make_worker(tmp_path, cloud_llm_enabled=True)
    try:
        turns = [
            {"role": "user", "text": "我不喜欢吃香菜，每次点菜都会备注不要香菜。", "turn_id": "t0"},
            {"role": "user", "text": "朋友说他每天早上跑十公里去上班。", "turn_id": "t1"},
            {"role": "user", "text": "我写的小说里主角常年住在火星地下城。", "turn_id": "t2"},
            {"role": "user", "text": "我平时写 Python 习惯用 pytest 和 ruff。", "turn_id": "t3"},
        ]
        # 1. Negation flip rejected
        assert not contract.grounded(
            {
                "subject": "饮食偏好",
                "body": "用户喜欢吃香菜",
                "kind": "preference",
                "zone": "daily",
                "privacy": "normal",
                "retention_tier": "L_long",
                "importance": 4,
                "evidence_turn": 0,
                "evidence_quote": "我不喜欢吃香菜",
            },
            "memories",
            turns[0],
        )
        # 2. Reported speech rejected
        assert not contract.grounded(
            {
                "subject": "运动习惯",
                "body": "每天早上跑十公里去上班",
                "kind": "fact",
                "zone": "daily",
                "privacy": "normal",
                "retention_tier": "T2_14d",
                "importance": 3,
                "evidence_turn": 1,
                "evidence_quote": "朋友说他每天早上跑十公里去上班",
            },
            "memories",
            turns[1],
        )
        # 3. Fiction framing rejected
        assert not contract.grounded(
            {
                "subject": "居住地",
                "body": "常年住在火星地下城",
                "kind": "fact",
                "zone": "daily",
                "privacy": "normal",
                "retention_tier": "L_long",
                "importance": 3,
                "evidence_turn": 2,
                "evidence_quote": "我写的小说里主角常年住在火星地下城",
            },
            "memories",
            turns[2],
        )
        # 4. Valid firsthand grounded preference accepted & persisted via apply_task
        payload = {
            "session_id": "sess-distill",
            "window_id": "win-1",
            "turns": turns,
            "created_at": time.time(),
            "memory_ids": [],
            "reserved": 0,
        }
        model_output = {
            "memories": [
                {
                    "subject": "饮食偏好",
                    "body": "用户喜欢吃香菜",
                    "kind": "preference",
                    "zone": "daily",
                    "privacy": "normal",
                    "retention_tier": "L_long",
                    "importance": 4,
                    "evidence_turn": 0,
                    "evidence_quote": "我不喜欢吃香菜",
                },
                {
                    "subject": "Python",
                    "body": "平时写 Python 习惯用 pytest 和 ruff",
                    "kind": "preference",
                    "zone": "work",
                    "privacy": "normal",
                    "retention_tier": "L_long",
                    "importance": 4,
                    # Note: turns[2] (fiction) is pre-filtered out by user_objects(), so turns[3] is index 2!
                    "evidence_turn": 2,
                    "evidence_quote": "我平时写 Python 习惯用 pytest 和 ruff",
                },
            ],
            "prospective": [],
            "assistant_promises": [],
        }
        with connect(db_path) as conn:
            saved = windows.apply_task(conn, "window_distill", payload, model_output)
            assert len(saved["memory_ids"]) == 1
            row = conn.execute("SELECT subject, body FROM memories WHERE id=?", (saved["memory_ids"][0],)).fetchone()
            assert "pytest" in row["body"] and "香菜" not in row["body"]
    finally:
        worker.close()


def test_deferred_recall_confirm_and_abort_non_reinforcement(tmp_path: Path):
    worker, db_path, _ = _make_worker(tmp_path)
    try:
        created = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "Editor Choice", "text": "Prefer Neovim with Lua LSP config.", "kind": "preference"},
        )["result"]
        mid = int(created["id"])

        recalled = _rpc(
            worker,
            "recall.query",
            {
                "session_id": "sess-confirm",
                "query": "Neovim Lua LSP",
                "current_user_text": "What editor config do I use for Neovim Lua LSP?",
                "purpose": "active",
                "mode": "fts",
                "turnId": "turn-1",
                "authVersion": 1,
                "defer_confirmation": True,
            },
        )["result"]
        cid = recalled["confirmation_id"]
        binding = recalled["binding"]
        assert cid

        # Aborted stream MUST NOT reinforce or confirm.
        aborted = _rpc(
            worker,
            "recall.confirm",
            {
                **binding,
                "confirmation_id": cid,
                "current_user_text": "What editor config do I use for Neovim Lua LSP?",
                "mem_ids": [mid],
                "archive_ids": [],
                "delivered_output": False,
                "delivery_outcome": "aborted",
            },
        )["result"]
        assert aborted["confirmed"] is False

        # Completed stream confirms once, and second replay is deduplicated.
        ok = _rpc(
            worker,
            "recall.confirm",
            {
                **binding,
                "confirmation_id": cid,
                "current_user_text": "What editor config do I use for Neovim Lua LSP?",
                "mem_ids": [mid],
                "archive_ids": [],
                "delivered_output": True,
                "delivery_outcome": "completed",
            },
        )["result"]
        assert ok["confirmed"] is True

        replay = _rpc(
            worker,
            "recall.confirm",
            {
                **binding,
                "confirmation_id": cid,
                "current_user_text": "What editor config do I use for Neovim Lua LSP?",
                "mem_ids": [mid],
                "archive_ids": [],
                "delivered_output": True,
                "delivery_outcome": "completed",
            },
        )["result"]
        assert replay["confirmed"] is False and replay.get("duplicate") is True

        # Standalone mode (no authVersion synced or passed) must also issue confirmation_id and confirm cleanly.
        standalone = _rpc(
            worker,
            "recall.query",
            {
                "session_id": "sess-standalone",
                "query": "Neovim Lua LSP",
                "current_user_text": "Which Neovim Lua LSP config do I prefer?",
                "purpose": "active",
                "mode": "fts",
                "turnId": "turn-standalone-1",
                "defer_confirmation": True,
            },
        )["result"]
        assert standalone.get("confirmation_id")
        assert "authVersion" not in standalone["binding"]
        standalone_ok = _rpc(
            worker,
            "recall.confirm",
            {
                **standalone["binding"],
                "confirmation_id": standalone["confirmation_id"],
                "current_user_text": "Which Neovim Lua LSP config do I prefer?",
                "mem_ids": [mid],
                "archive_ids": [],
                "delivered_output": True,
                "delivery_outcome": "completed",
            },
        )["result"]
        assert standalone_ok["confirmed"] is True

        # Policy-scoped session with authVersion must stay fail-closed when authVersion is omitted.
        _rpc(worker, "privacy.sync", {"session_id": "sess-scoped", "authVersion": 7})
        scoped_missing = _rpc(
            worker,
            "recall.query",
            {
                "session_id": "sess-scoped",
                "query": "Neovim Lua LSP",
                "current_user_text": "Which Neovim Lua LSP config do I prefer?",
                "purpose": "active",
                "mode": "fts",
                "turnId": "turn-scoped-1",
                "defer_confirmation": True,
            },
        )["result"]
        assert "confirmation_id" not in scoped_missing
    finally:
        worker.close()


def test_worker_stdio_ndjson_rpc_e2e(tmp_path: Path):
    db_path = tmp_path / "stdio_mem_v2.sqlite"
    hot_dir = tmp_path / "runtime"
    hot_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "DSH_MEM_SANDBOX": "1",
        "DSH_MEM_SANDBOX_TEST_ROOT": str(tmp_path),
        "DSH_MEM_CLOUD_ENABLED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "health.status", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "memory.edit_or_create",
            "params": {"subject": "CI Check", "text": "Use sqlite3 WAL mode with synchronous FULL.", "kind": "howto"},
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "recall.query",
            "params": {"query": "sqlite3 WAL synchronous FULL", "mode": "fts", "purpose": "active"},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "prospective.upsert",
            "params": {
                "kind": "prospective",
                "body": "Review release checklist tomorrow",
                "due_hours": 12,
                "source_user_text": "提醒我明天检查发布清单",
                "evidence_quote": "明天检查发布清单",
            },
        },
        {"jsonrpc": "2.0", "id": 5, "method": "prospective.list_due", "params": {"now_sec": time.time() + 36 * 3600}},
    ]
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNTIME_ROOT / "sandbox_v2" / "worker_v2.py"),
            "--db",
            str(db_path),
            "--hot-dir",
            str(hot_dir),
            "--no-prewarm",
        ],
        input="\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    replies = {msg["id"]: msg for msg in (json.loads(line) for line in proc.stdout.splitlines() if line.strip()) if "id" in msg}
    assert replies[1]["result"]["audit"]["ok"] is True
    assert replies[2]["result"]["ok"] is True
    assert len(replies[3]["result"]["items"]) >= 1
    assert replies[4]["result"]["ok"] is True
    assert len(replies[5]["result"]["items"]) >= 1
