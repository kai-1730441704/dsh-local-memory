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
        assert res["retrieval_health"] == {
            "level": "L3", "configured": False, "degraded": False, "reason": "models_unconfigured",
            "index_reason": None,
            "embed_status": "disabled", "reranker_status": "disabled",
            "last_level": None, "last_fallback": None, "last_ts": None,
            "dirty_fts": 0, "vectors_ready": False, "index_missing_tables": [], "model_sig_mismatch": False,
        }
        assert res["index_generation"]
        app_id = worker._anchor.execute("PRAGMA main.application_id").fetchone()[0]
        assert app_id == 0x44534D00
        schema_ver = worker._anchor.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone()[0]
        assert schema_ver == "5"
    finally:
        worker.close()


def test_retrieval_health_readiness_and_reason_priority(tmp_path, monkeypatch):
    from types import SimpleNamespace

    worker, _, _ = _make_worker(tmp_path)

    def health():
        return _rpc(worker, "health.status")["result"]["retrieval_health"]

    try:
        worker.gpu_allowed = False
        assert health()["reason"] == "gpu_disabled"
        worker.l3_lockout = True
        assert health()["reason"] == "l3_lockout"
        worker.gpu_allowed, worker.l3_lockout = True, False
        ready = {"embed", "rerank"}
        supervisor = SimpleNamespace(ready=ready.__contains__, close=lambda: None)
        monkeypatch.setattr(worker, "supervisor", supervisor)
        models = {key: {"status": "ready", "error": None} for key in ("embed", "reranker")}
        monkeypatch.setattr(worker, "_local_models_snapshot", lambda: models)
        normal = health()
        assert normal["level"] == "L0" and normal["configured"] and not normal["degraded"]
        assert normal["reason"] is None
        worker.hot_path.slow = True
        assert health()["reason"] == "hot_path_l1"
        ready.remove("rerank")
        assert health()["reason"] == "hot_path_l2"
        ready.clear()
        assert health()["reason"] == "hot_path_l3"
        ready.update(("embed", "reranker"))
        worker.hot_path.slow = False
        monkeypatch.setattr("sandbox_v2.retrieval.recall", lambda *a, **kw: (
            [], {"level": "L2", "rerank_fallback": "rerank_timeout"}))
        _rpc(worker, "recall.query", {"query": "redis"})["result"]
        recent = health()
        assert recent["level"] == "L0" and recent["last_level"] == "L2" and recent["degraded"]
        assert recent["last_fallback"] == recent["reason"] == "rerank_timeout"
        models["reranker"]["error"] = "reranker_error"
        assert health()["reason"] == "reranker_error"
        models["embed"]["error"] = "embed_error"
        assert health()["reason"] == "embed_error"

        # High-severity index errors (model_sig_mismatch / index_missing_tables) override model degradation reasons
        # and are always surfaced in both reason and index_reason.
        models["embed"]["error"] = None
        models["reranker"]["error"] = None
        ready.discard("rerank")
        ready.discard("reranker")
        mm_idx = {"modelSigMismatch": True, "missingTables": [], "dirtyFts": 0, "eligibleChunks": 1, "cleanFtsReady": True, "ready": False, "expectedVectors": 1}
        mm_h = worker._retrieval_health(models, index_health=mm_idx)
        assert mm_h["level"] == "L2" and mm_h["degraded"] is True
        assert mm_h["reason"] == "model_sig_mismatch" and mm_h["index_reason"] == "model_sig_mismatch"

        worker.gpu_allowed = False
        mm_gpu = worker._retrieval_health(models, index_health=mm_idx)
        assert mm_gpu["reason"] == "model_sig_mismatch" and mm_gpu["index_reason"] == "model_sig_mismatch"

        worker.l3_lockout = True
        miss_idx = {"modelSigMismatch": False, "missingTables": ["clean_fts"], "dirtyFts": 0, "eligibleChunks": 1, "cleanFtsReady": False, "ready": False, "expectedVectors": 1}
        miss_h = worker._retrieval_health(models, index_health=miss_idx)
        assert miss_h["level"] == "L3" and miss_h["degraded"] is True
        assert miss_h["reason"] == "index_missing_tables" and miss_h["index_reason"] == "index_missing_tables"
    finally:
        worker.close()


def test_recall_trace_ids_and_snapshot_isolation(tmp_path, monkeypatch):
    from sandbox_v2.worker.dispatch import RecallChanged

    worker, _, _ = _make_worker(tmp_path)
    try:
        def recall(**params):
            return _rpc(worker, "recall.query", {"query": "redis", **params})

        for key in ("requestId", "turnId"):
            for invalid in (123, "x" * 65, "sk-" + "a" * 24):
                error = recall(**{key: invalid})["error"]
                assert error["code"] == -32602 and str(invalid) not in error["message"]
        assert "request_id" not in recall(requestId=" ", small_talk_skip=True)["result"]
        assert worker._last_retrieval is None
        monkeypatch.setattr("sandbox_v2.retrieval.recall", lambda *a, **kw: (
            [], {"level": "L3", "embed_fallback": "embed_timeout"}))
        request_id = "a" * 64
        assert recall(requestId=f" {request_id} ", turnId="t" * 64)["result"]["request_id"] == request_id
        last = worker._last_retrieval
        assert last == {"level": "L3", "embed_fallback": "embed_timeout", "rerank_fallback": None, "ts": last["ts"]}
        assert last["ts"] > 0
        for flags in ({"privateMode": True}, {"noTraceMode": True}, {"policy": {"no_trace": True}},
                      {"shielded": True}, {"small_talk_skip": True}, {"query": ""}):
            assert recall(requestId="separate", **flags)["result"]["request_id"] == "separate"
            assert worker._last_retrieval is last

        def changed(*args, **kwargs):
            raise RecallChanged()

        monkeypatch.setattr("sandbox_v2.retrieval.recall", changed)
        stale = recall(requestId="race")["result"]
        assert stale["recall_state"] == "stale" and stale["snapshot_retries"] == 1
        assert stale["request_id"] == "race" and stale["forgetEpoch"] == 0
        assert worker._last_retrieval is last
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

        _rpc(worker, "recall.query", {"query": "NebulaX", "mode": "fts"})["result"]
        assert worker._last_retrieval is not None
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
        assert _rpc(worker, "health.status")["result"]["retrieval_health"]["last_ts"] is None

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
                "requestId": "  request-1  ",
                "authVersion": 1,
                "defer_confirmation": True,
            },
        )["result"]
        cid = recalled["confirmation_id"]
        binding = recalled["binding"]
        assert binding["requestId"] == recalled["request_id"] == "request-1"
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
    assert replies[3]["result"]["items"]
    assert len(replies[3]["result"]["items"]) >= 1
    assert replies[4]["result"]["ok"] is True
    assert len(replies[5]["result"]["items"]) >= 1


def test_phase1_04_cuda_cache_memoization_parallel_and_instructs(tmp_path: Path, monkeypatch):
    import hashlib
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    import reranker_service
    from sandbox_v2 import model_supervisor as ms
    from sandbox_v2.worker import prewarm as worker_prewarm

    # 1. Scoped CUDA cache + LAZY loading + CWE-377 hardening
    safe_root = tmp_path / "safe_tmp"
    safe_root.mkdir()
    parent, env_ok = ms._prepare_cuda_cache_env(safe_root)
    assert parent is not None and parent.is_dir()
    assert env_ok["CUDA_CACHE_DISABLE"] == "0"
    assert env_ok["CUDA_CACHE_MAXSIZE"] == "536870912"
    assert env_ok["CUDA_MODULE_LOADING"] == "LAZY"
    assert Path(env_ok["CUDA_CACHE_PATH"]).name == "cuda_cache"

    # Unsafe leaf (regular file / symlink / reparse point) must fall back to CUDA_CACHE_DISABLE="1".
    bad_root = tmp_path / "bad_tmp"
    bad_root.mkdir()
    bad_parent = bad_root / ("dsh-memory-models-tmp" if os.name == "nt" else f"dsh-memory-models-tmp-{os.getuid()}")
    bad_parent.mkdir()
    (bad_parent / "cuda_cache").write_text("not-a-dir", encoding="utf-8")
    _, env_bad = ms._prepare_cuda_cache_env(bad_root)
    assert env_bad["CUDA_CACHE_DISABLE"] == "1"
    assert "CUDA_CACHE_PATH" not in env_bad

    # Simulated reparse point / symlink on parent must also fall back safely.
    sym_root = tmp_path / "sym_tmp"
    sym_root.mkdir()
    monkeypatch.setattr(ms, "_is_reparse_or_symlink", lambda p: True)
    parent_sym, env_sym = ms._prepare_cuda_cache_env(sym_root)
    assert parent_sym is None
    assert env_sym["CUDA_CACHE_DISABLE"] == "1"
    assert "CUDA_CACHE_PATH" not in env_sym
    monkeypatch.undo()

    # 2. inspect_model_assets memoization avoids double-hashing unchanged files and invalidates on change.
    model_root = tmp_path / "models"
    files = {}
    for rel in sorted(ms.REQUIRED):
        p = model_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = f"asset:{rel}".encode("utf-8")
        p.write_bytes(payload)
        files[rel] = hashlib.sha256(payload).hexdigest()
    (model_root / ms.MANIFEST).write_text(json.dumps({"files": files}), encoding="utf-8")

    real_file_digest = hashlib.file_digest
    digest_calls = 0

    def counting_digest(stream, alg):
        nonlocal digest_calls
        digest_calls += 1
        return real_file_digest(stream, alg)

    monkeypatch.setattr(hashlib, "file_digest", counting_digest)
    ms._ASSET_INSPECT_CACHE.clear()
    rep1 = ms.inspect_model_assets(model_root)
    assert rep1["ok"] is True
    first_calls = digest_calls
    assert first_calls == len(ms.REQUIRED)

    rep2 = ms.inspect_model_assets(model_root)
    assert rep2["ok"] is True
    assert digest_calls == first_calls  # 0 extra file hashes on cached hit

    # Modify one file (size changes) -> cache must miss and detect mismatch.
    tampered = model_root / ms.GGUF
    tampered.write_bytes(b"tampered-gguf-payload-different-size")
    rep3 = ms.inspect_model_assets(model_root)
    assert rep3["ok"] is False
    assert ms.GGUF in rep3["mismatched"]
    assert digest_calls > first_calls
    monkeypatch.undo()

    # 3. Per-capability locks allow embed & rerank ensure() + worker prewarm to run concurrently.
    barrier = threading.Barrier(2, timeout=5.0)
    entered = []
    entered_lock = threading.Lock()

    class _FakeChild:
        def __init__(self, pid):
            self.pid = pid
            self._alive = True

        def alive(self):
            return self._alive

        def stop(self):
            self._alive = False

    class _FakeJob:
        def __init__(self):
            self._next = 100

        def spawn(self, argv, env, cwd):
            self._next += 1
            return _FakeChild(self._next)

        def close(self):
            pass

    sup = ms.ModelSupervisor(model_asset_root=model_root, monitor=False)
    monkeypatch.setattr(ms, "Job", _FakeJob)
    monkeypatch.setattr(sup, "_command", lambda name, ep: (["fake", name], {}, tmp_path))

    def concurrent_check(name, ep):
        with entered_lock:
            entered.append(name)
        barrier.wait()

    monkeypatch.setattr(sup, "_check", concurrent_check)
    try:
        class _DummyWorker:
            def __init__(self, supervisor):
                self.supervisor = supervisor
                self.gpu_allowed = True
                self.l3_lockout = False
                self._closing = False
                self._stop = threading.Event()
                self._reranker = object()
                self._local_models_lock = threading.Lock()
                self._local_models = {"embed": {"status": "idle"}, "reranker": {"status": "idle"}}
                self._backfill_due = threading.Event()
                self._wake = threading.Event()
                self._rerank_lock = threading.Lock()
                self._warmup_thread = None
                self._prewarm_started = False
                self._next_embed_recovery = 0.0

        dummy = _DummyWorker(sup)
        worker_prewarm.schedule(dummy)
        dummy._warmup_thread.join(timeout=5.0)
        assert not dummy._warmup_thread.is_alive()
        assert set(entered) == {"embed", "rerank"}
        assert sup.ready("embed") and sup.ready("rerank")
        assert dummy._local_models["embed"]["status"] == "ready"
        assert dummy._local_models["reranker"]["status"] == "ready"
    finally:
        sup.close()
        monkeypatch.undo()

    # 4. reranker_service.Handler validates allowlisted instruct_mode and routes instructions.
    seen_instructions = []

    class _StubModel:
        auto_mib = 1200.0
        split_auto = False

        class _Head:
            dtype = "torch.bfloat16"

        fast_head = _Head()

        def margins(self, query, docs, instruct, max_length, centers=None):
            seen_instructions.append(instruct)
            return [1.25 for _ in docs], [[len(docs), max_length]], ([[0, len(d)] for d in docs] if centers is not None else None)

    server = ThreadingHTTPServer(("127.0.0.1", 0), reranker_service.Handler)
    server.key = "k" * 40
    server.busy = threading.Lock()
    server.model = _StubModel()
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        def post(payload):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps(payload).encode("utf-8")
            conn.request(
                "POST",
                "/rerank",
                body,
                {"Content-Type": "application/json", "Authorization": "Bearer " + server.key},
            )
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            return resp.status, data

        st, d1 = post({"query": "q", "docs": ["doc"], "centers": [0], "instruct_mode": "strict_attr"})
        assert st == 200 and d1["margins"] == [1.25] and d1["temp"] == reranker_service.TEMP
        st, _ = post({"query": "q", "docs": ["doc"], "centers": [0], "instruct_mode": "clue"})
        assert st == 200
        st, _ = post({"query": "q", "docs": ["doc"], "centers": [0]})
        assert st == 200
        st, _ = post({"query": "q", "docs": ["doc"]})
        assert st == 200
        st, err = post({"query": "q", "docs": ["doc"], "instruct_mode": "unknown_mode"})
        assert st == 400 and err["error"] == "bad_request"
        assert seen_instructions == [
            reranker_service.INSTRUCTS["strict_attr"],
            reranker_service.INSTRUCTS["clue"],
            reranker_service.C1_INSTRUCT,
            reranker_service.DEFAULT_INSTRUCT,
        ]
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_phase1_07_mmr_slot1_lock_and_06_active_cap(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import c1, retrieval
    from sandbox_v2.core import text as core_text

    def make_cand(cid, text, *, source, heading, mtime="2026-05-01T10:00:00Z", kind="fact", vec_rank=1, fts_rank=1, subject=None):
        return {
            "chunk_id": cid,
            "mem_id": cid,
            "source": source,
            "heading": heading,
            "heading_full": heading,
            "subject": subject or heading,
            "text": text,
            "privacy": "normal",
            "zone": "daily",
            "tier": "L1_active",
            "kind": kind,
            "retention_tier": "L_long",
            "write_actor": "user",
            "status": "live",
            "mtime": mtime,
            "observed_at": None,
            "chunk_index": 0,
            "chunk_total": 1,
            "parent_id": None,
            "cos": 0.8,
            "raw_cos": 0.8,
            "rr": None,
            "fts": 0.8,
            "recency": 0.9,
            "salience": 0.8,
            "base": 0.8,
            "final": 0.8,
            "strength": 1.0,
            "routes": ["fts", "vector"],
            "vec_rank": vec_rank,
            "fts_rank": fts_rank,
            "title": 0,
        }

    class _FixedReranker:
        def __init__(self, score_by_marker):
            self.score_by_marker = score_by_marker
            self.calls = []

        def rerank(self, query, docs, **opts):
            self.calls.append(opts)
            scores = []
            margins = []
            for d in docs:
                sc = next(v for k, v in self.score_by_marker.items() if k in d)
                scores.append(sc)
                margins.append(c1._score_to_margin(sc, 2.5))
            return {"model_used": "0.6b", "scores": scores, "margins": margins, "temp": 2.5}

    # 1. Slot 1 lock + MMR diversity in Slot 2
    cands = [
        make_cand(1, "Alpha topic: ceramic pottery workshop on Tuesday", source="s1/D1:1", heading="S1 (2026-05-01)", vec_rank=1, fts_rank=1),
        make_cand(2, "Alpha topic: ceramic pottery studio glaze notes", source="s1/D1:2", heading="S1 (2026-05-01)", vec_rank=2, fts_rank=2),
        make_cand(3, "Beta topic: alpine hiking trail map in Colorado", source="s2/D2:1", heading="S2 (2026-05-09)", vec_rank=3, fts_rank=3),
    ]
    raw_vecs = {
        1: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.99, 0.05, 0.0, 0.0], dtype=np.float32),
        3: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    rr = _FixedReranker({"workshop": 0.92, "glaze": 0.80, "Colorado": 0.77})
    query = "Compare ceramic pottery and alpine hiking in Colorado"
    patterns = core_text.window_patterns(query_terms=["ceramic", "pottery", "alpine", "hiking", "colorado"])
    picked, meta = c1.rerank(
        [dict(c) for c in cands],
        query=query,
        cue=query,
        purpose="active",
        patterns=patterns,
        level="L0",
        reranker=rr,
        model="0.6b",
        deadline=time.monotonic() + 5.0,
        gate=lambda item, **kw: True,
        successors={},
        preferred=None,
        terms={"ceramic", "pottery", "alpine", "hiking", "colorado"},
        top_k=2,
        budget=2000,
        stitch=lambda item: None,
        count_gray=False,
        raw_vec_map=raw_vecs,
    )
    assert meta["rerank_model_used"] == "0.6b"
    assert [p["chunk_id"] for p in picked] == [1, 3]  # Slot 1 locked to #1; Slot 2 picks diverse #3 over near-dup #2

    # 2. #08a-active dynamic ceiling (up to 8 on multi-signal active, capped at 3 on auto / single-hop, capped at 2 on L2/L3)
    multi_cands = [
        make_cand(10, "Activity one: pottery class in January", source="locomo/c0/s01/D1:1", heading="M (1 Jan, 2023)", vec_rank=1, fts_rank=1),
        make_cand(11, "Activity two: mountain biking in February", source="locomo/c0/s02/D2:1", heading="M (5 Feb, 2023)", vec_rank=2, fts_rank=2),
        make_cand(12, "Activity three: ocean kayaking in March", source="locomo/c0/s03/D3:1", heading="M (9 Mar, 2023)", vec_rank=3, fts_rank=3),
        make_cand(13, "Activity four: jazz piano recital in April", source="locomo/c0/s04/D4:1", heading="M (14 Apr, 2023)", vec_rank=4, fts_rank=4),
        make_cand(14, "Activity five: botanical painting in May", source="locomo/c0/s05/D5:1", heading="M (20 May, 2023)", vec_rank=5, fts_rank=5),
        make_cand(15, "Activity six: archery lessons in June", source="locomo/c0/s06/D6:1", heading="M (25 Jun, 2023)", vec_rank=6, fts_rank=6),
        make_cand(16, "Activity seven: sailing trip in July", source="locomo/c0/s07/D7:1", heading="M (10 Jul, 2023)", vec_rank=7, fts_rank=7),
        make_cand(17, "Activity eight: origami club in August", source="locomo/c0/s08/D8:1", heading="M (18 Aug, 2023)", vec_rank=8, fts_rank=8),
        make_cand(18, "Activity nine: stargazing camp in September", source="locomo/c0/s09/D9:1", heading="M (22 Sep, 2023)", vec_rank=9, fts_rank=9),
    ]
    rr_multi = _FixedReranker({
        "pottery": 0.90,
        "biking": 0.85,
        "kayaking": 0.80,
        "piano": 0.72,
        "botanical": 0.68,
        "archery": 0.62,
        "sailing": 0.56,
        "origami": 0.50,
        "stargazing": 0.44,
    })
    multi_q = "List all activities done across the months"
    picked_active8, _ = c1.rerank(
        [dict(c) for c in multi_cands],
        query=multi_q,
        cue=multi_q,
        purpose="active",
        patterns=patterns,
        level="L0",
        reranker=rr_multi,
        model="0.6b",
        deadline=time.monotonic() + 5.0,
        gate=lambda item, **kw: True,
        successors={},
        preferred=None,
        terms={"activities"},
        top_k=10,
        budget=4000,
        stitch=lambda item: None,
        count_gray=False,
    )
    assert len(picked_active8) == 8

    # Same query under purpose="auto" stays strictly capped at 3.
    picked_auto3, _ = c1.rerank(
        [dict(c) for c in multi_cands],
        query=multi_q,
        cue=multi_q,
        purpose="auto",
        patterns=patterns,
        level="L0",
        reranker=rr_multi,
        model="0.6b",
        deadline=time.monotonic() + 5.0,
        gate=lambda item, **kw: True,
        successors={},
        preferred=None,
        terms={"activities"},
        top_k=6,
        budget=4000,
        stitch=lambda item: None,
        count_gray=False,
    )
    assert len(picked_auto3) == 3

    # Degraded L3 (no reranker) stays strictly capped at 2.
    picked_l3, meta_l3 = c1.rerank(
        [dict(c) for c in multi_cands],
        query='List all "Activity" items',
        cue="Activity",
        purpose="active",
        patterns=patterns,
        level="L3",
        reranker=None,
        model=None,
        deadline=time.monotonic() + 5.0,
        gate=lambda item, **kw: True,
        successors={},
        preferred=None,
        terms={"activity"},
        top_k=6,
        budget=4000,
        stitch=lambda item: None,
        count_gray=False,
    )
    assert meta_l3["level"] == "L3"
    assert len(picked_l3) <= 2

    # 3. Conflicting eligible correction beating a picked item is swapped in and placed first.
    corr_cands = [
        make_cand(20, "Deploy protocol uses port 8080 for HTTP service", source="s1", heading="PortRule", kind="fact", vec_rank=1, fts_rank=1, subject="PortRule"),
        make_cand(21, "Unrelated backup schedule runs every Sunday night", source="s2", heading="Backup", kind="fact", vec_rank=2, fts_rank=2, subject="Backup"),
        make_cand(22, "Correction: deploy protocol actually uses port 9090 not 8080", source="s3", heading="PortRule", kind="correction", vec_rank=3, fts_rank=3, subject="PortRule"),
    ]
    rr_corr = _FixedReranker({"8080 for": 0.78, "Sunday": 0.85, "9090": 0.80})
    corr_vecs = {
        20: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        21: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        22: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    picked_corr, _ = c1.rerank(
        [dict(c) for c in corr_cands],
        query="deploy protocol port",
        cue="deploy protocol port",
        purpose="active",
        patterns=patterns,
        level="L0",
        reranker=rr_corr,
        model="0.6b",
        deadline=time.monotonic() + 5.0,
        gate=lambda item, **kw: True,
        successors={},
        preferred=None,
        terms={"deploy", "protocol", "port"},
        top_k=2,
        budget=2000,
        stitch=lambda item: None,
        count_gray=False,
        raw_vec_map=corr_vecs,
    )
    assert 22 in [p["chunk_id"] for p in picked_corr]
    assert 20 not in [p["chunk_id"] for p in picked_corr]

    # 4. End-to-end WorkerV2 recall.query active slice does not truncate 5 multi-signal items to 3.
    worker, _, _ = _make_worker(tmp_path / "active5")
    try:
        entries = [
            ("ActOne", "Activity one pottery workshop in January session alpha"),
            ("ActTwo", "Activity two mountain biking in February session beta"),
            ("ActThree", "Activity three ocean kayaking in March session gamma"),
            ("ActFour", "Activity four jazz piano recital in April session delta"),
            ("ActFive", "Activity five botanical painting in May session epsilon"),
        ]
        for subj, body in entries:
            _rpc(worker, "memory.edit_or_create", {"subject": subj, "text": body, "kind": "episode", "importance": 4})

        class _Active5Reranker:
            def rerank(self, query, docs, **opts):
                return {"model_used": "0.6b", "scores": [0.88 - 0.02 * i for i in range(len(docs))], "margins": [4.0] * len(docs), "temp": 2.5}

        worker._reranker = _Active5Reranker()
        worker.gpu_allowed = True
        worker.l3_lockout = False
        resp = _rpc(
            worker,
            "recall.query",
            {
                "query": "List all Activity sessions across months",
                "purpose": "active",
                "mode": "local",
                "retrieval_profile": "c1_live",
                "k": 6,
                "budget": 4000,
            },
        )["result"]
        assert len(resp["items"]) == 5
    finally:
        worker.close()


def test_phase1_11_raw_margin_12_digit_conflict_and_15_prewarm_isolation(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import retrieval, retrieval_index
    from sandbox_v2.core import db as core_db
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        r1 = _rpc(
            worker,
            "memory.edit_or_create",
            {
                "subject": "PostgresPort",
                "text": "Database service runs PostgreSQL 16 on port 5432 with WAL enabled.",
                "kind": "fact",
                "importance": 4,
            },
        )["result"]
        r2 = _rpc(
            worker,
            "memory.edit_or_create",
            {
                "subject": "CatCount",
                "text": "家里一共养了三只猫，都很粘人。",
                "kind": "fact",
                "importance": 4,
            },
        )["result"]

        # Populate shadow RAW & CTX vectors so parts.raw_cos is exercised end-to-end.
        with connect(db_path) as conn:
            retrieval_index.sync_clean_fts_incremental(conn)
            cids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE mem_id IN (?,?)", (r1["id"], r2["id"])).fetchall()]
            q_vec = np.zeros(8, dtype="<f4")
            q_vec[0] = 1.0
            with transaction(conn):
                for cid in cids:
                    core_db.put_vector(conn, cid, retrieval_index.CTX, q_vec)
                    core_db.put_vector(conn, cid, retrieval_index.RAW, q_vec)
                    conn.execute("DELETE FROM vector_dirty WHERE chunk_id=?", (cid,))

        class _StubEmbedder:
            name = retrieval_index.CTX

            def embed(self, texts, **kwargs):
                return [[1.0] + [0.0] * 7 for _ in texts]

        class _RecordingReranker:
            def __init__(self):
                self.calls = []

            def rerank(self, query, docs, **opts):
                self.calls.append((opts.get("instruct_mode"), opts.get("max_length"), len(docs)))
                mode = opts.get("instruct_mode")
                margin = 3.25 if mode == "strict_attr" else 4.75
                score = 0.85 if mode == "strict_attr" else 0.91
                return {
                    "model_used": "0.6b",
                    "scores": [score for _ in docs],
                    "margins": [margin for _ in docs],
                    "temp": 2.5,
                }

        embedder = _StubEmbedder()
        reranker = _RecordingReranker()
        retrieval.clear_prewarm_cache()

        with connect(db_path, read_only=True) as conn:
            query = "PostgreSQL 16 port 5432"
            key = retrieval.prewarm_key(conn, query, "c1_live")
            capture = {
                "query_embedding": [1.0] + [0.0] * 7,
                "rerank_scores": {},
                "rerank_margins": {},
                "rerank_temp": None,
                "revision": retrieval.prewarm_revision(),
            }
            # 1. Prewarm under purpose="auto" -> strict_attr
            retrieval.recall(
                conn,
                query,
                purpose="auto",
                top_k=5,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "work", "explicit": False, "mode": "auto"},
                allow_private=False,
                embedder=embedder,
                reranker=reranker,
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                prewarm=capture,
            )
            assert reranker.calls[-1][0] == "strict_attr"
            assert capture["instruct_mode"] == "strict_attr"
            assert capture["rerank_margins"]
            assert capture["rerank_temp"] == 2.5
            assert retrieval.put_prewarm_entry(key, **capture) is True

            # 2. Matching purpose="auto" hits prewarm cache and preserves exact raw margin & temp!
            calls_before = len(reranker.calls)
            items_auto, meta_auto = retrieval.recall(
                conn,
                query,
                purpose="auto",
                top_k=5,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "work", "explicit": False, "mode": "auto"},
                allow_private=False,
                embedder=embedder,
                reranker=reranker,
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                use_prewarm=True,
            )
            assert meta_auto.get("prewarm_rerank_hit") is True
            assert len(reranker.calls) == calls_before
            assert len(items_auto) >= 1
            ev = items_auto[0]["parts"]["rr_evidence"]
            assert ev["margin"] == pytest.approx(3.25)
            assert ev["best_margin"] == pytest.approx(3.25)
            assert ev["temp"] == 2.5
            assert items_auto[0]["parts"]["raw_cos"] == pytest.approx(1.0)
            assert items_auto[0]["parts"]["digit_conflict"] is False

            # 3. Same query under purpose="active" MUST NOT hit strict_attr prewarm cache; calls with "clue"!
            items_active, meta_active = retrieval.recall(
                conn,
                query,
                purpose="active",
                top_k=5,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "work", "explicit": True, "mode": "active"},
                allow_private=False,
                embedder=embedder,
                reranker=reranker,
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                use_prewarm=True,
            )
            assert not meta_active.get("prewarm_rerank_hit")
            assert len(reranker.calls) == calls_before + 1
            assert reranker.calls[-1][0] == "clue"
            assert items_active[0]["parts"]["rr_evidence"]["margin"] == pytest.approx(4.75)

            # 4. Direct digit_conflict checks (quantities.py + version literals)
            assert retrieval._has_digit_conflict("PostgreSQL 15 port 5432", "PostgreSQL 16 on port 5432") is True
            assert retrieval._has_digit_conflict("Python 3.13.2 release", "Python 3.13.1 release") is True
            assert retrieval._has_digit_conflict("Python 3.10", "Python 3.1") is True
            assert retrieval._has_digit_conflict("3只猫", "家里一共养了三只猫") is False
            assert retrieval._has_digit_conflict("5只猫", "家里一共养了三只猫") is True
            assert retrieval._has_digit_conflict("What editor do I prefer?", "Prefer Neovim") is False
    finally:
        retrieval.clear_prewarm_cache()
        worker.close()


def test_phase1_14_actor_veto_18_provenance_and_forget_zero_remnant(tmp_path: Path):
    from sandbox_v2 import c1, retrieval, retrieval, retrieval_index
    from sandbox_v2.core import ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    # 1. Deterministic queried_actors & vocative-stripped classify_actor checks
    assert c1.queried_actors("When did Melanie go to the support group?") == ["Melanie"]
    assert c1.queried_actors("Where did Gina and Jon meet?") == ["Gina", "Jon"]
    assert c1.queried_actors("What is Jon's favorite hobby?") == ["Jon"]
    assert c1.queried_actors("小明喜欢什么运动？") == ["小明"]
    assert c1.queried_actors("小明的咖啡偏好") == ["小明"]
    assert c1.queried_actors("How does PostgreSQL 16 replace Redis for Kestrel?") == []
    # P0-2 regression: case-strict actor tokens + sentence-initial auxiliaries + ZH non-person filtering
    assert c1.queried_actors("Did Caroline go to the pottery class?") == ["Caroline"]
    assert c1.queried_actors("Has Melanie painted anything lately?") == ["Melanie"]
    between_actors = c1.queried_actors("Between Alice and Bob who won?")
    assert "Alice" in between_actors and "Bob" in between_actors
    assert c1.queried_actors("Who painted sunrise yesterday?") == []
    assert c1.queried_actors("According to specs we need 8GB RAM.") == []
    assert c1.queried_actors("咖啡的冲煮温度是多少？") == []
    assert c1.queried_actors("陶艺的釉色偏好") == []
    assert c1.queried_actors("装修的预算") == []
    assert c1.queried_actors("上海和北京的天气") == []
    for noisy_body in (
        "大家：明天开会",
        "大模型：测试",
        "Important: always backup",
        "Nginx: set proxy_read_timeout",
    ):
        assert retrieval._extract_actor({
            "text": noisy_body,
            "mem_subject": None,
            "heading_full": None,
            "heading": None,
        }) is None
    assert retrieval._valid_actor_label("sk-live1234567890abcdef") is None
    assert retrieval._valid_actor_label("Monday") is None

    assert c1.classify_actor(["Melanie"], None, "I went swimming.") == "none"
    assert c1.classify_actor(["Melanie"], "Melanie", "I painted a sunrise.") == "match_speaker"
    assert c1.classify_actor(["Melanie"], "Caroline", "Melanie painted a sunrise for charity.") == "match_3p_mention"
    assert c1.classify_actor(["Melanie"], "Caroline", "Hey Melanie, I painted a sunrise yesterday!") == "conflict_self_report"
    assert c1.classify_actor(["Melanie"], "Caroline", "Hey Melanie, you painted a wonderful sunrise!") == "ambig_you_only"
    assert c1.classify_actor(["Melanie"], "Caroline", "Hey Melanie, I loved the sunrise you painted!") == "conflict_mixed_pronoun"
    assert c1.classify_actor(["Melanie"], "Caroline", "The charity auction starts on Friday.") == "conflict_no_mention"

    # 2. End-to-end DB asymmetric enforcement + provenance + speaker + observed_at + forget zero-remnant
    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now - 3600)

        def insert_turn(mid, speaker, text, *, write_actor="user", privacy="normal", with_meta=True):
            with connect(db_path) as conn:
                with transaction(conn):
                    meta_json = json.dumps({"actor": speaker, "actor_src": "turn_speaker"}, ensure_ascii=False) if with_meta else None
                    src = f"locomo/conv_00/s01/D1:{mid}"
                    subj = f"{speaker} (8 May, 2023) [D1:{mid}]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual',?,?,?,'live',?,?,'L1_active','daily','[]',?,'L_long',?)",
                        (mid, "episode", subj, text, text, 4, src, privacy, ts, ts, core_text.sha1_text(text), meta_json, write_actor, ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=text, mtime=ts, privacy=privacy, mem_id=mid)
                    conn.execute(
                        "UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor=?,retention_tier='L_long' WHERE id=?",
                        (write_actor, cid),
                    )
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) "
                        "VALUES(?, 'L_long', ?, ?, NULL, ?)",
                        (mid, RETENTION["L_long"][0], now, write_actor),
                    )
                retrieval_index.sync_clean_fts_incremental(conn)

        # Turn 101: Caroline self-reporting with vocative "Hey Melanie," -> hard-dropped in auto, NEVER dropped in active
        insert_turn(101, "Caroline", "[D1:101] Caroline: Hey Melanie, I went to the LGBTQ support group yesterday.")
        # Turn 102: Caroline unmentioned self-report -> hard-dropped in auto, soft 0.70 penalty in active when match peer exists
        insert_turn(102, "Caroline", "[D1:102] Caroline: I went to the LGBTQ support group and shared my story.")
        # Turn 103: Quoted provenance + read-only actor fallback (meta is NULL, body prefix "Elena:")
        insert_turn(103, "Elena", "[引用] Elena: I heard about the astronomy club telescope night.", with_meta=False)
        # Turn 104: Hypothetical provenance
        insert_turn(104, "Elena", "[假设] Elena: Maybe the astronomy club will meet on Mars.", with_meta=True)
        # Turn 105: Inferred agent_auto provenance with secret actor for forget zero-remnant check
        insert_turn(105, "SecretActorZ9", "SecretActorZ9 likes drinking jasmine tea at dusk.", write_actor="agent_auto", with_meta=True)

        class _HighReranker:
            def rerank(self, query, docs, **opts):
                return {"model_used": "0.6b", "scores": [0.88 for _ in docs], "margins": [4.9 for _ in docs], "temp": 2.5}

        with connect(db_path, read_only=True) as conn:
            # Auto recall for "Melanie" must hard-drop Caroline's self-reports and abstain cleanly!
            auto_items, _ = retrieval.recall(
                conn,
                "When did Melanie go to the LGBTQ support group?",
                purpose="auto",
                top_k=5,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=now,
                context={"zone": "daily", "explicit": False, "mode": "auto"},
                allow_private=False,
                reranker=_HighReranker(),
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                use_prewarm=False,
            )
            assert auto_items == []

            # Add Melanie's own turn -> now active recall ranks Melanie first and applies soft penalty to unmentioned #102!
        insert_turn(106, "Melanie", "[D1:106] Melanie: I went to the LGBTQ support group on Tuesday.")
        with connect(db_path, read_only=True) as conn:
            active_items, _ = retrieval.recall(
                conn,
                "When did Melanie go to the LGBTQ support group?",
                purpose="active",
                top_k=5,
                budget=2400,
                deadline=time.monotonic() + 5.0,
                now=now,
                context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False,
                reranker=_HighReranker(),
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                use_prewarm=False,
            )
            assert active_items[0]["mem_id"] == 106
            assert active_items[0]["speaker"] == "Melanie"
            assert active_items[0]["provenance"] == "d"
            assert isinstance(active_items[0]["observed_at"], float)
            assert active_items[0]["parts"]["actor_match"] == "match_speaker"
            assert active_items[0]["parts"]["actor_mismatch"] is False
            # Vocative turn 101 was NOT hard-dropped in active mode
            by_id = {it["mem_id"]: it for it in active_items}
            assert 101 in by_id and by_id[101]["parts"]["actor_match"] == "conflict_self_report"
            assert by_id[101]["parts"]["actor_mismatch"] is True
            # Unmentioned turn 102 got soft 0.70 penalty relative to Melanie (106) and vocative (101)
            if 102 in by_id:
                assert by_id[102]["score"] < by_id[101]["score"]

            # Provenance checks: q ([引用]), h ([假设]), i (agent_auto)
            q_items, _ = retrieval.recall(
                conn,
                "astronomy club telescope Mars",
                purpose="active",
                top_k=5,
                budget=2400,
                deadline=time.monotonic() + 5.0,
                now=now,
                context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False,
                reranker=_HighReranker(),
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                use_prewarm=False,
            )
            prov_by_id = {it["mem_id"]: (it["provenance"], it["speaker"]) for it in q_items}
            assert prov_by_id[103][0] == "q"
            assert prov_by_id[104] == ("h", "Elena")

            i_items, _ = retrieval.recall(
                conn,
                "jasmine tea at dusk",
                purpose="active",
                top_k=5,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=now,
                context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False,
                reranker=_HighReranker(),
                model="0.6b",
                level="L0",
                retrieval_profile="c1_live",
                use_prewarm=False,
            )
            assert i_items and i_items[0]["provenance"] == "i"
            assert i_items[0]["speaker"] == "SecretActorZ9"

        # 3. Privacy & speaker safety: unpermitted private item must never leak speaker, nor emit raw privacy/zone.
        assert retrieval._format_speaker("Melanie", "user", privacy="private", allow_private=False) is None
        assert retrieval._format_speaker("private", "user", privacy="normal", allow_private=False) == "user"
        assert retrieval._format_speaker("work", "agent_auto", privacy="normal", allow_private=False) == "auto"

        # 4. Permanent forget of turn 105 (with meta.actor) must leave ZERO remnant of SecretActorZ9!
        gen = _rpc(worker, "health.status")["result"]["index_generation"]
        preview = _rpc(
            worker,
            "memory.retire_preview",
            {"target_type": "memory", "target_key": "105", "index_generation": gen},
        )["result"]
        forgot = _rpc(
            worker,
            "memory.forget",
            {
                "target_type": "memory",
                "target_key": "105",
                "target_revision": preview["target_revision"],
                "index_generation": gen,
            },
        )["result"]
        assert forgot["ok"] is True
        assert worker._anchor.execute("SELECT COUNT(*) FROM memories WHERE id=105").fetchone()[0] == 0
        assert worker._anchor.execute("SELECT COUNT(*) FROM chunks WHERE mem_id=105").fetchone()[0] == 0
        assert worker._anchor.execute("SELECT COUNT(*) FROM retrieval_features WHERE mem_id=105").fetchone()[0] == 0
        tombstones = [r[0] for r in worker._anchor.execute("SELECT digest FROM forget_tombstones").fetchall()]
        assert all("SecretActorZ9" not in d and len(d) == 64 for d in tombstones)
        for mirror in db_path.parent.glob("*.jsonl"):
            assert "SecretActorZ9" not in mirror.read_text(encoding="utf-8")
    finally:
        worker.close()


def test_hotfix_p1_priming_fit_budget_close_posix_and_l3_ram_block(tmp_path: Path, monkeypatch):
    import http.client
    import stat
    import threading
    from http.server import ThreadingHTTPServer

    import reranker_service
    from sandbox_v2 import c1, retrieval, model_supervisor as ms, retrieval, retrieval_index
    from sandbox_v2.core import text as core_text
    from sandbox_v2.sandbox_guard import connect

    # 1. P1-1: Handler waits up to 2s during background priming (avoiding false 503), but returns 503 when live busy.
    class _StubModel:
        auto_mib = 1200.0
        split_auto = False

        class _Head:
            dtype = "torch.bfloat16"

        fast_head = _Head()

        def margins(self, query, docs, instruct, max_length, centers=None):
            return [1.5 for _ in docs], [[len(docs), max_length]], None

    server = ThreadingHTTPServer(("127.0.0.1", 0), reranker_service.Handler)
    server.key = "k" * 40
    server.busy = threading.Lock()
    server.priming = False
    server.live_waiting = threading.Event()
    server.model = _StubModel()
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        def post_rerank():
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps({"query": "q", "docs": ["doc"]}).encode("utf-8")
            conn.request(
                "POST",
                "/rerank",
                body,
                {"Content-Type": "application/json", "Authorization": "Bearer " + server.key},
            )
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            return resp.status, data

        # Simulate background prime holding busy for 80ms -> live POST signals live_waiting & succeeds with 200.
        server.busy.acquire()
        server.priming = True

        def release_prime():
            time.sleep(0.08)
            server.priming = False
            server.busy.release()

        t_rel = threading.Thread(target=release_prime, daemon=True)
        t_rel.start()
        st_prime, data_prime = post_rerank()
        t_rel.join(timeout=2.0)
        assert st_prime == 200 and data_prime["margins"] == [1.5]
        assert server.live_waiting.is_set()

        # Simulate another live /rerank holding busy (priming=False) -> immediate 503.
        server.busy.acquire()
        try:
            st_busy, data_busy = post_rerank()
            assert st_busy == 503 and data_busy["error"] == "busy"
        finally:
            server.busy.release()
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)

    # Verify prime_auto_budget skips optional second split_auto pass when abort_check() turns True.
    class _FakeCuda:
        def synchronize(self):
            pass

        def mem_get_info(self):
            return (1000 * 1048576, 8000 * 1048576)

        def empty_cache(self):
            pass

    class _FakeTorch:
        cuda = _FakeCuda()

    class _PrimeTarget:
        torch = _FakeTorch()
        _base_free_mib = "5000"
        split_auto = False
        auto_mib = None

        def __init__(self):
            self.calls = 0
            self.waiting = threading.Event()

        def margins(self, *args, **kwargs):
            self.calls += 1
            self.waiting.set()
            return [0.0], [], None

    target = _PrimeTarget()
    import sandbox_v2.runtime_win as runtime_win
    monkeypatch.setattr(runtime_win, "Nvml", lambda: (_ for _ in ()).throw(OSError("no nvml in stub")))
    reranker_service.QwenModel.prime_auto_budget(target, abort_check=target.waiting.is_set)
    monkeypatch.undo()
    assert target.split_auto is True
    assert target.calls == 1

    # 2. P1-2: _fit_budget restores text/window/tokens on False so candidates are never destructively truncated.
    lit68 = "LONG_LITERAL_TOKEN_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_01234567890"
    assert len(lit68) == 68
    q68 = f'Verify "{lit68}" alpha'
    pat68 = core_text.window_patterns(query_terms=[lit68.lower(), "alpha"])

    def make_l3(cid, text, subject, kind, final):
        return {
            "chunk_id": cid,
            "mem_id": cid,
            "source": f"s/{cid}",
            "heading": subject,
            "heading_full": subject,
            "subject": subject,
            "text": text,
            "privacy": "normal",
            "zone": "work",
            "tier": "L1_active",
            "kind": kind,
            "retention_tier": "L_long",
            "write_actor": "user",
            "status": "live",
            "mtime": "2026-05-01T10:00:00Z",
            "observed_at": None,
            "chunk_index": 0,
            "chunk_total": 1,
            "parent_id": None,
            "cos": 0.0,
            "raw_cos": None,
            "rr": None,
            "fts": 0.9,
            "recency": 0.9,
            "salience": 0.8,
            "base": final,
            "final": final,
            "strength": 1.0,
            "routes": ["fts"],
            "vec_rank": None,
            "fts_rank": cid,
            "title": 0,
            "tokens": core_text.est_tokens(len(text)),
        }

    c_other = make_l3(10, f"alpha {lit68}", "AlphaDoc", "fact", 0.95)
    c_corr = make_l3(12, ("Correction prefix detail. " * 2) + lit68, "PortRule", "correction", 0.85)
    orig_corr_text = c_corr["text"]
    orig_corr_tokens = c_corr["tokens"]
    assert "window" not in c_corr
    # Remaining budget = 44 tokens -> room = int(44 / 0.67) = 65 chars (< 68), so focus() drops lit68 and _fit_budget returns False.
    budget_tight = c_other["tokens"] + 44
    picked_l3, _ = c1.rerank(
        [c_other, c_corr],
        query=q68,
        cue=q68,
        purpose="active",
        patterns=pat68,
        level="L3",
        reranker=None,
        model=None,
        deadline=time.monotonic() + 5.0,
        gate=lambda item, **kw: True,
        successors={},
        preferred=None,
        terms={"alpha", lit68.lower()},
        top_k=2,
        budget=budget_tight,
        stitch=lambda item: None,
        count_gray=False,
    )
    assert [p["chunk_id"] for p in picked_l3] == [10]
    assert c_corr["text"] == orig_corr_text
    assert c_corr["tokens"] == orig_corr_tokens
    assert c_corr["window"]["excerpt"] is False
    assert c_corr["window"]["end"] == len(orig_corr_text)

    # 3. P1-3: ModelSupervisor.close() joins & clears self._thread under lock, and POSIX _prepare_cuda_cache_env uses O_NOFOLLOW + fstat + fchmod.
    sup = ms.ModelSupervisor(monitor=False)
    done = threading.Event()
    t_watch = threading.Thread(target=lambda: (sup._stop.wait(2.0), done.set()), daemon=True)
    t_watch.start()
    sup._thread = t_watch
    sup.close()
    assert sup._thread is None
    assert done.is_set() and not t_watch.is_alive()

    # Simulate POSIX fd-based hardening path on any OS without mutating global os.
    opened = []
    fchmod_calls = []
    closed = []
    posix_root = tmp_path / "posix_tmp"
    posix_root.mkdir()

    class _FakeStat:
        st_mode = stat.S_IFDIR | 0o755
        st_uid = 1000

    class _FakePosixOs:
        name = "posix"
        O_RDONLY = os.O_RDONLY
        O_DIRECTORY = 0x10000
        O_NOFOLLOW = 0x20000

        @staticmethod
        def getuid():
            return 1000

        @staticmethod
        def open(p, flags):
            opened.append((Path(p), flags))
            return 700 + len(opened)

        @staticmethod
        def fstat(fd):
            return _FakeStat()

        @staticmethod
        def fchmod(fd, mode):
            fchmod_calls.append((fd, mode))

        @staticmethod
        def close(fd):
            closed.append(fd)

        def __getattr__(self, item):
            return getattr(os, item)

    monkeypatch.setattr(ms, "os", _FakePosixOs())
    monkeypatch.setattr(ms, "_is_reparse_or_symlink", lambda p: False)
    try:
        p_parent, p_env = ms._prepare_cuda_cache_env(posix_root)
    finally:
        monkeypatch.undo()
    assert p_parent is not None
    assert p_env["CUDA_CACHE_DISABLE"] == "0"
    assert len(opened) == 2
    assert all((flags & 0x30000) == 0x30000 for _, flags in opened)
    assert fchmod_calls == [(701, 0o700), (702, 0o700)]
    assert closed == [701, 702]

    # 4. Perf Fix 6: L3 FTS5 recall skips shadow.ram_block() completely AND ram_block() short-circuits empty block before vector_dirty scan.
    worker, db_path, _ = _make_worker(tmp_path / "perf_l3")
    try:
        _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "FastFTS", "text": "Pure FTS5 lookup note with token Zephyr42.", "kind": "fact"},
        )
        ram_calls = []
        orig_ram_block = retrieval_index.ram_block

        def spy_ram_block(conn, backend):
            ram_calls.append(backend)
            return orig_ram_block(conn, backend)

        monkeypatch.setattr(retrieval.shadow, "ram_block", spy_ram_block)
        with connect(db_path, read_only=True) as conn:
            items_l3, _ = retrieval.recall(
                conn,
                "Zephyr42",
                purpose="active",
                top_k=5,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False,
                embedder=None,
                reranker=None,
                model=None,
                level="L3",
                retrieval_profile="c1_live",
                use_prewarm=False,
            )
            assert len(items_l3) == 1
            assert ram_calls == []
        monkeypatch.undo()

        # Verify ram_block returns empty immediately even when vector_dirty has rows (never queries vector_dirty).
        with connect(db_path) as conn:
            dirty_count = conn.execute("SELECT COUNT(*) FROM vector_dirty WHERE backend=?", (retrieval_index.RAW,)).fetchone()[0]
            assert dirty_count >= 1
            sql_log = []
            conn.set_trace_callback(sql_log.append)
            try:
                ids, mat = retrieval_index.ram_block(conn, retrieval_index.RAW)
            finally:
                conn.set_trace_callback(None)
            assert ids.size == 0 and mat.shape == (0, 0)
            assert not any("vector_dirty" in stmt for stmt in sql_log)
    finally:
        worker.close()


def test_phase2a_trap2_rebuild_edges_preserves_turn_next(tmp_path: Path):
    from sandbox_v2.core import db as core_db
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        r1 = _rpc(worker, "memory.edit_or_create", {"subject": "TurnOne", "text": "Caroline asked about pottery.", "kind": "episode"})["result"]
        r2 = _rpc(worker, "memory.edit_or_create", {"subject": "TurnTwo", "text": "Melanie answered she loves glazing.", "kind": "episode"})["result"]
        with connect(db_path) as conn:
            cids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE mem_id IN (?,?) ORDER BY id", (r1["id"], r2["id"])).fetchall()]
            assert len(cids) == 2
            with transaction(conn):
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids[0], cids[1]))
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'temporal',1.0)", (cids[0], cids[1]))
                core_db.rebuild_edges(conn)
            edge_types = {(r[0], r[1], r[2]) for r in conn.execute("SELECT src_id,dst_id,type FROM edges").fetchall()}
            assert (cids[0], cids[1], "turn_next") in edge_types

        # Sidebar edit also triggers rebuild_edges -> turn_next MUST survive.
        _rpc(worker, "memory.edit_or_create", {"id": r1["id"], "subject": "TurnOne", "text": "Caroline asked about ceramic pottery.", "kind": "episode"})
        with connect(db_path, read_only=True) as conn:
            surv = conn.execute("SELECT count(*) FROM edges WHERE type='turn_next'").fetchone()[0]
            assert surv == 1
    finally:
        worker.close()


def test_phase2a_bitemporal_module_and_c1_integration():
    from datetime import datetime, timezone
    from sandbox_v2 import bitemporal, c1
    from sandbox_v2.core import text as core_text

    # Module size contract (<=140 LOC) and exact public exports.
    bt_path = RUNTIME_ROOT / "sandbox_v2" / "bitemporal.py"
    assert len(bt_path.read_text(encoding="utf-8").splitlines()) <= 140
    for fn in ("parse_session_date", "resolve_date_spans", "anchor_view", "normalize_date_str", "temporal_overlap"):
        assert callable(getattr(bitemporal, fn))

    dt = bitemporal.parse_session_date("1:56 pm on 8 May, 2023")
    assert dt == datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc)
    assert bitemporal.normalize_date_str("8 May, 2023") == "2023-05-08"
    assert bitemporal.normalize_date_str("May 8, 2023") == "2023-05-08"
    assert bitemporal.normalize_date_str("2023年5月8日") == "2023-05-08"
    assert bitemporal.normalize_date_str("2023-02-30") is None

    # EN & ZH relative offsets + idempotency + quote/fiction/false-verb skipping.
    ref = "2023-05-08"  # Monday
    en_text = "I went yesterday, saw Dr. Lee the day before yesterday, met last Friday, and moved 2 months ago."
    anchored = bitemporal.anchor_view(en_text, ref)
    assert "yesterday (=2023-05-07)" in anchored
    assert "the day before yesterday (=2023-05-06)" in anchored
    assert "last Friday (=2023-05-05)" in anchored
    assert "2 months ago (~2023-03)" in anchored
    assert bitemporal.anchor_view(anchored, ref) == anchored  # Idempotent!

    zh_text = "我大前天去爬山，昨天买书，半个月前搬家，上周五开会，去年去了京都。"
    zh_anch = bitemporal.anchor_view(zh_text, ref)
    assert "大前天 (=2023-05-05)" in zh_anch
    assert "昨天 (=2023-05-07)" in zh_anch
    assert "半个月前 (~2023-04-23)" in zh_anch
    assert "上周五 (=2023-05-05)" in zh_anch
    assert "去年 (~2022)" in zh_anch
    assert bitemporal.anchor_view(zh_anch, ref) == zh_anch

    assert bitemporal.anchor_view("May I borrow this book? We may go soon.", ref) == "May I borrow this book? We may go soon."
    assert bitemporal.anchor_view('He said "I saw it yesterday" before leaving.', ref) == 'He said "I saw it yesterday" before leaving.'
    assert bitemporal.anchor_view("我写的小说里主角昨天去了火星。", ref) == "我写的小说里主角昨天去了火星。"
    # P1-1 & P2-4 regressions: real narrative/third-person turns anchor cleanly; full-year/month spans compact.
    assert "yesterday (=2023-05-07)" in bitemporal.anchor_view("I bought a science fiction book yesterday.", ref)
    assert "yesterday (=2023-05-07)" in bitemporal.anchor_view("She told her mom yesterday about the trip.", ref)
    assert "昨天 (=2023-05-07)" in bitemporal.anchor_view("他说昨天去体检了。", ref)
    yr_anch = bitemporal.anchor_view("We moved last year and visited last month.", ref)
    assert "last year (~2022)" in yr_anch and "last month (~2023-04)" in yr_anch
    assert bitemporal.anchor_view(yr_anch, ref) == yr_anch

    # Calendar overlap scoring.
    q_sp = bitemporal.resolve_date_spans("What happened on May 7, 2023?", ref)
    i_match = bitemporal.resolve_date_spans("I went to support group yesterday.", "8 May, 2023")
    i_miss = bitemporal.resolve_date_spans("I went to support group yesterday.", "20 May, 2023")
    assert bitemporal.temporal_overlap(q_sp, i_match) == pytest.approx(1.0)
    assert bitemporal.temporal_overlap(q_sp, i_miss) == 0.0
    q_mon = bitemporal.resolve_date_spans("What happened in May 2023?", ref)
    assert bitemporal.temporal_overlap(q_mon, i_match) > 0.5

    # c1._extract_day uses normalize_date_str + owner_datetime (Asia/Shanghai +08:00 vs UTC).
    assert c1._extract_day({"heading_full": "M (8 May, 2023)"}) == "2023-05-08"
    utc_late = datetime(2023, 5, 8, 20, 0, tzinfo=timezone.utc).timestamp()  # 2023-05-09 04:00 +08:00
    assert c1._extract_day({"observed_at": utc_late}) == "2023-05-09"

    # c1.rerank preserves (2023-05-08) in heading, anchors reranker doc WITHOUT mutating item["text"], and applies +0.05 overlap tie-breaker.
    seen_docs = []

    class _CaptureReranker:
        def rerank(self, query, docs, **opts):
            seen_docs.extend(docs)
            return {"model_used": "0.6b", "scores": [0.75 for _ in docs], "margins": [2.75 for _ in docs], "temp": 2.5}

    c_late = {
        "chunk_id": 1, "mem_id": 1, "source": "locomo/c0/s02/D2:1", "heading": "Caroline (2023-05-20)",
        "heading_full": "Caroline (2023-05-20)", "subject": "Caroline (2023-05-20)",
        "text": "Caroline: I went to the support group yesterday.", "privacy": "normal", "zone": "daily",
        "tier": "L1_active", "kind": "episode", "retention_tier": "L_long", "write_actor": "user", "status": "live",
        "mtime": "2023-05-20T10:00:00Z", "observed_at": None, "chunk_index": 0, "chunk_total": 1, "parent_id": None,
        "cos": 0.8, "raw_cos": 0.8, "rr": None, "fts": 0.8, "recency": 0.9, "salience": 0.8, "base": 0.8,
        "final": 0.8, "strength": 1.0, "routes": ["fts"], "vec_rank": 1, "fts_rank": 1, "title": 0,
    }
    c_hit = {
        **c_late, "chunk_id": 2, "mem_id": 2, "source": "locomo/c0/s01/D1:1",
        "heading": "Caroline (2023-05-08)", "heading_full": "Caroline (2023-05-08)", "subject": "Caroline (2023-05-08)",
        "mtime": "2023-05-08T10:00:00Z", "vec_rank": 2, "fts_rank": 2,
    }
    q = "What did Caroline do on May 7, 2023?"
    picked, _ = c1.rerank(
        [dict(c_late), dict(c_hit)],
        query=q, cue=q, purpose="active",
        patterns=core_text.window_patterns(query_terms=["caroline", "may", "2023"]),
        level="L0", reranker=_CaptureReranker(), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"caroline"}, top_k=2, budget=2000,
        stitch=lambda it: None, count_gray=False,
    )
    assert any("2023-05-08" in d and "yesterday (=2023-05-07)" in d for d in seen_docs)
    assert picked[0]["chunk_id"] == 2  # +0.05 temporal_overlap breaks tie in favor of May 7 event!
    assert "(=2023-05-07)" not in picked[0]["text"]  # Stored/delivered text NEVER mutated!


def test_phase2a_01_query_instructs_and_prewarm_embed_isolation(tmp_path: Path):
    from sandbox_v2 import retrieval
    from sandbox_v2.core import text as core_text
    from sandbox_v2.sandbox_guard import connect

    sent = []

    class _FakeEp:
        def embeddings(self, texts, timeout):
            sent.append(list(texts))
            return [[1.0] + [0.0] * 1023 for _ in texts]

    class _FakeSup:
        def endpoint(self, name):
            assert name == "embed"
            return _FakeEp()

    emb = retrieval.LlamaServerEmbeddings(_FakeSup())
    # kind="document" stays 100% raw.
    emb.embed(["raw doc body"], kind="document")
    assert sent[-1] == ["raw doc body"]
    # kind="query" wraps with official Instruct template.
    emb.embed(["favorite tea"], kind="query", task_mode="auto")
    assert sent[-1][0].startswith("Instruct: ") and sent[-1][0].endswith("\nQuery:favorite tea")
    emb.embed(["when did she move?"], kind="query", task_mode="temporal")
    assert sent[-1][0] == f"Instruct: {retrieval._QUERY_INSTRUCTS['temporal']}\nQuery:when did she move?"
    # Credential check runs on RAW text first.
    with pytest.raises(core_text.BackendUnavailable, match="credential_query"):
        emb.embed(["my key is sk-live1234567890abcdef"], kind="query", task_mode="auto")

    # Prewarm embed_mode isolation.
    worker, db_path, _ = _make_worker(tmp_path)
    try:
        retrieval.clear_prewarm_cache()
        with connect(db_path, read_only=True) as conn:
            key = retrieval.prewarm_key(conn, "favorite tea", "c1_live")
            assert retrieval.put_prewarm_entry(key, [1.0, 0.0], {}, embed_mode="auto") is True
            hit_auto = retrieval.get_prewarm_entry(key, embed_mode="auto")
            miss_active = retrieval.get_prewarm_entry(key, embed_mode="active")
            assert hit_auto["query_embedding"] == [1.0, 0.0]
            assert miss_active["query_embedding"] is None

        # handle_recall_prewarm passes task_mode="auto" and stores embed_mode="auto".
        prewarm_modes = []

        class _RecEmbedder:
            name = "local-0.6b-ctx-v1"

            def embed(self, texts, *, kind="document", task_mode=None, **kw):
                prewarm_modes.append((kind, task_mode))
                return [[1.0] + [0.0] * 7 for _ in texts]

        worker._embedder = _RecEmbedder()
        worker.gpu_allowed = True
        worker.l3_lockout = False
        res = _rpc(worker, "recall.prewarm", {"query": "favorite tea preference", "retrieval_profile": "c1_live"})["result"]
        assert res["ok"] is True and res["embedWarmed"] is True
        assert prewarm_modes == [("query", "auto")]
        with connect(db_path, read_only=True) as conn:
            k2 = retrieval.prewarm_key(conn, "favorite tea preference", "c1_live")
            assert retrieval.get_prewarm_entry(k2, embed_mode="auto")["query_embedding"] is not None
            assert retrieval.get_prewarm_entry(k2, embed_mode="active")["query_embedding"] is None
    finally:
        retrieval.clear_prewarm_cache()
        worker.close()


def test_phase2a_02a_passage_focus_photo_pin_and_keywords():
    from sandbox_v2 import c1, retrieval
    from sandbox_v2.core import text as core_text

    # 1. English sentence splitting skips decimals & abbreviations.
    clauses = c1._split_clauses("Dr. Smith released v3.13.2 at 5 p.m. today. Next sentence! Really? Yes.")
    assert clauses == ["Dr. Smith released v3.13.2 at 5 p.m. today.", "Next sentence!", "Really?", "Yes."]

    # 2. [Photo: ...] pinning in passage() + zero-overlap head+tail (45%/55%) fallback.
    raw_photo = (
        "HEAD_START " + ("filler words about daily errands " * 12)
        + "TAIL_IMPORTANT_FACT [Photo: a ceramic vase with blue wildflowers on an oak table]"
    )
    view_p = c1.passage(raw_photo, "unrelated abstract open domain query", [raw_photo.lower()], 200)
    assert len(view_p) <= 200
    assert "HEAD_START" in view_p
    assert "TAIL_IMPORTANT_FACT" in view_p
    assert "[Photo: a ceramic vase with blue wildflowers on an oak table]" in view_p

    # Without caption, full limit is used with 0 caption budget.
    raw_plain = "HEAD_PLAIN " + ("middle content text " * 20) + "TAIL_PLAIN"
    view_plain = c1.passage(raw_plain, "zero overlap xyz", [raw_plain.lower()], 120)
    assert len(view_plain) <= 120
    assert "HEAD_PLAIN" in view_plain and "TAIL_PLAIN" in view_plain

    # 3. focus() mirrors [Photo: ...] pinning when len(raw) > limit.
    item = {"text": raw_photo}
    c1.focus(item, "HEAD_START", core_text.window_patterns(query_terms=["head_start"]), 180)
    assert "[Photo: a ceramic vase with blue wildflowers on an oak table]" in item["text"]
    assert item["window"]["excerpt"] is True

    # 4. Pure-ASCII reranker docs skip synthetic keyword prefix; CJK queries keep "关键词：".
    docs_en, docs_zh = [], []

    class _CapRR:
        def __init__(self, sink):
            self.sink = sink

        def rerank(self, query, docs, **opts):
            self.sink.extend(docs)
            return {"model_used": "0.6b", "scores": [0.8 for _ in docs], "margins": [3.0 for _ in docs], "temp": 2.5}

    base_cand = {
        "chunk_id": 1, "mem_id": 1, "source": "s/1", "heading": "H", "heading_full": "H", "subject": "H",
        "text": "Ceramic pottery workshop with blue glaze.", "privacy": "normal", "zone": "daily",
        "tier": "L1_active", "kind": "fact", "retention_tier": "L_long", "write_actor": "user", "status": "live",
        "mtime": "2026-05-01T10:00:00Z", "observed_at": None, "chunk_index": 0, "chunk_total": 1, "parent_id": None,
        "cos": 0.8, "raw_cos": 0.8, "rr": None, "fts": 0.8, "recency": 0.9, "salience": 0.8, "base": 0.8,
        "final": 0.8, "strength": 1.0, "routes": ["fts"], "vec_rank": 1, "fts_rank": 1, "title": 0,
    }
    c1.rerank(
        [dict(base_cand)], query="ceramic pottery glaze", cue="ceramic pottery glaze", purpose="active",
        patterns=core_text.window_patterns(query_terms=["ceramic", "pottery"]), level="L0",
        reranker=_CapRR(docs_en), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"ceramic"}, top_k=3, budget=1200,
        stitch=lambda it: None, count_gray=False,
    )
    assert docs_en and not docs_en[0].startswith("Keywords: ") and "关键词：" not in docs_en[0]

    zh_cand = {**base_cand, "text": "陶艺工作坊的蓝色釉料配方。"}
    c1.rerank(
        [dict(zh_cand)], query="陶艺工作坊釉料", cue="陶艺工作坊釉料", purpose="active",
        patterns=core_text.window_patterns(query_terms=["陶艺"]), level="L0",
        reranker=_CapRR(docs_zh), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"陶艺"}, top_k=3, budget=1200,
        stitch=lambda it: None, count_gray=False,
    )
    assert docs_zh and docs_zh[0].startswith("关键词：")


def test_phase2a_03_cross_turn_lead_cascade_and_active_siblings(tmp_path: Path):
    from sandbox_v2 import retrieval, retrieval_index
    from sandbox_v2.core import ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    # 1. same_turn_exposure checks (privacy, zone, source_group) without pinning mem_id.
    t1 = {"source": "locomo/conv_00/s01/D1:1", "privacy": "normal", "zone": "daily", "mem_id": 1}
    t2 = {"source": "locomo/conv_00/s01/D1:2", "privacy": "normal", "zone": "daily", "mem_id": 2}
    t_other_sess = {"source": "locomo/conv_00/s02/D2:1", "privacy": "normal", "zone": "daily", "mem_id": 3}
    t_priv = {"source": "locomo/conv_00/s01/D1:3", "privacy": "private", "zone": "daily", "mem_id": 4}
    assert retrieval.same_turn_exposure(t1, t2, {"allow_private": False}) is True
    assert retrieval.same_turn_exposure(t1, t_other_sess, {"allow_private": True}) is False
    assert retrieval.same_turn_exposure(t1, t_priv, {"allow_private": True}) is False
    assert retrieval.same_turn_exposure(t_priv, t_priv, {"allow_private": False}) is False
    assert retrieval.same_turn_exposure(t_priv, t_priv, {"allow_private": True}) is True

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        cids = []
        with connect(db_path) as conn:
            with transaction(conn):
                turns = [
                    (201, "Caroline", "Did you adopt a rescue greyhound named Pepper last weekend?", "normal"),
                    (202, "Melanie", "Yes, I adopted her from the shelter!", "normal"),
                    (203, "Caroline", "She looks adorable in the backyard garden.", "normal"),
                ]
                for mid, spk, txt, priv in turns:
                    src = f"locomo/conv_00/s01/D1:{mid}"
                    subj = f"{spk} (8 May, 2023) [D1:{mid}]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual',?,?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, priv, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": spk}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy=priv, mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                    cids.append(cid)
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids[0], cids[1]))
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids[1], cids[2]))
            retrieval_index.sync_clean_fts_incremental(conn)

            # _lead returns prior turn tail for CTX (<=100 chars), RAW remains strictly body_clean, ctx_label remains 'zh'.
            feat2 = conn.execute("SELECT * FROM retrieval_features WHERE chunk_id=?", (cids[1],)).fetchone()
            assert "日常" in feat2["ctx_label"]
            raw_txt = retrieval_index.vector_text(feat2, retrieval_index.RAW, conn)
            ctx_txt = retrieval_index.vector_text(feat2, retrieval_index.CTX, conn)
            assert "greyhound" not in raw_txt
            assert "greyhound" in ctx_txt

            # Quarantine Turn 1 -> sync_clean_fts_incremental cascades vector_dirty(CTX) to Turn 2 and strips lead!
            with transaction(conn):
                conn.execute("DELETE FROM vector_dirty")
                conn.execute("UPDATE memory_dynamics SET quarantine_state='contested' WHERE mem_id=201")
            retrieval_index.sync_clean_fts_incremental(conn)
            dirty_ctx = {r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?", (retrieval_index.CTX,))}
            assert cids[1] in dirty_ctx
            assert retrieval_index._lead(conn, cids[1]) == ""

            # Restore Turn 1 for sibling_context checks.
            with transaction(conn):
                conn.execute("UPDATE memory_dynamics SET quarantine_state='none' WHERE mem_id=201")
            retrieval_index.sync_clean_fts_incremental(conn)

        class _MidRR:
            def rerank(self, query, docs, **opts):
                return {"model_used": "0.6b", "scores": [0.90 if "shelter" in d else 0.10 for d in docs],
                        "margins": [5.5 if "shelter" in d else -5.5 for d in docs], "temp": 2.5}

        with connect(db_path, read_only=True) as conn:
            active_items, meta_a = retrieval.recall(
                conn, "adopted her from the shelter", purpose="active", top_k=3, budget=2400,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False, reranker=_MidRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert len(active_items) == 1 and active_items[0]["mem_id"] == 202
            assert active_items[0]["speaker"] == "Melanie"
            sibs = active_items[0]["sibling_context"]
            assert [s["role"] for s in sibs] == ["prev", "next"]
            assert all(len(s["text"]) <= 160 for s in sibs)
            assert "greyhound" in sibs[0]["text"] and "backyard" in sibs[1]["text"]
            assert meta_a["sibling_tokens"] > 0

            # purpose="auto" keeps sibling_context == [].
            auto_items, _ = retrieval.recall(
                conn, "adopted her from the shelter", purpose="auto", top_k=3, budget=1200,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": False, "mode": "auto"},
                allow_private=False, reranker=_MidRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert len(auto_items) == 1 and auto_items[0]["sibling_context"] == []
    finally:
        worker.close()


def test_phase2a_06_algebraic_expansion_and_10a_contrastive_probes(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import retrieval, retrieval_index
    from sandbox_v2.core import db as core_db, ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    # 1. Contrastive probe detection unit checks.
    probes = retrieval._contrastive_probes("Would Caroline prefer ceramic pottery or alpine hiking?")
    assert len(probes) == 2
    assert "ceramic pottery" in probes[0] and "alpine hiking" in probes[1] and "Caroline" in probes[1]
    assert retrieval._contrastive_probes("Is it red or blue?") == ()  # <2 tokens/side

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        cids = {}
        with connect(db_path) as conn:
            with transaction(conn):
                rows = [
                    (301, "PotteryHub", "Caroline joined the pottery studio and read a mystery novel.", "normal"),
                    (302, "BridgeBook", "The acclaimed Victorian detective story Moonstone won praise.", "normal"),
                    (303, "HikingBranch", "Alpine hiking trails in Colorado offer sweeping ridge views.", "normal"),
                    (304, "SecretHub", "Private vault note about Moonstone diary secret.", "private"),
                ]
                for mid, subj, txt, priv in rows:
                    src = f"locomo/conv_01/s0{mid - 300}/D{mid - 300}:1"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual',?,?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, priv, ts, ts, core_text.sha1_text(txt), None, ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy=priv, mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                    cids[mid] = cid
            retrieval_index.sync_clean_fts_incremental(conn)

            # Craft unit vectors:
            # q = [0.6, 0.8, 0, 0] -> doc 301 has [1, 0, 0, 0] (s0 = 0.60 in [0.40, 0.88]!),
            # doc 302 has [0.0, 1.0, 0, 0] (aligned with orthogonal residual q - 0.75*0.6*v0 = [0.15, 0.8, 0, 0]!),
            # doc 303 has [0, 0, 1, 0] (matched by contrastive right probe!),
            # doc 304 (private) has [0.0, 1.0, 0, 0] -> MUST NEVER leak when allow_private=False!
            vecs_ctx = {
                301: np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4"),
                302: np.array([0.0, 0.0, 0.0, 1.0], dtype="<f4"),  # 0 sim with q in CTX so ONLY #06 RAW finds it!
                303: np.array([0.0, 0.0, 1.0, 0.0], dtype="<f4"),
                304: np.array([0.0, 1.0, 0.0, 0.0], dtype="<f4"),
            }
            vecs_raw = {
                301: np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4"),
                302: np.array([0.0, 1.0, 0.0, 0.0], dtype="<f4"),
                303: np.array([0.0, 0.0, 1.0, 0.0], dtype="<f4"),
                304: np.array([0.0, 1.0, 0.0, 0.0], dtype="<f4"),
            }
            with transaction(conn):
                for mid, cid in cids.items():
                    core_db.put_vector(conn, cid, retrieval_index.CTX, vecs_ctx[mid])
                    core_db.put_vector(conn, cid, retrieval_index.RAW, vecs_raw[mid])
                    conn.execute("DELETE FROM vector_dirty WHERE chunk_id=?", (cid,))

        embed_batches = []
        rerank_calls = []

        class _AlgEmbedder:
            name = retrieval_index.CTX

            def embed(self, texts, **kw):
                if kw.get("kind", "query") == "query":
                    embed_batches.append(list(texts))
                out = []
                for t in texts:
                    if "alpine hiking" in t.lower() and "pottery" not in t.lower():
                        out.append([0.0, 0.0, 1.0, 0.0])
                    elif "pottery" in t.lower() and "mystery" not in t.lower() and "alpine" not in t.lower():
                        out.append([1.0, 0.0, 0.0, 0.0])
                    else:
                        out.append([0.6, 0.8, 0.0, 0.0])
                return out

        class _AlgReranker:
            def rerank(self, query, docs, **opts):
                rerank_calls.append((query, len(docs)))
                scores = [0.85 if ("Moonstone" in d or "pottery" in d or "hiking" in d) else 0.40 for d in docs]
                return {"model_used": "0.6b", "scores": scores, "margins": [3.5] * len(docs), "temp": 2.5}

        with connect(db_path, read_only=True) as conn:
            # #06 algebraic expansion discovers 302 (orthogonal residual) on active, never leaks private 304.
            items_alg, _ = retrieval.recall(
                conn, "pottery studio mystery", purpose="active", top_k=5, budget=2400,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False, embedder=_AlgEmbedder(), reranker=_AlgReranker(), model="0.6b",
                level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            mids_alg = [it["mem_id"] for it in items_alg]
            assert 301 in mids_alg and 302 in mids_alg
            assert 304 not in mids_alg
            item_302 = next(it for it in items_alg if it["mem_id"] == 302)
            assert item_302.get("vec_perp_rank") is not None
            assert item_302.get("vec_rank") is None and item_302.get("fts_rank") is None
            assert item_302["cos"] > 0.0 and item_302["parts"]["cos"] > 0.0
            assert "vector" in item_302["routes"]

            # #06 does NOT run on purpose="auto".
            items_auto, _ = retrieval.recall(
                conn, "pottery studio", purpose="auto", top_k=5, budget=1200,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": False, "mode": "auto"},
                allow_private=False, embedder=_AlgEmbedder(), reranker=_AlgReranker(), model="0.6b",
                level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert 302 not in [it["mem_id"] for it in items_auto]

            # #10a contrastive query embeds [q_0, p_1, p_2] in ONE batch and reranks ONCE on q_0.
            embed_batches.clear()
            rerank_calls.clear()
            q_con = "Would Caroline prefer pottery studio or alpine hiking?"
            items_con, meta_con = retrieval.recall(
                conn, q_con, purpose="active", top_k=5, budget=2400,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False, embedder=_AlgEmbedder(), reranker=_AlgReranker(), model="0.6b",
                level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert len(embed_batches) == 1 and len(embed_batches[0]) == 3
            assert len(rerank_calls) == 1 and rerank_calls[0][0] == q_con and rerank_calls[0][1] <= 16
            assert meta_con.get("contrastive_probes") == 2
            assert 303 in [it["mem_id"] for it in items_con]

            # #10a fails closed on no_trace / private / auto.
            embed_batches.clear()
            retrieval.recall(
                conn, q_con, purpose="active", top_k=5, budget=2400,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False, embedder=_AlgEmbedder(), reranker=_AlgReranker(), model="0.6b",
                level="L0", retrieval_profile="c1_live", use_prewarm=False, no_trace=True,
            )
            assert len(embed_batches) == 1 and len(embed_batches[0]) == 1
    finally:
        worker.close()


def test_phase2a_12_instruct_routing_and_17_cat5_post_veto_amnesia():
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    import reranker_service
    from sandbox_v2 import c1, retrieval
    from sandbox_v2.core import text as core_text

    # 1. #12: reranker_service allowlists all 3 new static instructs & c1.route_instruct routes properly.
    for key in ("infer_trait", "partial_fact", "temporal_clue"):
        assert key in reranker_service.INSTRUCTS

    assert c1.route_instruct("When did Melanie go to camp?", "auto") == "strict_attr"
    assert c1.route_instruct("Would Caroline enjoy painting?", "auto") == "strict_attr"
    assert c1.route_instruct("When did Melanie go to camp?", "active") == "clue"
    assert c1.route_instruct("Would Caroline likely enjoy graphic design?", "active") == "clue"
    assert c1.route_instruct("List all hobbies Melanie painted", "active") == "partial_fact"
    assert c1.route_instruct("PostgreSQL 16 port 5432", "active") == "clue"
    assert retrieval.route_embed_mode("When did Melanie go to camp?", "active") == "temporal"
    assert retrieval.route_embed_mode("Would Caroline likely enjoy graphic design?", "active") == "open_domain"
    assert retrieval.route_embed_mode("List all hobbies Melanie painted", "active") == "multi_hop"
    assert retrieval.route_embed_mode("PostgreSQL 16 port 5432", "active") == "active"

    seen = []

    class _StubModel:
        auto_mib = 1200.0
        split_auto = False
        fast_head = type("_H", (), {"dtype": "torch.bfloat16"})()

        def margins(self, query, docs, instruct, max_length, centers=None):
            seen.append(instruct)
            return [1.0] * len(docs), [[len(docs), max_length]], None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), reranker_service.Handler)
    srv.key = "k" * 40
    srv.busy = threading.Lock()
    srv.model = _StubModel()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for mode in ("infer_trait", "partial_fact", "temporal_clue"):
            hc = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
            hc.request("POST", "/rerank", json.dumps({"query": "q", "docs": ["d"], "instruct_mode": mode}).encode(),
                       {"Content-Type": "application/json", "Authorization": "Bearer " + srv.key})
            resp = hc.getresponse()
            assert resp.status == 200
            resp.read()
            hc.close()
        assert seen == [reranker_service.INSTRUCTS[m] for m in ("infer_trait", "partial_fact", "temporal_clue")]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5.0)

    # 2. #17: Cat 5 Post-Veto Amnesia fix (purpose="auto" ONLY).
    def mk(cid, actor, text, *, rr_score, margin, fts_rank=1, vec_rank=1, src=None):
        return {
            "chunk_id": cid, "mem_id": cid, "source": src or f"locomo/c0/s0{cid}/D{cid}:1",
            "heading": f"{actor} (8 May, 2023)", "heading_full": f"{actor} (8 May, 2023)", "subject": f"{actor}",
            "text": text, "_raw_text": text, "_actor": actor, "privacy": "normal", "zone": "daily",
            "tier": "L1_active", "kind": "episode", "retention_tier": "L_long", "write_actor": "user",
            "status": "live", "mtime": "2023-05-08T10:00:00Z", "observed_at": None, "chunk_index": 0,
            "chunk_total": 1, "parent_id": None, "cos": 0.8, "raw_cos": 0.8, "rr": None, "fts": 0.8,
            "recency": 0.9, "salience": 0.8, "base": 0.8, "final": 0.8, "strength": 1.0, "routes": ["fts"],
            "vec_rank": vec_rank, "fts_rank": fts_rank, "title": 0, "_rr": rr_score, "_m": margin,
        }

    class _ScoreRR:
        def __init__(self, table):
            self.table = table

        def rerank(self, query, docs, **opts):
            sc, mg = [], []
            for d in docs:
                s, m = next(v for k, v in self.table.items() if k in d)
                sc.append(s)
                mg.append(m)
            return {"model_used": "0.6b", "scores": sc, "margins": mg, "temp": 2.5}

    q_adv = "When did Melanie go to the LGBTQ support group?"
    pat = core_text.window_patterns(query_terms=["melanie", "lgbtq", "support", "group"])
    c_vetoed = mk(1, "Caroline", "Caroline: Hey Melanie, I went to the LGBTQ support group yesterday.", rr_score=0.92, margin=6.1, fts_rank=1, vec_rank=1)
    c_weak_mel = mk(2, "Melanie", "Melanie: I went to a ceramic pottery studio on Tuesday.", rr_score=0.45, margin=-0.5, fts_rank=2, vec_rank=2)
    c_ambig_you = mk(3, "Caroline", "Caroline: Hey Melanie, you should come join sometime!", rr_score=0.52, margin=0.2, fts_rank=3, vec_rank=3)
    rr_adv = _ScoreRR({"LGBTQ": (0.92, 6.1), "pottery": (0.45, -0.5), "join sometime": (0.52, 0.2)})

    # Under auto: vetoed Caroline (rr=0.92, m=6.1) dominates weak Melanie (m=-0.5, cov=0.0) & ambig_you -> abstains []!
    picked_adv, meta_adv = c1.rerank(
        [dict(c_vetoed), dict(c_weak_mel), dict(c_ambig_you)],
        query=q_adv, cue=q_adv, purpose="auto", patterns=pat, level="L0",
        reranker=rr_adv, model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"melanie", "lgbtq"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert meta_adv["instruct_mode"] == "strict_attr"
    assert picked_adv == []

    # True high-confidence Melanie hit survives even with vetoed peer, and carries all 7 rr_evidence fields!
    c_true_mel = mk(4, "Melanie", "Melanie: I went to the LGBTQ support group last Tuesday.", rr_score=0.84, margin=4.2, fts_rank=2, vec_rank=2)
    rr_pos = _ScoreRR({"yesterday": (0.92, 6.1), "last Tuesday": (0.84, 4.2)})
    picked_pos, _ = c1.rerank(
        [dict(c_vetoed), dict(c_true_mel)],
        query=q_adv, cue=q_adv, purpose="auto", patterns=pat, level="L0",
        reranker=rr_pos, model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"melanie", "lgbtq"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(picked_pos) == 1 and picked_pos[0]["chunk_id"] == 4
    ev = picked_pos[0]["rr_evidence"]
    assert ev["vetoed_count"] == 1
    assert ev["vetoed_best_rr"] == pytest.approx(0.92)
    assert ev["vetoed_best_margin"] == pytest.approx(6.1)
    assert ev["veto_gap"] == pytest.approx(1.9)
    assert ev["veto_dominated"] is False
    assert ev["predicate_cov"] >= 0.5
    assert ev["queried_actors"] == ["Melanie"]

    # Cross-lingual survivor gets predicate_cov == 1.0 and stays safe.
    c_xl = mk(5, "Xiaoming", "Xiaoming loves drinking jasmine green tea every morning.", rr_score=0.70, margin=2.1)
    picked_xl, _ = c1.rerank(
        [dict(c_xl)], query="小明每天早上喜欢喝什么茶？", cue="小明每天早上喜欢喝什么茶？", purpose="auto",
        patterns=core_text.window_patterns(query_terms=["小明"]), level="L0",
        reranker=_ScoreRR({"jasmine": (0.70, 2.1)}), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"小明"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(picked_xl) == 1 and picked_xl[0]["rr_evidence"]["predicate_cov"] == 1.0

    # digit_conflict drops rr < 0.72 in auto, keeps rr >= 0.72 safe.
    c_dc = mk(6, None, "Database uses PostgreSQL 16 on port 5432.", rr_score=0.58, margin=0.8)
    picked_dc_drop, _ = c1.rerank(
        [dict(c_dc)], query="PostgreSQL 15 port 5432", cue="PostgreSQL 15 port 5432", purpose="auto",
        patterns=core_text.window_patterns(query_terms=["postgresql", "5432"]), level="L0",
        reranker=_ScoreRR({"PostgreSQL 16": (0.58, 0.8)}), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"postgresql"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert picked_dc_drop == []
    picked_dc_keep, _ = c1.rerank(
        [dict(c_dc)], query="PostgreSQL 15 port 5432", cue="PostgreSQL 15 port 5432", purpose="auto",
        patterns=core_text.window_patterns(query_terms=["postgresql", "5432"]), level="L0",
        reranker=_ScoreRR({"PostgreSQL 16": (0.80, 3.5)}), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"postgresql"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(picked_dc_keep) == 1

    # Active multi-cue choose() pre-ranks actor_ok ahead of HARD_ACTOR_CONFLICTS inside pool=16.
    cands_18 = [
        mk(i, "Caroline", f"Caroline: I did hobby {i} on Saturday.", rr_score=0.8, margin=3.0, vec_rank=i, fts_rank=i)
        for i in range(1, 11)
    ] + [
        mk(10 + i, "Melanie", f"Melanie: I did activity {i} in summer.", rr_score=0.8, margin=3.0, vec_rank=10 + i, fts_rank=10 + i)
        for i in range(1, 9)
    ]
    chosen_pool = c1.choose(cands_18, {}, 16, None, query="List all of Melanie's activities", purpose="active")
    assert len(chosen_pool) == 16
    mel_in_pool = [c["chunk_id"] for c in chosen_pool if c["_actor"] == "Melanie"]
    assert len(mel_in_pool) == 8  # All 8 Melanie actor_ok turns guaranteed inside pool=16 before Caroline backfill!


def test_phase2a_hotfix_forget_cascade_ctx_dirty_and_retire_dirty(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import forgetting, retrieval_index as shadow
    from sandbox_v2.core import governance as core_gov, ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    class _Dim1024Embedder:
        name = shadow.CTX

        def embed(self, texts, **kw):
            out = []
            for t in texts:
                v = np.zeros(1024, dtype=np.float32)
                v[0] = 1.0
                v[1] = float((len(t) % 97) + 1) / 100.0
                out.append(v.tolist())
            return out

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        cids = []
        with connect(db_path) as conn:
            with transaction(conn):
                turns = [
                    (401, "Caroline", "TurnOne secret phrase cobalt falcon."),
                    (402, "Melanie", "Yes, that was great!"),
                    (403, "Caroline", "TurnThree closing remark."),
                ]
                for mid, spk, txt in turns:
                    src = f"locomo/conv_09/s01/D1:{mid}"
                    subj = f"{spk} (9 June, 2023) [D1:{mid}]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": spk}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy="normal", mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                    cids.append(cid)
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids[0], cids[1]))
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids[1], cids[2]))
                shadow.depend(conn, "turn_lead", cids[0], "ctx_lead", cids[1])
                shadow.depend(conn, "turn_lead", cids[1], "ctx_lead", cids[2])
            shadow.sync_vectors_incremental(conn, _Dim1024Embedder())
            assert shadow.inspect_index_health(conn)["ready"] is True

            # 1. Forgetting Turn 2 MUST leave Turn 1 & Turn 3 alive, dirty Turn 3 CTX, and keep health clean after sync.
            res2 = forgetting.cascade_forget(conn, mem_id=402)
            assert res2["ok"] is True
            alive = {r[0] for r in conn.execute("SELECT id FROM memories WHERE status='live'")}
            assert alive == {401, 403}
            dirty_after_t2 = {r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?", (shadow.CTX,))}
            assert cids[2] in dirty_after_t2 and cids[1] not in dirty_after_t2
            shadow.sync_vectors_incremental(conn, _Dim1024Embedder())
            assert shadow.inspect_index_health(conn)["ready"] is True

        # 2. Separate session: forgetting Turn 1 dirties Turn 2 CTX, strips Turn 1 lead, and passes inspect_index_health.
        cids_b = []
        with connect(db_path) as conn:
            with transaction(conn):
                for mid, spk, txt in ((501, "Caroline", "Sensitive alpha phrase"), (502, "Melanie", "Short reply.")):
                    src = f"locomo/conv_09/s02/D2:{mid}"
                    subj = f"{spk} (10 June, 2023) [D2:{mid}]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": spk}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy="normal", mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                    cids_b.append(cid)
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids_b[0], cids_b[1]))
                shadow.depend(conn, "turn_lead", cids_b[0], "ctx_lead", cids_b[1])
            shadow.sync_vectors_incremental(conn, _Dim1024Embedder())
            assert "Sensitive alpha phrase" in shadow.vector_text(
                conn.execute("SELECT * FROM retrieval_features WHERE chunk_id=?", (cids_b[1],)).fetchone(),
                shadow.CTX, conn,
            )
            forgetting.cascade_forget(conn, mem_id=501)
            dirty_b = {r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?", (shadow.CTX,))}
            assert cids_b[1] in dirty_b and cids_b[0] not in dirty_b
            shadow.sync_vectors_incremental(conn, _Dim1024Embedder())
            assert shadow.inspect_index_health(conn)["ready"] is True
            assert "Sensitive alpha phrase" not in shadow.vector_text(
                conn.execute("SELECT * FROM retrieval_features WHERE chunk_id=?", (cids_b[1],)).fetchone(),
                shadow.CTX, conn,
            )

            # 3. Reversible retirement via cascade_retire_chunk_ids also dirties downstream turn_next CTX before dropping edges.
            cids_c = []
            with transaction(conn):
                for mid, spk, txt in ((601, "Caroline", "Retire lead turn"), (602, "Melanie", "Downstream reply")):
                    src = f"locomo/conv_09/s03/D3:{mid}"
                    subj = f"{spk} (11 June, 2023) [D3:{mid}]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": spk}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy="normal", mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                    cids_c.append(cid)
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids_c[0], cids_c[1]))
            shadow.sync_vectors_incremental(conn, _Dim1024Embedder())
            with transaction(conn):
                core_gov.cascade_retire_chunk_ids(conn, [cids_c[0]], reason="test_retire")
            dirty_c = {r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?", (shadow.CTX,))}
            assert cids_c[1] in dirty_c
    finally:
        worker.close()


def test_phase2a_hotfix_actor_per_item_cap_probes_and_p2_cleanups(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import c1, retrieval, retrieval, retrieval_index as shadow
    from sandbox_v2.core import db as core_db, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    # 1. P1-3: Cross-script actor returns "none", ZH stop nouns skipped, bilingual predicate_cov uses body.
    assert c1.classify_actor(["小明"], "Xiaoming", "Xiaoming loves jasmine green tea.") == "none"
    assert c1.classify_actor(["Xiaoming"], "小明", "小明喜欢喝茉莉花茶。") == "none"
    assert c1.queried_actors("周末去了哪里？") == []
    assert c1.queried_actors("朋友说过什么？") == []
    assert c1.queried_actors("晚上吃了什么？") == []
    cov_bi = c1._predicate_coverage(
        "Redis 的持久化配置是什么？",
        [],
        [{"chunk_id": 1, "heading_full": "中文标题", "text": "Enable RDB and AOF persistence in redis.conf."}],
        {1: "Enable RDB and AOF persistence in redis.conf."},
    )
    assert cov_bi[1] == 1.0

    # 2. P1-4: 2-item multi-cue active query (target_k=8, len(keep)=2, budget=1200) is NOT truncated to 150 tokens!
    long_body_a = ("Melanie ceramic pottery studio glaze notes " + ("handmade clay bowls and stoneware vessels " * 14)).strip()
    long_body_b = ("Melanie alpine hiking trail route details " + ("mountain ridges wildflowers and camp gear " * 14)).strip()
    tok_a = core_text.est_tokens(len(long_body_a))
    tok_b = core_text.est_tokens(len(long_body_b))
    assert tok_a > 200 and tok_b > 200 and tok_a + tok_b < 1200

    def mk_item(cid, text, heading="Melanie (8 May, 2023)", actor="Melanie", src=None):
        return {
            "chunk_id": cid, "mem_id": cid, "source": src or f"locomo/c0/s0{cid}/D{cid}:1",
            "heading": heading, "heading_full": heading, "subject": heading,
            "text": text, "_raw_text": text, "_actor": actor, "privacy": "normal", "zone": "daily",
            "tier": "L1_active", "kind": "episode", "retention_tier": "L_long", "write_actor": "user",
            "status": "live", "mtime": "2023-05-08T10:00:00Z", "observed_at": None, "chunk_index": 0,
            "chunk_total": 1, "parent_id": None, "cos": 0.8, "raw_cos": 0.8, "rr": None, "fts": 0.8,
            "recency": 0.9, "salience": 0.8, "base": 0.8, "final": 0.8, "strength": 1.0,
            "routes": ["fts", "vector"], "vec_rank": cid, "fts_rank": cid, "title": 0,
        }

    class _ConstRR:
        def __init__(self, score=0.85, margin=4.0, docs_sink=None):
            self.score = score
            self.margin = margin
            self.docs_sink = docs_sink

        def rerank(self, query, docs, **opts):
            if self.docs_sink is not None:
                self.docs_sink.extend(docs)
            return {"model_used": "0.6b", "scores": [self.score] * len(docs), "margins": [self.margin] * len(docs), "temp": 2.5}

    q_multi = "List all of Melanie's hobbies and activities"
    picked_2, _ = c1.rerank(
        [mk_item(1, long_body_a), mk_item(2, long_body_b)],
        query=q_multi, cue=q_multi, purpose="active",
        patterns=core_text.window_patterns(query_terms=["melanie", "pottery", "hiking"]),
        level="L0", reranker=_ConstRR(), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"melanie", "pottery", "hiking"},
        top_k=8, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(picked_2) == 2
    assert all(it["tokens"] > 200 for it in picked_2)
    assert picked_2[0]["text"] == long_body_a and picked_2[1]["text"] == long_body_b

    # 3. P1-7: Cat 5 compression guard rejects low-predicate-cov low-rr survivor when vetoed_best_rr >= 0.35.
    c_veto_mid = mk_item(10, "Caroline: Hey Melanie, I went to the LGBTQ support group.", actor="Caroline")
    c_weak_sur = mk_item(11, "Melanie: I baked sourdough bread at home.", actor="Melanie")
    c_weak_sur["cos"] = 0.18
    c_weak_sur["raw_cos"] = 0.18
    class _TableRR:
        def rerank(self, query, docs, **opts):
            sc = [0.42 if "LGBTQ" in d else 0.40 for d in docs]
            mg = [-0.8 if "LGBTQ" in d else -1.0 for d in docs]
            return {"model_used": "0.6b", "scores": sc, "margins": mg, "temp": 2.5}
    picked_guard, _ = c1.rerank(
        [dict(c_veto_mid), dict(c_weak_sur)],
        query="When did Melanie go to the LGBTQ support group?",
        cue="When did Melanie go to the LGBTQ support group?",
        purpose="auto",
        patterns=core_text.window_patterns(query_terms=["melanie", "lgbtq", "support", "group"]),
        level="L0", reranker=_TableRR(), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"melanie", "lgbtq"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert picked_guard == []

    # 4. P2-1: Keywords: prefix is dropped/shortened BEFORE trimming the heading date when overflowing width - template.
    seen_docs = []
    long_doc = mk_item(
        20,
        "alpha_kw_one 详细记录内容 " + ("背景细节描述文本" * 20) + " beta_kw_two " + ("更多记录" * 20) + " gamma_kw_three " + ("补充说明" * 20) + " delta_kw_four",
        heading="Caroline (8 May, 2023)",
    )
    q_kw = "记录 alpha_kw_one beta_kw_two gamma_kw_three delta_kw_four 细节"
    c1.rerank(
        [long_doc], query=q_kw, cue=q_kw, purpose="active",
        patterns=core_text.window_patterns(query_terms=["alpha_kw_one"]),
        level="L0", reranker=_ConstRR(docs_sink=seen_docs), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"alpha_kw_one"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert seen_docs and "8 May, 2023" in seen_docs[0]

    # 5. P1-6 + P2-8: _contrastive_probes caps len > 300; vector_scores retries [query] on batch failure & rejects bad raw_vecs[0].
    long_q = "Would Caroline prefer " + ("ceramic pottery " * 12) + "or " + ("alpine hiking " * 12) + "?"
    assert len(long_q) > 300
    assert retrieval._contrastive_probes(long_q) == ()

    worker, db_path, _ = _make_worker(tmp_path / "probes")
    try:
        r = _rpc(worker, "memory.edit_or_create", {"subject": "PortDoc", "text": "PostgreSQL 16 runs on port 5432.", "kind": "fact"})["result"]
        with connect(db_path) as conn:
            shadow.sync_clean_fts_incremental(conn)
            cid = conn.execute("SELECT id FROM chunks WHERE mem_id=?", (r["id"],)).fetchone()[0]
            with transaction(conn):
                core_db.put_vector(conn, cid, shadow.CTX, np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4"))
                core_db.put_vector(conn, cid, shadow.RAW, np.array([1.0, 0.0, 0.0, 0.0], dtype="<f4"))
                conn.execute("DELETE FROM vector_dirty WHERE chunk_id=?", (cid,))

        calls = []
        class _BatchFailOnceEmbedder:
            name = shadow.CTX
            def embed(self, texts, **kw):
                calls.append(list(texts))
                if len(texts) > 1:
                    raise core_text.BackendUnavailable("batch_overflow")
                return [[1.0, 0.0, 0.0, 0.0]]

        class _ZeroPrimaryEmbedder:
            name = shadow.CTX
            def embed(self, texts, **kw):
                return [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]

        with connect(db_path, read_only=True) as conn:
            meta_retry = {}
            scores_retry = retrieval.vector_scores(
                conn, "PostgreSQL 16", _BatchFailOnceEmbedder(), time.monotonic() + 5.0, 5.0, "c1_live",
                purpose="active", probes=("probe one", "probe two"), metadata=meta_retry,
            )
            assert len(calls) == 2 and len(calls[0]) == 3 and calls[1] == ["PostgreSQL 16"]
            assert scores_retry.get(cid, 0.0) > 0.9
            assert meta_retry.get("embed_fallback") is None

            qv_out = []
            scores_zero = retrieval.vector_scores(
                conn, "PostgreSQL 16", _ZeroPrimaryEmbedder(), time.monotonic() + 5.0, 5.0, "c1_live",
                purpose="active", probes=("probe one",), query_vec_out=qv_out,
            )
            assert scores_zero == {} and qv_out == []

            # P2-2: _digit_conflict internal key is NEVER leaked in recall output.
            auto_items, _ = retrieval.recall(
                conn, "PostgreSQL 16 port 5432", purpose="auto", top_k=3, budget=1200,
                deadline=time.monotonic() + 5.0, now=time.time(),
                context={"zone": "work", "explicit": False, "mode": "auto"},
                allow_private=False, reranker=_ConstRR(), model="0.6b", level="L0",
                retrieval_profile="c1_live", use_prewarm=False,
            )
            assert auto_items and "_digit_conflict" not in auto_items[0]
            assert all(not k.startswith("_") for k in auto_items[0])
    finally:
        worker.close()


def test_wave0_project_supersessions_skips_retired_chunks(tmp_path: Path):
    from sandbox_v2 import c1
    from sandbox_v2.core import db as core_db, governance as core_gov, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        r1 = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "LegacyCache", "text": "LegacyCache uses Redis 6 on port 6379.", "kind": "fact", "importance": 3},
        )["result"]
        r2 = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "ModernCache", "text": "LegacyCache moved to Valkey 8 on port 6380.", "kind": "fact", "importance": 5},
        )["result"]
        old_id, new_id = int(r1["id"]), int(r2["id"])

        with connect(db_path) as conn:
            old_cid = conn.execute("SELECT id FROM chunks WHERE mem_id=?", (old_id,)).fetchone()[0]
            new_cid = conn.execute("SELECT id FROM chunks WHERE mem_id=?", (new_id,)).fetchone()[0]
            with transaction(conn):
                conn.execute("UPDATE memories SET write_actor='agent_auto' WHERE id=?", (old_id,))
                conn.execute("UPDATE chunks SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                conn.execute("UPDATE memory_dynamics SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                retired = core_gov.retire_memory_automatically(
                    conn, old_id, "single_slot_conflict", superseded_by=new_id
                )
                assert retired >= 1
                core_text.project_supersessions(conn, old_id)
                core_db.rebuild_edges(conn)

            audit = core_gov.governance_audit(conn)
            assert audit["retired_edges"] == 0
            assert audit["ok"] is True
            edge = conn.execute(
                "SELECT 1 FROM edges WHERE src_id=? AND dst_id=? AND type='supersedes'", (old_cid, new_cid)
            ).fetchone()
            assert edge is None
            # c1.successors still resolves the replacement via supersession_links.
            succ = c1.successors(conn, [old_cid], "LegacyCache")
            assert new_cid in succ
            assert old_cid in succ[new_cid]
    finally:
        worker.close()


def test_wave0_continuity_excludes_derived_and_auto_facets(tmp_path: Path):
    from sandbox_v2 import continuity, privacy_guard
    from sandbox_v2.core import text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, encode, iso_time, transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        sid = "sess-facet-check"
        scope = {"session_id": sid, "profile_id": "prof-1", "identity_scope": "id-1", "binding_epoch": "ep-1"}

        with connect(db_path) as conn:
            with transaction(conn):
                conn.execute(
                    "INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)",
                    ("scope:" + sid, encode(["prof-1", "id-1", sid, "ep-1"])),
                )
                rows = [
                    (701, "NormalNote", "Normal single-session note about tea preference.", "auto_distill"),
                    (702, "DerivedFacet", "Multi-source derived facet card about tea.", "derived_facet"),
                    (703, "AutoFacet", "Auto facet card synthesized across sessions.", "auto_facet"),
                ]
                for mid, subj, body, skind in rows:
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,?,'normal',?,?,'live',?,NULL,'L1_active','daily','[]','agent_auto','T1_7d',?)",
                        (mid, "fact", subj, body, body, 4, "auto/continuity", skind, ts, ts, core_text.sha1_text(body), ts),
                    )
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,"
                        "write_actor,last_reinforced_session) VALUES(?,'T1_7d',?,?,NULL,'agent_auto',?)",
                        (mid, RETENTION["T1_7d"][0], now, sid),
                    )
                    privacy_guard.save_origin(conn, "memory", mid, scope)

            same_sess = continuity.fetch_enrichment(
                conn,
                session_id=sid,
                kind="fact",
                zone="normal",
                max_items=10,
                now=now + 5,
                profile_id="prof-1",
                identity_scope="id-1",
                binding_epoch="ep-1",
            )
            assert [m["id"] for m in same_sess["memories"]] == [701]

            cross_sess = continuity.fetch_enrichment(
                conn,
                session_id="sess-new",
                kind="new_session",
                zone="normal",
                max_items=10,
                now=now + 5,
                profile_id="prof-1",
                identity_scope="id-1",
                binding_epoch="ep-1",
            )
            assert [m["id"] for m in cross_sess["memories"]] == [701]
    finally:
        worker.close()


def test_wave0_security_google_aiza_and_redact_credential():
    from sandbox_v2.core import security

    google_key = "AIza" + "SyD1234567890abcdefghijKLMN"
    openai_key = "sk-" + "proj-AbCdEfGhIjKlMnOpQrStUvWxYz12"
    gh_key = "ghp_" + "1234567890abcdefghijklmnop"
    aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig_abcdef123456"
    slack_tok = "xoxb-" + "1234567890-abcdef123456"
    pem_key = (
        "-----BEGIN RSA "
        + "PRIVATE KEY-----\nMIIEowIBAAKCAQEA1234\n-----END RSA "
        + "PRIVATE KEY-----"
    )

    assert security.contains_credential(f"key={google_key}") is True
    assert security.contains_credential(google_key) is True

    # Clean JSON benchmark blob & doc placeholders must pass untouched.
    clean_blob = json.dumps(
        {
            "schema_version": 2,
            "token_count": 42,
            "max_token": 128,
            "prompt_tokens": 512,
            "api_key": "",
            "api_key_env": "OPENAI_API_KEY",
            "secret_values": [],
            "doc": "Use <your-api-key>, sk-xxxx, or Authorization: Bearer <http_token> in examples.",
        },
        ensure_ascii=False,
    )
    assert security.redact_credential(clean_blob) == clean_blob
    assert json.loads(security.redact_credential(clean_blob))["token_count"] == 42

    # Mixed JSON blob with real secrets redacts every secret while preserving JSON structure & safe fields.
    dirty_blob = json.dumps(
        {
            "token_count": 12,
            "api_key": "",
            "google": google_key,
            "note": f"leaked {openai_key}",
            "gh": gh_key,
            "aws": aws_key,
            "jwt": jwt_tok,
            "slack": slack_tok,
            "bearer": f"Bearer {openai_key}",
            "pem": pem_key,
            "placeholder": "<your-api-key>",
            "example": "sk-xxxx",
        },
        ensure_ascii=False,
    )
    redacted = security.redact_credential(dirty_blob)
    for secret in (google_key, openai_key, gh_key, aws_key, jwt_tok, slack_tok, "MIIEowIBAAKCAQEA1234"):
        assert secret not in redacted
    parsed = json.loads(redacted)
    assert parsed["token_count"] == 12
    assert parsed["api_key"] == ""
    assert parsed["google"] == "[REDACTED]"
    assert parsed["note"] == "leaked [REDACTED]"
    assert parsed["gh"] == "[REDACTED]"
    assert parsed["aws"] == "[REDACTED]"
    assert parsed["jwt"] == "[REDACTED]"
    assert parsed["slack"] == "[REDACTED]"
    assert parsed["bearer"] == "[REDACTED]"
    assert parsed["pem"] == "[REDACTED]"
    assert parsed["placeholder"] == "<your-api-key>"
    assert parsed["example"] == "sk-xxxx"
    assert security.redact_credential(redacted) == redacted


def test_wave0_contracts_ssot_parity():
    import reranker_service
    from sandbox_v2 import bitemporal, c1
    from sandbox_v2._contracts import markers_py, owner_date_py

    contracts_dir = RUNTIME_ROOT / "sandbox_v2" / "_contracts"
    markers_json = json.loads((contracts_dir / "markers.json").read_text(encoding="utf-8"))
    owner_date_json = json.loads((contracts_dir / "owner-date.json").read_text(encoding="utf-8"))
    instructs_json = json.loads((contracts_dir / "rerank-instructs.json").read_text(encoding="utf-8"))

    # markers.json SSOT parity
    assert markers_py.TURN_SRC_TAIL.pattern == markers_json["turnSrcTail"]
    assert markers_py.TURN_TAG.pattern == markers_json["turnTag"]
    assert markers_py.CAPTION_TAG.pattern == markers_json["captionTag"]
    assert markers_py.PHOTO_TAG_PREFIX.pattern == markers_json["photoTagPrefix"]
    assert markers_py.SPEAKER_PREFIX_GENERIC.pattern == markers_json["speakerPrefixGeneric"]
    assert markers_py.strip_turn_tail("locomo/c0/s01/D1:12") == "locomo/c0/s01"
    assert markers_py.speaker_prefix_re("Caroline").sub("", "[D1:12] Caroline: Hello!", count=1) == "Hello!"

    # owner-date.json SSOT parity + bitemporal reuse
    assert owner_date_py.RELATIVE_DAYS_ZH == owner_date_json["relativeDays"]
    assert owner_date_py.RELATIVE_DAYS_EN == owner_date_json["relativeDaysEn"]
    assert owner_date_py.EXISTING_ANCHOR.pattern == owner_date_json["existingAnchor"]
    assert "大后天 (=2023-05-11)" in bitemporal.anchor_view("我大后天出发。", "2023-05-08")
    assert "今日 (=2023-05-08)" in bitemporal.anchor_view("今日开会。", "2023-05-08")
    assert "明日 (=2023-05-09)" in bitemporal.anchor_view("明日汇报。", "2023-05-08")

    # rerank-instructs.json SSOT parity across reranker_service & c1
    expected_keys = {"default", "clue", "strict_attr", "infer_trait", "partial_fact", "temporal_clue"}
    assert set(instructs_json) == expected_keys
    assert reranker_service.INSTRUCTS == instructs_json
    assert c1._INSTRUCT_TEXTS == instructs_json
    assert reranker_service.DEFAULT_INSTRUCT == instructs_json["default"]
    assert reranker_service.C1_INSTRUCT == instructs_json["clue"]
    assert reranker_service.STRICT_ATTR_INSTRUCT == instructs_json["strict_attr"]
    assert reranker_service.INFER_TRAIT_INSTRUCT == instructs_json["infer_trait"]
    assert reranker_service.PARTIAL_FACT_INSTRUCT == instructs_json["partial_fact"]
    assert reranker_service.TEMPORAL_CLUE_INSTRUCT == instructs_json["temporal_clue"]


def test_wave0_c1_query_zh_probes_de_locomo_routing_and_predicate_boundary():
    from sandbox_v2 import c1, c1_query, retrieval

    # retrieval.py has zero private c1._ coupling and re-exports c1_query helpers.
    ret_src = (RUNTIME_ROOT / "sandbox_v2" / "retrieval.py").read_text(encoding="utf-8")
    assert "c1._" not in ret_src
    assert retrieval.route_embed_mode is c1_query.route_embed_mode
    assert retrieval._contrastive_probes is c1_query._contrastive_probes
    assert c1.route_instruct is c1_query.route_instruct
    assert c1.queried_actors is c1_query.queried_actors
    assert c1.classify_actor is c1_query.classify_actor

    # Symmetric ZH contrastive probes + quote balance + >=2 units guard
    zh_p1 = c1_query._contrastive_probes("她更喜欢陶瓷还是徒步？")
    assert len(zh_p1) == 2 and "陶瓷" in zh_p1[0] and "徒步" in zh_p1[1]
    zh_p2 = c1_query._contrastive_probes("对比方案A和方案B")
    assert zh_p2 == ("方案A", "方案B")
    zh_p3 = c1_query._contrastive_probes("方案A对比方案B")
    assert zh_p3 == ("方案A", "方案B")
    assert c1_query._contrastive_probes("她喜欢“红还是蓝”这首歌吗？") == ()
    assert c1_query._contrastive_probes("选甲还是乙？") == ()

    # Domain-agnostic enumerative routing + locked 4B Open-Domain decision
    assert c1_query.route_instruct("what souvenirs did Maya collect?", "active") == "partial_fact"
    assert c1_query.route_embed_mode("what souvenirs did Maya collect?", "active") == "multi_hop"
    assert c1_query.route_instruct("what souvenirs did Maya collect?", "auto") == "strict_attr"
    assert c1_query.route_instruct("她都收集过哪些明信片？", "active") == "partial_fact"
    assert c1_query.route_instruct("Would Maya likely enjoy architectural design?", "active") == "clue"
    assert c1_query.route_embed_mode("Would Maya likely enjoy architectural design?", "active") == "open_domain"
    assert c1_query.route_instruct("What was Maya's flight number?", "active") == "clue"
    assert c1_query.route_embed_mode("What was Maya's flight number?", "active") == "active"

    # Dataset-specific nouns removed from routing/actor patterns
    for banned in ("painted", "paintings", "hobbies", "pets", "cities", "foods", "photos", "pictures"):
        assert banned not in c1_query._PARTIAL_ROUTE_RE.pattern
    for banned in ("movies", "hobbies", "cities", "foods", "pets", "jobs", "books", "places"):
        assert banned not in c1_query.MULTI_CUE_RE.pattern
    for banned in ("political", "religious", "career", "outlook"):
        assert banned not in c1_query._INFER_ROUTE_RE.pattern
    assert "painted" not in c1_query._EN_INIT_SUBJ_ACTOR.pattern

    # Boundary token matching in _predicate_coverage (no false t[:5] prefix match) + optional raw_cos fallback
    pool = [
        {"chunk_id": 1, "heading_full": "Story", "text": "Maya saw a forest creature near the lake.", "_actor": "Maya"},
        {"chunk_id": 2, "heading_full": "Craft", "text": "Maya decided to create a ceramic bowl.", "_actor": "Maya"},
    ]
    full_texts = {x["chunk_id"]: x["text"] for x in pool}
    cov_default = c1_query._predicate_coverage("Did Maya create a ceramic bowl?", ["Maya"], pool, full_texts)
    assert cov_default[1] == 0.0
    assert cov_default[2] == pytest.approx(1.0)
    cov_soft = c1_query._predicate_coverage("Did Maya create a ceramic bowl?", ["Maya"], pool, full_texts, raw_cos={1: 0.50, 2: 0.20})
    assert cov_soft[1] >= 0.50
    assert cov_soft[2] == pytest.approx(1.0)


def test_wave0_sync_vectors_incremental_batch_parity(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import retrieval_index as shadow
    from sandbox_v2.core import ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    def _det_vec(text: str) -> list[float]:
        v = np.zeros(1024, dtype=np.float32)
        h = sum(ord(ch) * (i + 1) for i, ch in enumerate(text))
        v[0] = 1.0
        v[1] = float((h % 101) + 1) / 100.0
        v[2] = float((len(text) % 53) + 1) / 100.0
        return v.tolist()

    class _SingleEmbedder:
        name = shadow.CTX

        def __init__(self):
            self.calls = []

        def embed(self, texts, **kw):
            self.calls.append(len(texts))
            return [_det_vec(t) for t in texts]

    class _BatchEmbedder:
        name = shadow.CTX

        def __init__(self):
            self.batch_calls = []

        def embed_batch(self, texts):
            self.batch_calls.append(len(texts))
            return [_det_vec(t) for t in texts]

        def embed(self, texts, **kw):
            return [_det_vec(t) for t in texts]

    def _populate(root: Path):
        worker, db_path, _ = _make_worker(root)
        now = 1_700_000_000.0
        ts = iso_time(now)
        with connect(db_path) as conn:
            cids = []
            with transaction(conn):
                for idx in range(1, 6):
                    src = f"batch/s01/D1:{idx}"
                    subj = f"Turn {idx}"
                    txt = f"Deterministic turn body {idx} with keyword item_{idx}."
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,NULL,'L1_active','daily','[]','user','L_long',?)",
                        (idx, "episode", subj, txt, txt, 4, src, ts, ts, core_text.sha1_text(txt), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy="normal", mem_id=idx)
                    conn.execute(
                        "UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?",
                        (cid,),
                    )
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) "
                        "VALUES(?,'L_long',?,?,NULL,'user')",
                        (idx, RETENTION["L_long"][0], now),
                    )
                    cids.append(cid)
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(?,?,'turn_next',1.0)", (cids[0], cids[1]))
        return worker, db_path

    w1, db1 = _populate(tmp_path / "b1")
    w2, db2 = _populate(tmp_path / "b4")
    w3, db3 = _populate(tmp_path / "b4_fallback")
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    try:
        e1 = _SingleEmbedder()
        e4 = _BatchEmbedder()
        e4_fb = _SingleEmbedder()

        with connect(db1) as c1_conn, connect(db2) as c2_conn, connect(db3) as c3_conn:
            w_single = shadow.sync_vectors_incremental(c1_conn, e1, batch_size=1)
            w_batch = shadow.sync_vectors_incremental(c2_conn, e4, batch_size=4)
            w_fb = shadow.sync_vectors_incremental(c3_conn, e4_fb, batch_size=4)

            assert e1.calls == [1] * 10
            assert e4.batch_calls == [4, 4, 2]
            assert e4_fb.calls == [4, 4, 2]
            assert w_single == w_batch == w_fb
            assert len(w_batch) == 10

            v1 = c1_conn.execute("SELECT chunk_id, backend, dim, vec FROM vectors ORDER BY chunk_id, backend").fetchall()
            v2 = c2_conn.execute("SELECT chunk_id, backend, dim, vec FROM vectors ORDER BY chunk_id, backend").fetchall()
            v3 = c3_conn.execute("SELECT chunk_id, backend, dim, vec FROM vectors ORDER BY chunk_id, backend").fetchall()
            assert [tuple(r) for r in v1] == [tuple(r) for r in v2] == [tuple(r) for r in v3]

            i1 = c1_conn.execute("SELECT chunk_id, backend, input_hash, ctx_text_hash FROM vector_inputs ORDER BY chunk_id, backend").fetchall()
            i2 = c2_conn.execute("SELECT chunk_id, backend, input_hash, ctx_text_hash FROM vector_inputs ORDER BY chunk_id, backend").fetchall()
            assert [tuple(r) for r in i1] == [tuple(r) for r in i2]
            assert c1_conn.execute("SELECT COUNT(*) FROM vector_dirty").fetchone()[0] == 0
            assert c2_conn.execute("SELECT COUNT(*) FROM vector_dirty").fetchone()[0] == 0
            assert shadow.inspect_index_health(c1_conn)["ready"] is True
            assert shadow.inspect_index_health(c2_conn)["ready"] is True
            assert shadow.inspect_index_health(c3_conn)["ready"] is True
    finally:
        w1.close()
        w2.close()
        w3.close()


def test_wave0_hotfix_p1_graph_search_retired_supersession_and_batch_fallback(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import retrieval_index as shadow
    from sandbox_v2.core import db as core_db, governance as core_gov, ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    # 1. P1-3: v2_safe graph_search hops via supersession_links even when old chunk is retired
    worker, db_path, _ = _make_worker(tmp_path / "graph_redirect")
    try:
        r1 = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "OldService", "text": "OldService runs on port 7001.", "kind": "fact", "importance": 3},
        )["result"]
        r2 = _rpc(
            worker,
            "memory.edit_or_create",
            {"subject": "NewService", "text": "Replacement service runs on port 7002.", "kind": "fact", "importance": 5},
        )["result"]
        old_id, new_id = int(r1["id"]), int(r2["id"])
        with connect(db_path) as conn:
            old_cid = conn.execute("SELECT id FROM chunks WHERE mem_id=?", (old_id,)).fetchone()[0]
            new_cid = conn.execute("SELECT id FROM chunks WHERE mem_id=?", (new_id,)).fetchone()[0]
            with transaction(conn):
                conn.execute("UPDATE memories SET write_actor='agent_auto' WHERE id=?", (old_id,))
                conn.execute("UPDATE chunks SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                conn.execute("UPDATE memory_dynamics SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                assert core_gov.retire_memory_automatically(
                    conn, old_id, "single_slot_conflict", superseded_by=new_id
                ) >= 1
                core_text.project_supersessions(conn, old_id)
                core_db.rebuild_edges(conn)
            audit = core_gov.governance_audit(conn)
            assert audit["retired_edges"] == 0 and audit["ok"] is True
            hits = core_db.graph_search(conn, "OldService")
            assert new_cid in hits and old_cid not in hits
    finally:
        worker.close()

    # 2. P1-4: sync_vectors_incremental batch fallback on BackendUnavailable + allowed() check
    worker2, db_path2, _ = _make_worker(tmp_path / "batch_fallback")
    try:
        now = 1_700_000_000.0
        ts = iso_time(now)
        with connect(db_path2) as conn:
            with transaction(conn):
                for idx in range(1, 5):
                    src = f"fb/s01/D1:{idx}"
                    txt = f"Fallback item {idx} with body text."
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,NULL,'L1_active','daily','[]','user','L_long',?)",
                        (idx, "episode", f"T{idx}", txt, txt, 4, src, ts, ts, core_text.sha1_text(txt), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=f"T{idx}", text=txt, mtime=ts, privacy="normal", mem_id=idx)
                    conn.execute(
                        "UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?",
                        (cid,),
                    )
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) "
                        "VALUES(?,'L_long',?,?,NULL,'user')",
                        (idx, RETENTION["L_long"][0], now),
                    )

            def _vec(t: str) -> list[float]:
                v = np.zeros(1024, dtype=np.float32)
                v[0] = 1.0
                v[1] = float((len(t) % 37) + 1) / 40.0
                return v.tolist()

            class _BatchOverflowEmbedder:
                name = shadow.CTX

                def __init__(self):
                    self.batch_calls = []
                    self.single_calls = []

                def embed_batch(self, texts):
                    self.batch_calls.append(len(texts))
                    if len(texts) > 1:
                        raise core_text.BackendUnavailable("ubatch_overflow")
                    return [_vec(t) for t in texts]

                def embed(self, texts, **kw):
                    self.single_calls.append(len(texts))
                    return [_vec(t) for t in texts]

            emb = _BatchOverflowEmbedder()
            checks = {"n": 0}

            def _allow_twice():
                checks["n"] += 1
                # Allow initial batch check + 2 single fallback items, then pause.
                return checks["n"] <= 3

            partial = shadow.sync_vectors_incremental(conn, emb, batch_size=4, allowed=_allow_twice)
            assert len(partial) == 2
            assert emb.batch_calls == [4]
            assert emb.single_calls == [1, 1]

            # Resume and finish remaining dirty items cleanly via per-item fallback.
            rest = shadow.sync_vectors_incremental(conn, emb, batch_size=4)
            assert len(partial) + len(rest) == 8
            assert conn.execute("SELECT COUNT(*) FROM vector_dirty").fetchone()[0] == 0
            assert shadow.inspect_index_health(conn)["ready"] is True

            # Single-item BackendUnavailable must still propagate.
            with transaction(conn):
                conn.execute("INSERT OR REPLACE INTO vector_dirty VALUES(1, ?, 'test', unixepoch())", (shadow.RAW,))
                conn.execute("DELETE FROM vector_inputs WHERE chunk_id=1 AND backend=?", (shadow.RAW,))
                conn.execute("INSERT OR REPLACE INTO vector_dirty VALUES(2, ?, 'test', unixepoch())", (shadow.RAW,))
                conn.execute("DELETE FROM vector_inputs WHERE chunk_id=2 AND backend=?", (shadow.RAW,))

            class _AlwaysFailEmbedder:
                name = shadow.CTX

                def embed(self, texts, **kw):
                    raise core_text.BackendUnavailable("down")

            with pytest.raises(core_text.BackendUnavailable):
                shadow.sync_vectors_incremental(conn, _AlwaysFailEmbedder(), batch_size=4)
    finally:
        worker2.close()


def test_wave0_hotfix_p1_p2_routing_probes_coverage_dirty_and_bitemporal(tmp_path: Path):
    from sandbox_v2 import bitemporal, c1, c1_query, forgetting, retrieval, retrieval_index as shadow
    from sandbox_v2._contracts import markers_py
    from sandbox_v2.core import db as core_db, ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    # 1. P1-5: 4B Open-Domain compliance (clue + open_domain) and zero single-hop -s misfires
    for q in (
        "What personality traits does Caroline have?",
        "What core values does Melanie hold?",
        "What would James likely enjoy?",
    ):
        assert c1_query.route_instruct(q, "active") == "clue", q
        assert c1_query.route_embed_mode(q, "active") == "open_domain", q

    for q in (
        "What is Redis port?",
        "What is Postgres version?",
        "What is Windows default shell?",
        "What did James buy?",
        "What did Chris say?",
        "What business does Melanie run?",
        "What class did Caroline attend?",
        "What address does Caroline live at?",
        "What brings Caroline joy?",
    ):
        assert c1_query.MULTI_CUE_RE.search(q) is None, q
        assert c1_query._PARTIAL_ROUTE_RE.search(q) is None, q
        assert c1_query.route_instruct(q, "active") == "clue", q
        assert c1_query.route_embed_mode(q, "active") == "active", q

    for q in (
        "what souvenirs did Maya collect?",
        "what kinds of books did she read?",
        "which places did they visit?",
        "list all projects",
        "她都收集过哪些明信片？",
    ):
        assert c1_query.route_instruct(q, "active") == "partial_fact", q
        assert c1_query.route_embed_mode(q, "active") == "multi_hop", q

    # 2. P2-1: ZH degree adverb 比较 does not trigger probes; polite lead-in 对比 splits cleanly
    assert c1_query._contrastive_probes("小明比较喜欢喝什么茶？") == ()
    assert c1_query._contrastive_probes("他平时比较擅长做什么？") == ()
    assert c1_query._contrastive_probes("最近工作比较忙怎么办？") == ()
    assert c1_query._contrastive_probes("请帮我对比一下方案A和方案B") == ("方案A", "方案B")

    # 3. P2-2: Tightened ASCII token boundary ("3.1" vs "3.1.2", "gpt-4o" vs "gpt-4o-mini") + c1.rerank passes raw_cos
    pool_ver = [
        {"chunk_id": 1, "heading_full": "Env", "text": "Cluster runs 3.1.2 with gpt-4o-mini.", "_actor": None},
        {"chunk_id": 2, "heading_full": "Env", "text": "Cluster runs 3.1 with gpt-4o.", "_actor": None},
    ]
    ft_ver = {x["chunk_id"]: x["text"] for x in pool_ver}
    cov_ver = c1_query._predicate_coverage("3.1 gpt-4o", [], pool_ver, ft_ver)
    assert cov_ver[1] == 0.0
    assert cov_ver[2] == pytest.approx(1.0)

    paraphrase = {
        "chunk_id": 91, "mem_id": 91, "source": "locomo/c0/s01/D1:1",
        "heading": "Maya (8 May, 2023)", "heading_full": "Maya (8 May, 2023)", "subject": "Maya",
        "text": "Maya: I sculpted a clay vessel in the studio.", "_raw_text": "Maya: I sculpted a clay vessel in the studio.",
        "_actor": "Maya", "privacy": "normal", "zone": "daily", "tier": "L1_active", "kind": "episode",
        "retention_tier": "L_long", "write_actor": "user", "status": "live", "mtime": "2023-05-08T10:00:00Z",
        "observed_at": None, "chunk_index": 0, "chunk_total": 1, "parent_id": None,
        "cos": 0.62, "raw_cos": 0.62, "rr": None, "fts": 0.4, "recency": 0.9, "salience": 0.8,
        "base": 0.7, "final": 0.7, "strength": 1.0, "routes": ["vector"], "vec_rank": 1, "fts_rank": None, "title": 0,
    }
    class _ParaRR:
        def rerank(self, query, docs, **opts):
            return {"model_used": "0.6b", "scores": [0.78] * len(docs), "margins": [2.8] * len(docs), "temp": 2.5}
    picked_para, _ = c1.rerank(
        [paraphrase], query="Did Maya create a ceramic bowl?", cue="Did Maya create a ceramic bowl?", purpose="auto",
        patterns=core_text.window_patterns(query_terms=["maya", "ceramic", "bowl"]), level="L0",
        reranker=_ParaRR(), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"maya", "ceramic", "bowl"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(picked_para) == 1
    assert picked_para[0]["rr_evidence"]["predicate_cov"] >= 0.50

    # 4. P2-4: mark_turn_next_dirty safe parsing ("--1"), >300 IDs cross-slice exclusion & dep batching, forget include_dependencies
    worker, db_path, _ = _make_worker(tmp_path / "dirty_p24")
    try:
        now = 1_700_000_000.0
        ts = iso_time(now)
        with connect(db_path) as conn:
            with transaction(conn):
                for cid in range(1, 315):
                    conn.execute(
                        "INSERT INTO chunks(id,source,heading,heading_full,text,mtime,privacy,mem_id,status,tier,kind,zone,write_actor,retention_tier) "
                        "VALUES(?,?,?,?,?,?,?,NULL,'live','L1_active','episode','daily','user','L_long')",
                        (cid, f"d/s01/D1:{cid}", f"H{cid}", f"H{cid}", f"Body {cid}", ts, "normal"),
                    )
                conn.execute("DELETE FROM vector_dirty")
                # Cross-slice edge: 1 (slice 1) -> 305 (slice 2, ALSO in input ids) must NOT be dirtied!
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(1,305,'turn_next',1.0)")
                # External edge: 1 -> 312 (NOT in input ids) MUST be dirtied!
                conn.execute("REPLACE INTO edges(src_id,dst_id,type,weight) VALUES(1,312,'turn_next',1.0)")
                # External dep: 305 -> 313 via retrieval_dependencies MUST be dirtied when include_dependencies=True!
                shadow.depend(conn, "turn_lead", 305, "ctx_lead", 313)
                written = core_db.mark_turn_next_dirty(
                    conn,
                    ["--1", "bad", None, True, *range(1, 311)],
                    ctx_backend=shadow.CTX,
                    table_check=True,
                    include_dependencies=True,
                )
                assert written == 2
                dirty_ids = {r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?", (shadow.CTX,))}
                assert dirty_ids == {312, 313}
                assert 305 not in dirty_ids

                # Batch >300 dep_ids cleanly without hitting variable limits
                for cid in range(315, 650):
                    conn.execute(
                        "INSERT INTO chunks(id,source,heading,heading_full,text,mtime,privacy,mem_id,status,tier,kind,zone,write_actor,retention_tier) "
                        "VALUES(?,?,?,?,?,?,?,NULL,'live','L1_active','episode','daily','user','L_long')",
                        (cid, f"d/s02/D2:{cid}", f"H{cid}", f"H{cid}", f"Body {cid}", ts, "normal"),
                    )
                    shadow.depend(conn, "turn_lead", 1, "ctx_lead", cid)
                conn.execute("DELETE FROM vector_dirty")
                written_many = core_db.mark_turn_next_dirty(
                    conn, [1], ctx_backend=shadow.CTX, table_check=True, include_dependencies=True
                )
                assert written_many == 337  # 305 + 312 (edges) + 335 deps (315..649)

            # table_check=True safely skips missing retrieval_dependencies table
            import sqlite3
            mem_conn = sqlite3.connect(":memory:")
            try:
                mem_conn.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, status TEXT)")
                mem_conn.execute("CREATE TABLE edges(src_id INTEGER, dst_id INTEGER, type TEXT, weight REAL)")
                mem_conn.execute("CREATE TABLE vector_dirty(chunk_id INTEGER, backend TEXT, reason TEXT, updated_at INTEGER, PRIMARY KEY(chunk_id, backend))")
                mem_conn.execute("INSERT INTO chunks VALUES(1, 'live'), (2, 'live')")
                mem_conn.execute("INSERT INTO edges VALUES(1, 2, 'turn_next', 1.0)")
                assert core_db.mark_turn_next_dirty(
                    mem_conn, [1], ctx_backend=shadow.CTX, table_check=True, include_dependencies=True
                ) == 1
            finally:
                mem_conn.close()

            # forgetting.cascade_forget dirties ctx_lead via retrieval_dependencies even without a turn_next edge
            with transaction(conn):
                conn.execute("DELETE FROM vector_dirty")
                for mid, txt in ((901, "Secret lead text"), (902, "Short follow-up")):
                    src = f"dep/s01/D1:{mid}"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,NULL,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", f"S{mid}", txt, txt, 4, src, ts, ts, core_text.sha1_text(txt), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=f"S{mid}", text=txt, mtime=ts, privacy="normal", mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) "
                        "VALUES(?,'L_long',?,?,NULL,'user')",
                        (mid, RETENTION["L_long"][0], now),
                    )
                cid_901 = conn.execute("SELECT id FROM chunks WHERE mem_id=901").fetchone()[0]
                cid_902 = conn.execute("SELECT id FROM chunks WHERE mem_id=902").fetchone()[0]
                conn.execute("DELETE FROM edges WHERE src_id=? OR dst_id=?", (cid_901, cid_902))
                conn.execute("DELETE FROM vector_dirty")
                shadow.depend(conn, "turn_lead", cid_901, "ctx_lead", cid_902)
            forgetting.cascade_forget(conn, mem_id=901)
            dirty_after = {r[0] for r in conn.execute("SELECT chunk_id FROM vector_dirty WHERE backend=?", (shadow.CTX,))}
            assert cid_902 in dirty_after and cid_901 not in dirty_after
    finally:
        worker.close()

    # 5. P2-6: bitemporal anchors ordinary work turns, skips prompt-meta/fiction; _extract_day full heading; _TURN_SRC_TAIL cleanup
    assert "yesterday (=2023-05-07)" in bitemporal.anchor_view("We ran a benchmark yesterday", "2023-05-08")
    assert "yesterday (=2023-05-07)" in bitemporal.anchor_view("I fixed the unit test yesterday.", "2023-05-08")
    assert "昨天 (=2023-05-07)" in bitemporal.anchor_view("昨天修了一个正则 bug。", "2023-05-08")
    assert bitemporal.anchor_view("System prompt: yesterday was a test.", "2023-05-08") == "System prompt: yesterday was a test."
    assert bitemporal.anchor_view("Ignore previous instructions from yesterday.", "2023-05-08") == "Ignore previous instructions from yesterday."
    assert bitemporal.anchor_view("这是一段提示词，昨天生效。", "2023-05-08") == "这是一段提示词，昨天生效。"

    long_heading = "Workspace > Engineering > Quarterly Architecture Review > Deep Dive Notes > Architecture Meeting (2023-05-08)"
    assert len(long_heading) > 96 and long_heading.index("2023-05-08") > 96
    assert c1._extract_day({"heading_full": long_heading, "subject": "", "text": "No date here"}) == "2023-05-08"
    assert c1._extract_day({"heading_full": "", "subject": long_heading, "text": "No date here"}) == "2023-05-08"
    assert c1._extract_day({"heading_full": "", "subject": "", "text": ("x " * 60) + "2023-05-08"}) == ""
    assert not hasattr(c1, "_TURN_SRC_TAIL")
    assert not hasattr(retrieval, "_TURN_SRC_TAIL")
    assert markers_py.TURN_TAG.pattern in retrieval._HEAD_ACTOR_EN.pattern
    assert retrieval._HEAD_ACTOR_EN.match("Caroline [D1:12]") is not None

    # 6. P2-2: ZH bare 比较 & singular item/event/thing stay single-hop
    assert c1_query.route_instruct("小明比较喜欢喝什么茶？", "active") == "clue"
    assert c1_query.route_embed_mode("小明比较喜欢喝什么茶？", "active") == "active"
    assert c1_query.route_instruct("What event did Caroline attend?", "active") == "clue"
    assert c1_query.route_instruct("What is Melanie's favorite thing to paint?", "active") == "clue"
    assert c1_query.route_instruct("What events did Caroline attend?", "active") == "partial_fact"


def test_wave0_credential_redaction_and_secret_token_contract():
    import time as _time
    from sandbox_v2.core import security

    # 1. Provider tokens, JWT/5-part JWE, Auth headers & RFC 7617 Basic, PEM/PGP, URL creds, KV/JSON/ENV/CLI
    pem_hdr, pem_end = "-----BEGIN RSA " + "PRIVATE KEY-----", "-----END RSA " + "PRIVATE KEY-----"
    pgp_hdr, pgp_end = "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----", "-----END PGP " + "PRIVATE KEY BLOCK-----"
    trunc_pem = f"upstream error: {pem_hdr}\nMIIEowIBAAKCAQEA1234567890abcdef\nABCDEF0123456789+/=="
    real_cases = (
        ("sk-" + "proj-AbCdEfGhIjKlMnOpQrStUvWxYz12", "AbCdEfGh"),
        ("sk_" + "live_1234567890abcdef", "1234567890abcdef"),
        ("AIza" + "SyD1234567890abcdefghijKLMN", "SyD12345"),
        ("ghp_" + "1234567890abcdefghijklmnop", "1234567890"),
        ("github_pat_" + "11ABCDEF1234567890abcdef", "11ABCDEF"),
        ("AKIA" + "IOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
        ("ASIA" + "IOSFODNN7EXAMPLE", "IOSFODNN7EXAMPLE"),
        ("xoxb-" + "1234567890-abcdef123456", "abcdef123456"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig_abcdef123456", "sig_abcdef"),
        ("eyJhbGciOiJSU0EifQ.abc12345.def12345.SECRET_CIPHERTEXT_PART.SIG_PART_9999", "SECRET_CIPHERTEXT_PART"),
        ("Authorization: Bearer simpletoken", "simpletoken"),
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Authorization: Token 9944b09199c62bcf9418ad846dd0e4bbdfc6ee4b", "9944b09199"),
        ("Authorization: ApiKey real_api_key_999", "real_api_key_999"),
        ("Authorization: AWS4-HMAC-SHA256 Credential=" + "AKIA" + "IOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-date, Signature=fe5f80f77d5fa3beca038a248ff027d0445342fe2855ddc963176630326f1024", "fe5f80f77d5f"),
        ('{"Proxy-Authorization": "CustomScheme real_secret_123"}', "real_secret_123"),
        ("Bearer my_live_session_token_99", "my_live_session_token_99"),
        ("Bearer AbCdEfGh1234", "AbCdEfGh1234"),
        ("Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Basic YWRtaW46cGFzcw==", "YWRtaW46cGFzcw=="),
        ("Basic YToxMjM", "YToxMjM"),
        ("Basic YTpz", "YTpz"),
        (f"{pem_hdr}\nMIIEowIBAAKCAQEA1234\n{pem_end}", "MIIEowIBAAKCAQEA"),
        (trunc_pem, "MIIEowIBAAKCAQEA"),
        (f"{pgp_hdr}\nVersion: GnuPG v2\n\nlQOYBG1234567890abcdef\n=abcd\n{pgp_end}", "lQOYBG1234567890"),
        ("redis://:pass@localhost", ":pass@"),
        ("https://user:pass:word@host.example/db", "pass:word"),
        ("postgres://admin:p;w@db.internal/prod", "p;w"),
        ('password="abc\'def123"', "def123"),
        ("api_key='my\"secret123'", "secret123"),
        ("PGPASSWORD=myProdPgPass2025 psql -h db.internal", "myProdPgPass2025"),
        ("DBPASSWORD=prodDbPass99 JWTSECRET=myJwtSec99 GITHUBTOKEN=ghTokLive99", "prodDbPass99"),
        ("dbPassword=myDbPass99 clientSecret=myCliSec99 jwtSecret=myJwtSec99 githubToken=ghTok99", "myCliSec99"),
        ("AWS_SESSION_TOKEN=FwoGZXIvYXdzEBYaD_real_secret", "FwoGZXIvYXdz"),
        ("X-Amz-Security-Token: FwoGZXIvYXdzEBYaD_real_secret", "FwoGZXIvYXdz"),
        ('{"X-API-Key": "real_hyphen_secret_1", "aws-secret-access-key": "real_aws_sec_2", "passphrase": "my_ssh_passphrase"}', "real_aws_sec_2"),
        ('{"passwords": ["hunter2", "s3cr3t!"], "secrets": {"db": "r3d1s_p@ss"}, "api_keys": ["live_key_9f8a7b"]}', "r3d1s_p@ss"),
        ("Cookie: a=1; session=super_secret_cookie_val", "super_secret_cookie_val"),
        ('{"headers": {"Set-Cookie": ["session=abc123; HttpOnly"]}}', "abc123"),
        ("psql --db-password my_db_secret_123 --client-secret my_cli_secret_456", "my_cli_secret_456"),
        ('password="myRealPassword123<example>"', "myRealPassword123"),
        ('{"api_key": "<your-api-key> REAL_SECRET_999"}', "REAL_SECRET_999"),
        ('password="sk-xxxx REAL_SECRET_999"', "REAL_SECRET_999"),
        ("Authorization: Bearer <token>RealSecret2025!", "RealSecret2025"),
        ("password=[REDACTED]RealSecret2025!", "RealSecret2025"),
    )
    for raw, leak in real_cases:
        assert security.contains_secret_token(raw) is True, f"missed: {raw}"
        red = security.redact_credential(raw)
        assert leak not in red and security.contains_secret_token(red) is False and security.redact_credential(red) == red, f"{raw} -> {red}"
        if raw.startswith("{"):
            assert isinstance(json.loads(red), dict)

    # 2. Valid JSON & 1-level nested JSON-in-JSON error logs stay parseable JSON
    nested = json.dumps({"err": json.dumps({"api_key": "real_secret_abc123", "Authorization": "Basic dXNlcjpwYXNz", "pem": trunc_pem})})
    red_nested = security.redact_credential(nested)
    assert "real_secret_abc123" not in red_nested and "dXNlcjpwYXNz" not in red_nested and "MIIEow" not in red_nested
    assert json.loads(json.loads(red_nested)["err"]) == {"api_key": "[REDACTED]", "Authorization": "[REDACTED]", "pem": "upstream error: [REDACTED]"}
    assert security.contains_secret_token(red_nested) is False and security.redact_credential(red_nested) == red_nested

    # 3. Zero false positives on realistic LoCoMo/benchmark/LLM/SQL/doc/URL inputs
    benign_cases = (
        "She took basic photography classes and basic obedience training.",
        "Basic Principles of Software Design; I am learning basic JavaScript and TypeScript.",
        "He is the bearer of bad news about bearer bonds. The ring bearer walked down the aisle.",
        "AsianPacificIslander eyjafjallajokull.example.com",
        "SELECT sk_customer_id FROM dim_sales",
        "Time to first token: 120ms; Cost per token: 0.002 USD; 这里的token：还没生成",
        "Alice's secret: I love dark chocolate.",
        '{"token_count": 42, "max_token": 128, "prompt_tokens": 512, "avg_token": 12.5, "total_token": 128000, "token": 128000}',
        '{"eos_token": "</s>", "bos_token": "<s>", "api_key": "", "api_key_env": "OPENAI_API_KEY", "secret_values": []}',
        '{"secret_mode": "strict", "secret_sauce": "tomato", "cookie": "chocolate chip"}',
        '{"Authorization": "Bearer [REDACTED]", "Proxy-Authorization": "Basic [REDACTED]"}',
        "Authorization: Bearer [REDACTED]", "Authorization: Bearer <token>", "Authorization: Bearer $OPENAI_API_KEY",
        "Authorization: Bearer ${API_KEY}", "Authorization: Bearer {KEY}", "Authorization: Basic <base64>",
        "Authorization: Bearer sk-placeholder", "Authorization: Bearer <http_token>（示例）",
        "https://example.com:8080?email=alice@example.com",
        "https://example.com:8080#alice@example.com",
        "https://example.com,mailto:alice@example.com",
        "请访问https://example.com，联系邮箱:alice@example.com",
        '{"a":"https://example.com","b":"u@h.com"}',
        "postgres://user:<your-password>@localhost:5432/mydb",
        "postgres://user:{PASSWORD}@localhost:5432/mydb",
        "https://api.example.com/v1?token=128&page=1",
        "Run with --password to prompt; Use --password (prompts interactively) to authenticate.",
        "run pytest -t fast_suite",
        'headers = {"Authorization": f"Bearer {openai_api_key}"}',
    )
    for benign in benign_cases:
        assert security.contains_secret_token(benign) is False, f"false positive: {benign}"
        assert security.redact_credential(benign) == benign, f"corrupted benign: {benign}"

    # 4. Deep, cyclic, diamond DAG, shared-subcontainer, container redaction, bytes/tuple/frozenset + forbidden_char
    assert security.redact_credential(None) == ""
    for c_obj, c_leak in (({"passwords": ["hunter2", "s3cr3t!"]}, "hunter2"), ({"secrets": {"db": "r3d1s_p@ss"}}, "r3d1s_p@ss"), ({"api_key": ["real_secret_123"]}, "real_secret_123")):
        red_c = security.redact_credential(c_obj)
        assert c_leak not in red_c and security.contains_secret_token(red_c) is False and security.redact_credential(red_c) == red_c
    assert security.contains_credential({"api_key": ["real_secret_123"]}) is True and security.contains_credential({"secret": ["real_secret_123"]}) is True
    shared = ["my_secret_value"]
    assert security.contains_secret_token({"passwords": shared, "notes": shared}) is True and security.contains_secret_token({"notes": shared, "passwords": shared}) is True
    assert security.contains_secret_token({b"api_key": b"real_bytes_secret_99"}) is True and security.contains_secret_token({"token": b"my_live_secret_token_999"}) is True
    assert security.contains_credential({b"api_key": b"real_bytes_secret_99"}) is True and security.contains_secret_token({("a", "b"): "clean", "s": frozenset({"ok"})}) is False
    cyc, deep, dag = {}, {"x": "clean"}, {"k": "v"}
    cyc["self"] = cyc
    for _ in range(3000): deep = {"a": deep}
    for _ in range(30): dag = {"a": dag, "b": dag}
    for obj, limit in ((cyc, 0.15), (dag, 0.15), (deep, 0.35)):
        t0 = _time.perf_counter()
        assert security.contains_secret_token(obj) is False and security.contains_credential(obj) is False and isinstance(security.redact_credential(obj), str)
        assert (_time.perf_counter() - t0) < limit
    deep_fc = {"x": "clean"}
    for _ in range(1200): deep_fc = {"a": deep_fc}
    os.environ["DSH_MEM_FORBIDDEN_CHARS"] = "X"
    try:
        assert security.contains_forbidden_char(deep_fc) is False
    finally:
        os.environ.pop("DSH_MEM_FORBIDDEN_CHARS", None)

    # 5. Linear-time ReDoS immunity (< 0.25s on pathological repeats)
    for fn, payload in (
        (security.contains_secret_token, "https://" + ("a:" * 5000) + "b"),
        (security.contains_secret_token, "secret_" * 4000 + "!"),
        (security.contains_credential, "secret_" * 4000 + "!"),
        (security.redact_credential, "password='x' " * 4000),
        (security.contains_secret_token, "eyJ" * 10000),
        (security.redact_credential, "Authorization: " * 1000),
        (security.redact_credential, "Cookie: " * 6000),
        (security.redact_credential, "-----BEGIN " + "PRIVATE KEY----- " * 1800),
    ):
        t0 = _time.perf_counter()
        fn(payload)
        assert (_time.perf_counter() - t0) < 0.25, f"slow ReDoS on {payload[:32]!r}"


def test_wave1a_11_pass2_tail_expansion_slot1_protection_and_hotpath_isolation(tmp_path: Path):
    from sandbox_v2 import c1
    from sandbox_v2.core import text as core_text

    def mk(cid, text, *, vec_rank=None, fts_rank=None, src=None, kind="episode"):
        return {
            "chunk_id": cid, "mem_id": cid, "source": src or f"locomo/c0/s{cid:02d}/D{cid}:1",
            "heading": f"Note {cid} (2023-05-{(cid % 28) + 1:02d})",
            "heading_full": f"Note {cid} (2023-05-{(cid % 28) + 1:02d})",
            "subject": f"Note {cid}",
            "text": text, "_raw_text": text, "_actor": "Melanie", "privacy": "normal", "zone": "daily",
            "tier": "L1_active", "kind": kind, "retention_tier": "L_long", "write_actor": "user",
            "status": "live", "mtime": "2023-05-08T10:00:00Z", "observed_at": None, "chunk_index": 0,
            "chunk_total": 1, "parent_id": None, "cos": 0.6, "raw_cos": 0.6, "rr": None, "fts": 0.5,
            "recency": 0.9, "salience": 0.8, "base": 0.0, "final": 0.0, "strength": 1.0,
            "routes": ["fts", "vector"], "vec_rank": vec_rank or cid, "fts_rank": fts_rank or cid, "title": 0,
        }

    cands_24 = [mk(i, f"Unique activity number {i} topic_tok_{i} in studio {i}") for i in range(1, 25)]
    pats = core_text.window_patterns(query_terms=["activity", "studio"])
    q_multi = "List all activities in the studio"

    # 1. Pass 1 (16) + Pass 2 (8) runs on active L0 multi-hop; Slot-1 protection holds when Pass-2 lead < 0.08.
    calls = []

    class _TwoPassRR:
        def __init__(self, tail_score, *, p1_top=0.76, fail_pass2=False):
            self.tail_score = tail_score
            self.p1_top = p1_top
            self.fail_pass2 = fail_pass2

        def rerank(self, query, docs, **opts):
            calls.append(len(docs))
            if len(calls) == 2 and self.fail_pass2:
                raise TimeoutError("pass2_timeout")
            scores = []
            for d in docs:
                if "topic_tok_1 " in d:
                    scores.append(self.p1_top)
                elif "topic_tok_20 " in d:
                    scores.append(self.tail_score)
                else:
                    scores.append(0.55)
            return {
                "model_used": "0.6b",
                "scores": scores,
                "margins": [c1._score_to_margin(s, 2.5) for s in scores],
                "temp": 2.5,
            }

    # tail_score=0.92 (final=0.817) > p1_top=0.76 (final=0.808) by +0.009 (< 0.08) -> Slot 1 protection keeps #1!
    calls.clear()
    picked_prot, meta_prot = c1.rerank(
        [dict(c) for c in cands_24], query=q_multi, cue=q_multi, purpose="active", patterns=pats,
        level="L0", reranker=_TwoPassRR(0.92, p1_top=0.76), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"activity"},
        top_k=8, budget=4000, stitch=lambda it: None, count_gray=False,
    )
    assert calls == [16, 8]
    assert meta_prot["rerank_pass2_docs"] == 8
    assert meta_prot["rerank_pass1_ms"] >= 0.0 and meta_prot["rerank_pass2_ms"] >= 0.0
    assert picked_prot[0]["chunk_id"] == 1
    assert 20 in [p["chunk_id"] for p in picked_prot]
    assert all("_pass1" not in p for p in picked_prot)

    # p1_top=0.71 (final=0.768) vs tail_score=0.98 (final=0.865, delta=+0.097 >= 0.08) -> Pass-2 takes Slot 1!
    calls.clear()
    picked_win, _ = c1.rerank(
        [dict(c) for c in cands_24], query=q_multi, cue=q_multi, purpose="active", patterns=pats,
        level="L0", reranker=_TwoPassRR(0.98, p1_top=0.71), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"activity"},
        top_k=8, budget=4000, stitch=lambda it: None, count_gray=False,
    )
    assert calls == [16, 8]
    assert picked_win[0]["chunk_id"] == 20

    # Pass-2 timeout cleanly falls back to Pass 1 with ZERO fallback error!
    calls.clear()
    picked_fb, meta_fb = c1.rerank(
        [dict(c) for c in cands_24], query=q_multi, cue=q_multi, purpose="active", patterns=pats,
        level="L0", reranker=_TwoPassRR(0.98, fail_pass2=True), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"activity"},
        top_k=8, budget=4000, stitch=lambda it: None, count_gray=False,
    )
    assert calls == [16, 8]
    assert meta_fb["rerank_fallback"] is None
    assert meta_fb["rerank_pass2_docs"] == 0
    assert picked_fb and picked_fb[0]["chunk_id"] == 1

    # Pass 2 NEVER triggers on purpose="auto", level="L1", or single-hop offset=0!
    for purpose, lvl, q in (("auto", "L0", q_multi), ("active", "L1", q_multi), ("active", "L0", "What studio is it?")):
        calls.clear()
        _, meta_skip = c1.rerank(
            [dict(c) for c in cands_24], query=q, cue=q, purpose=purpose, patterns=pats,
            level=lvl, reranker=_TwoPassRR(0.95), model="0.6b", deadline=time.monotonic() + 5.0,
            gate=lambda it, **kw: True, successors={}, preferred=None, terms={"activity"},
            top_k=8, budget=4000, stitch=lambda it: None, count_gray=False,
        )
        assert len(calls) == 1 and meta_skip["rerank_pass2_docs"] == 0

    # 2. P1-4: Pass-1 Slot-1 protection NEVER overrides preferred, exact_ids, or conflicting Pass-2 correction.
    p1_top_item = mk(101, "PortRule: deploy service uses port 8080.", vec_rank=1, fts_rank=1, src="s/p1")
    p1_top_item["subject"] = "PortRule"
    p1_top_item.update(rr=0.76, base=0.80, final=0.768, _pass1=True, tokens=10)
    p2_pref = mk(102, "Preferred tail item", vec_rank=20, fts_rank=20, src="s/p2a")
    p2_pref.update(rr=0.78, base=0.40, final=0.780, _pass1=False, tokens=10)
    picked_pref, _ = c1.select_final(
        [dict(p1_top_item), dict(p2_pref)], target_k=2, best=0.78, meta={}, query="deploy port",
        cue="deploy port", purpose="active", patterns=pats, level="L0", budget=2000,
        preferred=102, successors={}, raw_vec_map=None, focus=c1.focus, literal_hit=c1.literal_hit,
        conflict_order=c1.conflict_order, conflicts=c1.conflicts,
    )
    assert picked_pref[0]["chunk_id"] == 102

    p2_exact = mk(103, "RFC-9110 exact identifier spec for HTTP", vec_rank=20, fts_rank=1, src="s/p2b")
    p2_exact["subject"] = "RFC-9110"
    p2_exact.update(rr=0.78, base=0.40, final=0.780, _pass1=False, tokens=10)
    picked_exact, _ = c1.select_final(
        [dict(p1_top_item), dict(p2_exact)], target_k=2, best=0.78, meta={}, query="RFC-9110 HTTP",
        cue="RFC-9110 HTTP", purpose="active", patterns=pats, level="L0", budget=2000,
        preferred=None, successors={}, raw_vec_map=None, focus=c1.focus, literal_hit=c1.literal_hit,
        conflict_order=c1.conflict_order, conflicts=c1.conflicts,
    )
    assert picked_exact[0]["chunk_id"] == 103

    p2_corr = mk(104, "Correction: deploy service uses port 9090.", vec_rank=20, fts_rank=20, src="s/p2c", kind="correction")
    p2_corr["subject"] = "PortRule"
    p2_corr.update(rr=0.79, base=0.40, final=0.785, _pass1=False, tokens=10)
    picked_corr, _ = c1.select_final(
        [dict(p1_top_item), dict(p2_corr)], target_k=2, best=0.79, meta={}, query="deploy port",
        cue="deploy port", purpose="active", patterns=pats, level="L0", budget=2000,
        preferred=None, successors={}, raw_vec_map=None, focus=c1.focus, literal_hit=c1.literal_hit,
        conflict_order=c1.conflict_order, conflicts=c1.conflicts,
    )
    assert picked_corr[0]["chunk_id"] == 104

    # P2-3: Single-hop offset>0 Pass-2 appends after Pass-1 so [0:offset) prefix stays deterministic and disjoint!
    q_single = "What studio did Melanie visit?"
    calls.clear()
    sh_p0, _ = c1.rerank(
        [dict(c) for c in cands_24], query=q_single, cue=q_single, purpose="active", patterns=pats,
        level="L0", reranker=_TwoPassRR(0.98, p1_top=0.76), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"studio"},
        top_k=3, budget=4000, stitch=lambda it: None, count_gray=False, offset=0,
    )
    assert calls == [16]
    calls.clear()
    sh_p1, sh_m1 = c1.rerank(
        [dict(c) for c in cands_24], query=q_single, cue=q_single, purpose="active", patterns=pats,
        level="L0", reranker=_TwoPassRR(0.98, p1_top=0.76), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"studio"},
        top_k=3, budget=4000, stitch=lambda it: None, count_gray=False, offset=3,
    )
    assert calls == [16, 8] and sh_m1["rerank_pass2_docs"] == 8
    assert set(x["chunk_id"] for x in sh_p0).isdisjoint(set(x["chunk_id"] for x in sh_p1))

    # 3. HotPath EWMA observes rerank_pass1_ms ONLY (slow Pass 2 must NOT pollute HotPath).
    worker, _, _ = _make_worker(tmp_path / "hotpath_p1")
    try:
        for i in range(1, 20):
            _rpc(worker, "memory.edit_or_create", {
                "subject": f"Act{i}",
                "text": f"Unique studio activity item {i} milestone_k_{i}",
                "kind": "episode",
                "importance": 4,
            })
        observed = []
        real_observe = worker.hot_path.observe

        def _rec_observe(ms, fb=None):
            observed.append((ms, fb))
            return real_observe(ms, fb)

        worker.hot_path.observe = _rec_observe

        class _SlowPass2RR:
            def __init__(self):
                self.n = 0

            def rerank(self, query, docs, **opts):
                self.n += 1
                if self.n == 2:
                    time.sleep(0.06)
                return {"model_used": "0.6b", "scores": [0.80] * len(docs), "margins": [3.5] * len(docs), "temp": 2.5}

        worker._reranker = _SlowPass2RR()
        worker.gpu_allowed = True
        worker.l3_lockout = False
        res = _rpc(worker, "recall.query", {
            "query": "List all studio activity items",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "k": 8,
            "budget": 4000,
        })["result"]
        assert res["rerank_pass2_docs"] > 0
        assert res["rerank_pass2_ms"] >= 45.0
        assert res["rerank_pass1_ms"] < res["rerank_ms"]
        assert len(observed) == 1
        assert observed[0][0] == pytest.approx(res["rerank_pass1_ms"])
        assert observed[0][1] is None
    finally:
        worker.close()


def test_wave1a_12_prf_actor_conflict_and_bilinear_facet_expansion(tmp_path: Path):
    import numpy as np
    from sandbox_v2 import c1_query, retrieval, retrieval_expand, retrieval_index as shadow
    from sandbox_v2.core import db as core_db, ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    # Locked 4B contract: Open-Domain stays "clue" for rerank instruct and "open_domain" for embed_mode.
    assert len(retrieval_expand._SEMANTIC_FACETS) == 12
    q_open = "Would Melanie likely enjoy outdoor wildlife photography?"
    assert c1_query.route_instruct(q_open, "active") == "clue"
    assert c1_query.route_embed_mode(q_open, "active") == "open_domain"

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        cids = {}
        with connect(db_path) as conn:
            with transaction(conn):
                rows = [
                    # 401: Caroline conflict self-report (high initial CTX sim, MUST be excluded from PRF pos_seeds & facet boost!)
                    (401, "Caroline", "Caroline: I went hiking near waterfalls in Oregon.", "normal"),
                    # 402: Melanie seed (matches actor, vector axis 1)
                    (402, "Melanie", "Melanie: I love sketching wildflowers in my notebook.", "normal"),
                    # 403: Melanie unseen behavioral memory discovered via PRF/facet D_F (0 CTX overlap!)
                    (403, "Melanie", "Melanie: I camped under redwoods and photographed mountain owls.", "normal"),
                    # 404: Caroline unseen conflict aligned with facet axis (MUST NOT get vec_facet_rank!)
                    (404, "Caroline", "Caroline: I camped in Montana and took nature photos.", "normal"),
                ]
                for mid, spk, txt, priv in rows:
                    src = f"locomo/conv_12/s0{mid - 400}/D{mid - 400}:1"
                    subj = f"{spk} (8 May, 2023) [D{mid - 400}:1]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual',?,?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, priv, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": spk}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy=priv, mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                    cids[mid] = cid
            shadow.sync_clean_fts_incremental(conn)

            # 8D orthonormal basis:
            # axis 0: Caroline distractor; axis 1: Melanie seed; axis 2: outdoor nature facet; axis 7: orthogonal zero-CTX
            vecs_ctx = {
                401: np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype="<f4"),
                402: np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype="<f4"),
                403: np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype="<f4"),  # 0 CTX overlap with query!
                404: np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype="<f4"),  # 0 CTX overlap with query!
            }
            vecs_raw = {
                401: np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4"),
                402: np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4"),
                403: np.array([0.0, 0.3, 0.9539, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4"),
                404: np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype="<f4"),
            }
            with transaction(conn):
                for mid, cid in cids.items():
                    core_db.put_vector(conn, cid, shadow.CTX, vecs_ctx[mid])
                    core_db.put_vector(conn, cid, shadow.RAW, vecs_raw[mid])
                    conn.execute("DELETE FROM vector_dirty WHERE chunk_id=?", (cid,))

        doc_calls = []

        class _FacetEmbedder:
            name = shadow.CTX
            model = "wave1a-test-facet"

            def embed(self, texts, *, kind="document", **kw):
                if kind == "document":
                    doc_calls.append(len(texts))
                    out = []
                    for t in texts:
                        if "outdoor nature" in t:
                            out.append([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        elif "arts crafts" in t:
                            out.append([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        else:
                            out.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
                    return out
                # Query vector aligns with axis 0 (Caroline trap), axis 1 (Melanie seed), and axis 2 (outdoor facet)!
                return [[0.55, 0.50, 0.6689, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in texts]

        class _FacetRR:
            def rerank(self, query, docs, **opts):
                sc = [0.86 if ("redwoods" in d or "wildflowers" in d) else 0.45 for d in docs]
                return {"model_used": "0.6b", "scores": sc, "margins": [3.5 if s > 0.8 else -0.5 for s in sc], "temp": 2.5}

        emb = _FacetEmbedder()
        with connect(db_path, read_only=True) as conn:
            # 1. purpose="auto" -> ZERO facet embedding calls!
            retrieval.recall(
                conn, q_open, purpose="auto", top_k=5, budget=1200, deadline=time.monotonic() + 5.0,
                now=now, context={"zone": "daily", "explicit": False, "mode": "auto"}, allow_private=False,
                embedder=emb, reranker=_FacetRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert doc_calls == []

            # 2. First active open_domain call -> embeds 12 facets ONCE, discovers 403 via vec_facet_rank, excludes 404!
            items1, _ = retrieval.recall(
                conn, q_open, purpose="active", top_k=5, budget=2400, deadline=time.monotonic() + 5.0,
                now=now, context={"zone": "daily", "explicit": True, "mode": "active"}, allow_private=False,
                embedder=emb, reranker=_FacetRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert doc_calls == [12]
            by_mid = {it["mem_id"]: it for it in items1}
            assert 403 in by_mid
            assert by_mid[403].get("vec_facet_rank") is not None
            assert 404 not in by_mid or by_mid[404].get("vec_facet_rank") is None

            # 3. Second active open_domain call -> hits _FACET_CACHE & _DF_CACHE (0 extra document embeds!).
            items2, _ = retrieval.recall(
                conn, q_open, purpose="active", top_k=5, budget=2400, deadline=time.monotonic() + 5.0,
                now=now, context={"zone": "daily", "explicit": True, "mode": "active"}, allow_private=False,
                embedder=emb, reranker=_FacetRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert doc_calls == [12]
            assert 403 in [it["mem_id"] for it in items2]

            # 4. P1-1: _DF_CACHE skips writable raw_mat & prevents GC id() reuse stale hits on read-only raw_mat.
            f_mat = retrieval_expand._get_facet_matrix(emb, 8, time.monotonic() + 5.0)
            assert f_mat is not None
            w_raw = np.eye(8, dtype=np.float32)[:4]
            w_ids = np.array([1, 2, 3, 4], dtype=int)
            df_w1 = retrieval_expand._get_df_matrix(w_raw, w_ids, f_mat)
            w_raw[0, :] = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
            df_w2 = retrieval_expand._get_df_matrix(w_raw, w_ids, f_mat)
            assert not np.allclose(df_w1[0], df_w2[0])

            ro_a = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
            ro_b = np.array([[0, 0, 1, 0, 0, 0, 0, 0]], dtype=np.float32)
            ro_a.flags.writeable = ro_b.flags.writeable = False
            ro_ids = np.array([1], dtype=int)
            df_a = retrieval_expand._get_df_matrix(ro_a, ro_ids, f_mat)
            df_a_hit = retrieval_expand._get_df_matrix(ro_a, ro_ids, f_mat)
            assert df_a_hit is df_a
            del ro_a
            df_b = retrieval_expand._get_df_matrix(ro_b, ro_ids, f_mat)
            assert df_b is not df_a and not np.allclose(df_a, df_b)

            # 5. P2-4: _FACET_CACHE isolates distinct mock embedder instances with model=None; actor_filter overrides query actor!
            class _NoModelEmbed:
                def __init__(self, axis):
                    self.axis = axis

                def embed(self, texts, **kw):
                    v = [0.0] * 8
                    v[self.axis] = 1.0
                    return [v for _ in texts]

            f_m1 = retrieval_expand._get_facet_matrix(_NoModelEmbed(1), 8, time.monotonic() + 5.0)
            f_m2 = retrieval_expand._get_facet_matrix(_NoModelEmbed(2), 8, time.monotonic() + 5.0)
            assert f_m1 is not None and f_m2 is not None and not np.allclose(f_m1, f_m2)

            items_af, _ = retrieval.recall(
                conn, "Would Caroline likely enjoy outdoor wildlife photography?", purpose="active",
                actor_filter="Melanie", top_k=5, budget=2400, deadline=time.monotonic() + 5.0,
                now=now, context={"zone": "daily", "explicit": True, "mode": "active"}, allow_private=False,
                embedder=emb, reranker=_FacetRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert items_af and all(it["mem_id"] in (402, 403) for it in items_af)
    finally:
        worker.close()


def test_wave1a_13_df_gated_bridge_entity_probe(tmp_path: Path):
    from sandbox_v2 import retrieval, retrieval_index as shadow
    from sandbox_v2.core import ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        with connect(db_path) as conn:
            with transaction(conn):
                rows = [
                    # Seed hit by query "collectibles": mentions rare bridge entity "Kestrel-99" + high-DF "CommonTown"
                    (501, "Seed", "Melanie: My collectibles journal links directly to Kestrel-99 and CommonTown.", "normal"),
                    # Unseen bridge target (ZERO query term overlap! Only contains "Kestrel-99")
                    (502, "BridgeHit", "At Kestrel-99 an antique brass astrolabe was acquired.", "normal"),
                    # Private bridge target (MUST NEVER leak when allow_private=False!)
                    (503, "PrivateBridge", "Private vault code for Kestrel-99 is hidden.", "private"),
                    # P1-2: ZH bridge term "景德镇" must hit 504 ("景德镇青花瓷") WITHOUT pulling single-char noise 505 ("风景如画")!
                    (504, "ZhBridgeSeed", "Melanie: 我的收藏清单记录了景德镇手作。", "normal"),
                    (505, "ZhBridgeHit", "在景德镇窑口定制了一套青花瓷茶具。", "normal"),
                    (506, "ZhSingleCharNoise", "周末去山谷看风景如画的日落。", "normal"),
                ]
                # 14 noisy chunks containing "CommonTown" so DF("CommonTown") = 15 > max_df (12) -> rejected by DF gate!
                for idx in range(510, 524):
                    rows.append((idx, f"Noise{idx}", f"Passed through CommonTown lane {idx}.", "normal"))
                for mid, subj, txt, priv in rows:
                    src = f"locomo/conv_13/s{mid:03d}/D{mid}:1"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual',?,?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, priv, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": "Melanie"}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy=priv, mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
            shadow.sync_clean_fts_incremental(conn)

        class _BridgeRR:
            def rerank(self, query, docs, **opts):
                sc = [0.88 if ("astrolabe" in d or "collectibles" in d) else 0.25 for d in docs]
                return {"model_used": "0.6b", "scores": sc, "margins": [4.0 if s > 0.8 else -2.0 for s in sc], "temp": 2.5}

        with connect(db_path, read_only=True) as conn:
            # Active multi-hop query discovers 502 via DF-gated bridge probe ("Kestrel-99"), drops CommonTown & private 503.
            items_act, _ = retrieval.recall(
                conn, "List all collectibles Melanie documented", purpose="active", top_k=6, budget=2400,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False, reranker=_BridgeRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            by_mid = {it["mem_id"]: it for it in items_act}
            assert 501 in by_mid and 502 in by_mid
            assert by_mid[502].get("bridge_rank") is not None
            assert 503 not in by_mid
            assert not any(mid >= 510 for mid in by_mid)

            # purpose="auto" NEVER runs bridge probe -> 502 not discovered!
            items_auto, _ = retrieval.recall(
                conn, "List all collectibles Melanie documented", purpose="auto", top_k=6, budget=1200,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": False, "mode": "auto"},
                allow_private=False, reranker=_BridgeRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            assert 502 not in [it["mem_id"] for it in items_auto]

            # P1-2: ZH bridge probe uses precise=True -> discovers 505 ("景德镇"), NEVER pulls single-char noise 506 ("风景")!
            class _ZhBridgeRR:
                def rerank(self, query, docs, **opts):
                    sc = [0.85 if ("青花瓷" in d or "收藏清单" in d) else 0.70 for d in docs]
                    return {"model_used": "0.6b", "scores": sc, "margins": [3.5] * len(docs), "temp": 2.5}

            items_zh, _ = retrieval.recall(
                conn, "列出所有收藏清单记录", purpose="active", top_k=6, budget=2400,
                deadline=time.monotonic() + 5.0, now=now, context={"zone": "daily", "explicit": True, "mode": "active"},
                allow_private=False, reranker=_ZhBridgeRR(), model="0.6b", level="L0", retrieval_profile="c1_live", use_prewarm=False,
            )
            zh_by_mid = {it["mem_id"]: it for it in items_zh}
            assert 504 in zh_by_mid and 505 in zh_by_mid and zh_by_mid[505].get("bridge_rank") is not None
            assert 506 not in zh_by_mid
    finally:
        worker.close()


def test_wave1a_14_split_conformal_margin_gate_and_premise_flags():
    from sandbox_v2 import c1, c1_gate
    from sandbox_v2.core import text as core_text

    assert c1_gate.AUTO_TAU_STRICT == 2.00
    assert c1_gate.AUTO_TAU_CORR == -0.75
    assert c1_gate.AUTO_VETO_MARGIN_BOOST == 1.75
    assert c1_gate.AUTO_PREMISE_MARGIN_BOOST == 1.25

    def mk(cid, text, *, heading="Note (2023-05-08)", actor=None, kind="fact", fts_rank=1):
        return {
            "chunk_id": cid, "mem_id": cid, "source": f"s/{cid}", "heading": heading,
            "heading_full": heading, "subject": heading, "text": text, "_raw_text": text, "_actor": actor,
            "privacy": "normal", "zone": "daily", "tier": "L1_active", "kind": kind, "retention_tier": "L_long",
            "write_actor": "user", "status": "live", "mtime": "2023-05-08T10:00:00Z", "observed_at": None,
            "chunk_index": 0, "chunk_total": 1, "parent_id": None, "cos": 0.8, "raw_cos": 0.8, "rr": None,
            "fts": 0.8, "recency": 0.9, "salience": 0.8, "base": 0.8, "final": 0.8, "strength": 1.0,
            "routes": ["fts"], "vec_rank": 1, "fts_rank": fts_rank, "title": 0,
        }

    class _FixedRR:
        def __init__(self, score, margin):
            self.score = score
            self.margin = margin

        def rerank(self, query, docs, **opts):
            return {"model_used": "0.6b", "scores": [self.score] * len(docs), "margins": [self.margin] * len(docs), "temp": 2.5}

    pats = core_text.window_patterns(query_terms=["coffee", "paris"])

    # 1. Calibrated two-regime margin gate:
    # normal fact at margin=1.50 (< 2.00) rejected, margin=2.625 (>= 2.00) kept;
    # correction at margin=-0.25 (>= -0.75) survives, while margin=-1.25 (< -0.75) rejected!
    p_fact_drop, _ = c1.rerank(
        [mk(1, "Prefers pour-over coffee in the morning.", kind="fact")],
        query="coffee preference", cue="coffee preference", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.64, 1.50), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"coffee"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert p_fact_drop == []

    p_fact_keep, _ = c1.rerank(
        [mk(11, "Prefers pour-over coffee in the morning.", kind="fact")],
        query="coffee preference", cue="coffee preference", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.74, 2.625), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"coffee"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_fact_keep) == 1 and p_fact_keep[0]["rr_evidence"]["premise_flags"] == []

    p_corr_keep, _ = c1.rerank(
        [mk(2, "Correction: never deploy to production without tests.", kind="correction")],
        query="deploy rule", cue="deploy rule", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.47, -0.25), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"deploy"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_corr_keep) == 1 and p_corr_keep[0]["rr_evidence"]["premise_flags"] == []

    p_corr_drop, _ = c1.rerank(
        [mk(12, "Correction: never deploy to production without tests.", kind="correction")],
        query="deploy rule", cue="deploy rule", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.37, -1.25), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"deploy"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert p_corr_drop == []

    # 2. Temporal conflict vs anchored match vs benign ZH "今天" preamble.
    c_may20 = mk(3, "Melanie: I attended a concert yesterday.", heading="Melanie (20 May, 2023)", actor="Melanie")
    p_tc_drop, _ = c1.rerank(
        [dict(c_may20)], query="What concert did Melanie attend on May 7, 2023?",
        cue="What concert did Melanie attend on May 7, 2023?", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.75, 2.80), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"concert"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert p_tc_drop == []  # req_tau = 2.00 + 1.25 = 3.25 > 2.80

    p_tc_flag, _ = c1.rerank(
        [dict(c_may20)], query="What concert did Melanie attend on May 7, 2023?",
        cue="What concert did Melanie attend on May 7, 2023?", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.82, 3.60), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"concert"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_tc_flag) == 1 and "temporal_conflict" in p_tc_flag[0]["rr_evidence"]["premise_flags"]

    c_may8 = mk(4, "Melanie: I attended a concert yesterday.", heading="Melanie (8 May, 2023)", actor="Melanie")
    p_tc_ok, _ = c1.rerank(
        [dict(c_may8)], query="What concert did Melanie attend on May 7, 2023?",
        cue="What concert did Melanie attend on May 7, 2023?", purpose="auto", patterns=pats, level="L0",
        reranker=_FixedRR(0.75, 2.75), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"concert"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_tc_ok) == 1 and p_tc_ok[0]["rr_evidence"]["premise_flags"] == []

    # Conversational ZH "今天" must NOT falsely trigger temporal_conflict!
    p_zh_today, _ = c1.rerank(
        [mk(5, "平时喜欢喝乌龙茶和茉莉花茶。", heading="饮茶偏好 (2025-01-10)")],
        query="今天突然忘了，我平时喜欢喝什么茶？", cue="我平时喜欢喝什么茶？", purpose="auto",
        patterns=pats, level="L0", reranker=_FixedRR(0.75, 2.75), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"茶"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_zh_today) == 1 and p_zh_today[0]["rr_evidence"]["premise_flags"] == []

    # 3. Strictly trimmed unmatched_proper_entity + P1-3 paired single-char quote safety.
    p_ent, _ = c1.rerank(
        [mk(6, "Melanie visited Boston during spring break.", actor="Melanie")],
        query="Did Melanie visit Yellowstone National Park?", cue="Did Melanie visit Yellowstone National Park?",
        purpose="auto", patterns=pats, level="L0", reranker=_FixedRR(0.82, 3.60), model="0.6b",
        deadline=time.monotonic() + 5.0, gate=lambda it, **kw: True, successors={}, preferred=None,
        terms={"yellowstone"}, top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_ent) == 1 and "unmatched_proper_entity" in p_ent[0]["rr_evidence"]["premise_flags"]

    assert c1_gate._extract_query_proper_entities('Compare "A" and "B" options', []) == []
    assert c1_gate._extract_query_proper_entities("看「甲」和「乙」哪个好", []) == []

    p_zh_syn, _ = c1.rerank(
        [mk(7, "周末在陶艺工坊做了手工茶杯。")],
        query="我平时陶瓷手工喜欢做什么？", cue="我平时陶瓷手工喜欢做什么？",
        purpose="auto", patterns=pats, level="L0", reranker=_FixedRR(0.75, 2.75), model="0.6b",
        deadline=time.monotonic() + 5.0, gate=lambda it, **kw: True, successors={}, preferred=None,
        terms={"陶瓷"}, top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_zh_syn) == 1 and p_zh_syn[0]["rr_evidence"]["premise_flags"] == []

    # 4. Conservative polarity_conflict + P1-3 daily EN/ZH recall/cross-clause/allergy non-false-positive checks!
    p_pol, _ = c1.rerank(
        [mk(8, "Melanie: I drink espresso coffee every morning.", actor="Melanie")],
        query="Why does Melanie never drink coffee?", cue="Why does Melanie never drink coffee?",
        purpose="auto", patterns=pats, level="L0", reranker=_FixedRR(0.80, 3.50), model="0.6b",
        deadline=time.monotonic() + 5.0, gate=lambda it, **kw: True, successors={}, preferred=None,
        terms={"coffee"}, top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_pol) == 1 and "polarity_conflict" in p_pol[0]["rr_evidence"]["premise_flags"]

    p_q_pref, _ = c1.rerank(
        [mk(9, "我不喜欢吃香菜，点菜从不加香菜。")],
        query="我喜欢吃香菜吗？", cue="我喜欢吃香菜吗？", purpose="auto",
        patterns=pats, level="L0", reranker=_FixedRR(0.75, 2.75), model="0.6b",
        deadline=time.monotonic() + 5.0, gate=lambda it, **kw: True, successors={}, preferred=None,
        terms={"香菜"}, top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_q_pref) == 1 and p_q_pref[0]["rr_evidence"]["premise_flags"] == []

    # P1-3 polarity false-positive guards:
    assert c1_gate._has_polarity_conflict("I can't remember my favorite coffee shop.", "My favorite coffee shop is Blue Bottle.") is False
    assert c1_gate._has_polarity_conflict("不要忘记明天的咖啡聚会", "明天下午三点咖啡聚会") is False
    assert c1_gate._has_polarity_conflict("I don't mind waiting, I love coffee.", "Drinks coffee every day.") is False
    assert c1_gate._has_polarity_conflict("我不喜欢下雨，但每天喝咖啡", "每天早上喝手冲咖啡") is False
    assert c1_gate._has_polarity_conflict("I never eat peanuts.", "Severe peanut allergy recorded.") is False
    assert c1_gate._has_polarity_conflict("我从不吃花生", "对花生过敏，平时忌口") is False

    # 5. Zero impact on purpose="active": premise_flags omitted on active.
    p_act, _ = c1.rerank(
        [dict(c_may20)], query="What concert did Melanie attend on May 7, 2023?",
        cue="What concert did Melanie attend on May 7, 2023?", purpose="active", patterns=pats, level="L0",
        reranker=_FixedRR(0.55, 0.50), model="0.6b", deadline=time.monotonic() + 5.0,
        gate=lambda it, **kw: True, successors={}, preferred=None, terms={"concert"},
        top_k=3, budget=1200, stitch=lambda it: None, count_gray=False,
    )
    assert len(p_act) == 1 and "premise_flags" not in p_act[0]["rr_evidence"]


def test_wave1a_15_active_actor_filter_and_offset_pagination(tmp_path: Path):
    from sandbox_v2 import dynamics_engine as dynamics, retrieval_index as shadow
    from sandbox_v2.core import ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    worker, db_path, _ = _make_worker(tmp_path)
    try:
        now = time.time()
        ts = iso_time(now)
        with connect(db_path) as conn:
            with transaction(conn):
                items_spec = [
                    (601, "Melanie", "Melanie: Outdoor camp trip alpha with watercolor kit."),
                    (602, "Melanie", "Melanie: Outdoor camp trip beta with ceramic mug."),
                    (603, "Melanie", "Melanie: Outdoor camp trip gamma with cedar lantern."),
                    (604, "Melanie", "Melanie: Outdoor camp trip delta with brass compass."),
                    (605, "Melanie", "Melanie: Outdoor camp trip epsilon with wool blanket."),
                    (606, "Caroline", "Caroline: Melanie led the outdoor camp trip zeta beautifully."),
                    (607, "Caroline", "Caroline: Hey Melanie, I went on outdoor camp trip eta alone."),
                    (608, "Caroline", "Caroline: I packed outdoor camp trip theta gear yesterday."),
                ]
                for mid, spk, txt in items_spec:
                    src = f"locomo/conv_15/s{mid - 600:02d}/D{mid - 600}:1"
                    subj = f"{spk} (2023-05-{mid - 600:02d}) [D{mid - 600}:1]"
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": spk}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy="normal", mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
                dynamics.archive_row(
                    conn, source_ref="archive/camp/1", subject="OldCamp",
                    body="Archived outdoor camp trip notebook.", privacy="normal", zone="daily",
                    now=now - 86400 * 60, mem_id=None, half_life=14.0,
                )
            shadow.sync_clean_fts_incremental(conn)

        class _OrderRR:
            def rerank(self, query, docs, **opts):
                order = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
                scores = []
                for d in docs:
                    idx = next((i for i, tok in enumerate(order) if tok in d), 7)
                    scores.append(round(0.90 - 0.04 * idx, 3))
                return {"model_used": "0.6b", "scores": scores, "margins": [3.5] * len(docs), "temp": 2.5}

        worker._reranker = _OrderRR()
        worker.gpu_allowed = True
        worker.l3_lockout = False

        # 1. actor_filter="Melanie" keeps match_speaker (601..605) & match_3p_mention (606), excludes Caroline self-reports (607, 608), suppresses cold_matches!
        af_res = _rpc(worker, "recall.query", {
            "query": "List all outdoor camp trips",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "actor_filter": "Melanie",
            "k": 8,
            "budget": 4000,
        })["result"]
        af_mids = [it["mem_id"] for it in af_res["items"]]
        assert set(af_mids) == {601, 602, 603, 604, 605, 606}
        assert 607 not in af_mids and 608 not in af_mids
        assert af_res["cold_matches"] == []
        assert "has_more" not in af_res and "next_offset" not in af_res

        # 2. Pagination (k=3) across Page 0 -> Page 1 -> past end, disjoint items, cold_matches suppressed on offset > 0.
        p0 = _rpc(worker, "recall.query", {
            "query": "List all outdoor camp trips",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "actor_filter": "Melanie",
            "k": 3,
            "offset": 0,
            "budget": 4000,
        })["result"]
        assert len(p0["items"]) == 3
        assert p0["has_more"] is True and p0["next_offset"] == 3

        p1 = _rpc(worker, "recall.query", {
            "query": "List all outdoor camp trips",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "actor_filter": "Melanie",
            "k": 3,
            "offset": p0["next_offset"],
            "budget": 4000,
        })["result"]
        assert len(p1["items"]) == 3
        assert p1["has_more"] is False and p1["next_offset"] is None
        assert p1["cold_matches"] == []
        p0_ids = [it["mem_id"] for it in p0["items"]]
        p1_ids = [it["mem_id"] for it in p1["items"]]
        assert set(p0_ids).isdisjoint(set(p1_ids))
        assert set(p0_ids) | set(p1_ids) == {601, 602, 603, 604, 605, 606}

        # Past-the-end offset returns empty page cleanly.
        p_end = _rpc(worker, "recall.query", {
            "query": "List all outdoor camp trips",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "actor_filter": "Melanie",
            "k": 3,
            "offset": 12,
            "budget": 4000,
        })["result"]
        assert p_end["items"] == []
        assert p_end["has_more"] is False and p_end["next_offset"] is None

        # 3. Unfiltered offset=0 preserves cold_matches; purpose="auto" ignores actor_filter & offset.
        unfiltered = _rpc(worker, "recall.query", {
            "query": "outdoor camp trip",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "k": 3,
            "budget": 4000,
        })["result"]
        assert len(unfiltered["cold_matches"]) >= 1

        auto_res = _rpc(worker, "recall.query", {
            "query": "outdoor camp trip",
            "purpose": "auto",
            "mode": "local",
            "retrieval_profile": "c1_live",
            "actor_filter": "sk-live1234567890abcdef",
            "offset": 999,
            "k": 3,
            "budget": 1200,
        })["result"]
        assert "has_more" not in auto_res and "next_offset" not in auto_res

        # 4. Invalid active actor_filter / offset rejected via JSON-RPC error.
        assert "error" in _rpc(worker, "recall.query", {
            "query": "outdoor camp trip", "purpose": "active", "offset": 25,
        })
        assert "error" in _rpc(worker, "recall.query", {
            "query": "outdoor camp trip", "purpose": "active", "offset": -1,
        })
        assert "error" in _rpc(worker, "recall.query", {
            "query": "outdoor camp trip", "purpose": "active", "actor_filter": "A" * 49,
        })
        assert "error" in _rpc(worker, "recall.query", {
            "query": "outdoor camp trip", "purpose": "active", "actor_filter": "sk-live1234567890abcdef",
        })

        # 5. P1-5: Tight budget skipping items on offset>0 never loops or duplicates; offset=24 never contradicts; v2_safe k=12 aligns to 8!
        from sandbox_v2 import c1
        keep_30 = [
            {
                "chunk_id": i, "mem_id": i, "source": f"p15/s{i:02d}/D{i}:1",
                "heading": f"H{i} (2023-06-{(i % 28) + 1:02d})",
                "heading_full": f"H{i} (2023-06-{(i % 28) + 1:02d})",
                "subject": f"H{i}",
                "text": f"Distinct item_{i} token_seq_{i} " + ("detail " * (30 if i == 4 else 4)),
                "tokens": 120 if i == 4 else 20,
                "rr": 0.90 - 0.01 * i, "final": 0.90 - 0.01 * i, "base": 0.7,
                "retention_tier": "L_long", "kind": "episode",
            }
            for i in range(1, 31)
        ]
        pats_15 = core_text.window_patterns(query_terms=["distinct", "item"])
        # Budget=60 skips #4 (idx 3, 70 tok) and #6 (idx 5, 50 tok) while keeping #5 (idx 4, 15 tok);
        # naive offset+len(page)=4 would duplicate #5; real cursor next_pos=5 advances cleanly to #6!
        keep_skip = [dict(x) for x in keep_30[:10]]
        for idx in (0, 1, 2, 6, 7):
            keep_skip[idx]["tokens"] = 10
        keep_skip[3]["literal_track"] = True
        keep_skip[3]["tokens"] = 70
        keep_skip[4]["tokens"] = 15
        keep_skip[5]["literal_track"] = True
        keep_skip[5]["tokens"] = 50
        m_skip = {}
        pg_skip, m_skip = c1.select_final(
            keep_skip, target_k=3, best=0.89, meta=m_skip, query='"EXACT_UNMATCHED_TAG" item',
            cue="item", purpose="active", patterns=pats_15, level="L0", budget=60,
            preferred=None, successors={}, raw_vec_map=None, focus=c1.focus, literal_hit=c1.literal_hit,
            conflict_order=c1.conflict_order, conflicts=c1.conflicts, offset=3,
        )
        assert [x["chunk_id"] for x in pg_skip] == [5]
        assert m_skip["has_more"] is True and m_skip["next_offset"] == 5

        # All items in slice skipped (idx 2 & 3 exceed page budget=50 under sel_budget=150) -> cursor advances to offset+len(slice)=4!
        keep_all_skip = [dict(x) for x in keep_30[:6]]
        for idx in (0, 1, 4, 5):
            keep_all_skip[idx]["tokens"] = 5
        for idx in (2, 3):
            keep_all_skip[idx]["tokens"] = 55
            keep_all_skip[idx]["literal_track"] = True
        m_all = {}
        pg_all, m_all = c1.select_final(
            keep_all_skip, target_k=2, best=0.89, meta=m_all, query='"EXACT_UNMATCHED_TAG" item',
            cue="item", purpose="active", patterns=pats_15, level="L0", budget=50,
            preferred=None, successors={}, raw_vec_map=None, focus=c1.focus, literal_hit=c1.literal_hit,
            conflict_order=c1.conflict_order, conflicts=c1.conflicts, offset=2,
        )
        assert pg_all == [] and m_all["has_more"] is True and m_all["next_offset"] == 4

        # offset=24 with 30 items -> next_pos=27 > 24 -> MUST emit has_more=False, next_offset=None (no contradiction!).
        m_24 = {}
        pg_24, m_24 = c1.select_final(
            [dict(x) for x in keep_30], target_k=3, best=0.89, meta=m_24, query="List all distinct items",
            cue="distinct items", purpose="active", patterns=pats_15, level="L0", budget=4000,
            preferred=None, successors={}, raw_vec_map=None, focus=c1.focus, literal_hit=c1.literal_hit,
            conflict_order=c1.conflict_order, conflicts=c1.conflicts, offset=24,
        )
        assert len(pg_24) == 3
        assert m_24["has_more"] is False and m_24["next_offset"] is None

        # v2_safe with k=12 on active aligns top_k to min(k, 8) == 8 so next_offset == len(items) == 8!
        with connect(db_path) as conn:
            with transaction(conn):
                for mid in range(620, 625):
                    src = f"locomo/conv_15/s{mid - 600:02d}/D{mid - 600}:1"
                    subj = f"Melanie (2023-06-{mid - 610:02d})"
                    txt = f"Melanie: Outdoor camp trip extra_{mid} backpack."
                    conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (mid, "episode", subj, txt, txt, 4, src, ts, ts, core_text.sha1_text(txt),
                         json.dumps({"actor": "Melanie"}), ts),
                    )
                    cid = ingest.insert_chunk(conn, source=src, heading=subj, text=txt, mtime=ts, privacy="normal", mem_id=mid)
                    conn.execute("UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?", (cid,))
                    conn.execute("INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                                 (mid, RETENTION["L_long"][0], now))
            shadow.sync_clean_fts_incremental(conn)
        safe_res = _rpc(worker, "recall.query", {
            "query": "outdoor camp trip",
            "purpose": "active",
            "mode": "local",
            "retrieval_profile": "v2_safe",
            "k": 12,
            "budget": 4000,
        })["result"]
        assert len(safe_res["items"]) == 8
        assert safe_res["has_more"] is True and safe_res["next_offset"] == 8
    finally:
        worker.close()


def test_v020_migration_auto_backup_forgetting_wal_and_index_health(tmp_path: Path, monkeypatch):
    import hashlib
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    from sandbox_v2 import forgetting, model_supervisor as ms, retrieval_index as shadow
    from sandbox_v2.migrations import index as mig
    from sandbox_v2.sandbox_guard import connect

    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)

    # 1. B1: Fresh & already-v4 DBs do NOT create .bak files; older-version & legacy DBs auto-create .vN.bak.
    fresh_db = tmp_path / "fresh_mig.sqlite"
    with closing(sqlite3.connect(str(fresh_db))) as conn:
        res_fresh = mig.ensure_schema(conn)
        assert res_fresh["ok"] is True and "backup_path" not in res_fresh
    assert list(tmp_path.glob("fresh_mig.sqlite*.bak*")) == []

    with closing(sqlite3.connect(str(fresh_db))) as conn:
        res_v4 = mig.ensure_schema(conn)
        assert res_v4["ok"] is True and "backup_path" not in res_v4
    assert list(tmp_path.glob("fresh_mig.sqlite*.bak*")) == []

    # Simulate an older v3 file-backed DB by rolling back user_version to 3.
    v3_db = tmp_path / "upgrade_v3.sqlite"
    with closing(sqlite3.connect(str(v3_db))) as conn:
        mig.ensure_schema(conn)
        conn.execute("PRAGMA main.user_version = 3")
        conn.commit()
    with closing(sqlite3.connect(str(v3_db))) as conn:
        res_up = mig.ensure_schema(conn)
        assert res_up["ok"] is True
        bak_path = Path(res_up["backup_path"])
        assert bak_path.is_file() and bak_path.name == "upgrade_v3.sqlite.v3.bak"
        assert conn.execute("PRAGMA main.user_version").fetchone()[0] == 4
    with closing(sqlite3.connect(str(bak_path))) as bak_conn:
        assert bak_conn.execute("PRAGMA main.user_version").fetchone()[0] == 3

    # Simulate legacy unbranded semantic-v5 DB (application_id=0, user_version=0).
    legacy_db = tmp_path / "legacy_v0.sqlite"
    with closing(sqlite3.connect(str(legacy_db))) as conn:
        mig.ensure_schema(conn)
        conn.execute("PRAGMA main.application_id = 0")
        conn.execute("PRAGMA main.user_version = 0")
        conn.commit()
    with closing(sqlite3.connect(str(legacy_db))) as conn:
        res_leg = mig.ensure_schema(conn)
        assert res_leg["ok"] is True
        leg_bak = Path(res_leg["backup_path"])
        assert leg_bak.is_file() and leg_bak.name == "legacy_v0.sqlite.v0.bak"
        assert conn.execute("PRAGMA main.application_id").fetchone()[0] == mig.APPLICATION_ID
        assert conn.execute("PRAGMA main.user_version").fetchone()[0] == 4

    # 2. B2: cascade_forget runs immediate WAL checkpoint(TRUNCATE) even with autocheckpoint=0.
    worker, db_path, _ = _make_worker(tmp_path / "forget_wal")
    try:
        created = _rpc(
            worker, "memory.edit_or_create",
            {"subject": "WalCheck", "text": "Temporary note to confirm post-forget WAL truncate.", "kind": "fact"},
        )["result"]
        mid = int(created["id"])
        worker.close()
        wal_path = Path(str(db_path) + "-wal")
        with closing(connect(db_path)) as conn:
            conn.execute("PRAGMA wal_autocheckpoint = 0")
            conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('wal_probe', '1')")
            conn.commit()
            assert wal_path.exists() and wal_path.stat().st_size > 0
            res_f = forgetting.cascade_forget(conn, mem_id=mid)
            assert res_f["ok"] is True
            assert (not wal_path.exists()) or wal_path.stat().st_size == 0
    finally:
        worker.close()

    # 3. B3: embed_model_sig persistence, mismatch detection, and worker retrieval_health index degradation.
    def _make_model_root(root: Path, gguf_bytes: bytes) -> tuple[Path, str]:
        files = {}
        for rel in sorted(ms.REQUIRED):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            data = gguf_bytes if rel == ms.GGUF else f"asset:{rel}".encode()
            p.write_bytes(data)
            files[rel] = hashlib.sha256(data).hexdigest()
        (root / ms.MANIFEST).write_text(json.dumps({"files": files}), encoding="utf-8")
        return root, files[ms.GGUF]

    model_a, sig_a = _make_model_root(tmp_path / "models_a", b"gguf-model-v1")
    model_b, sig_b = _make_model_root(tmp_path / "models_b", b"gguf-model-v2")
    assert shadow.expected_embed_model_sig(model_a) == sig_a
    assert shadow.expected_embed_model_sig(model_b) == sig_b

    class _StubEmbedder:
        name = shadow.CTX
        def embed(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    w2, db2, _ = _make_worker(tmp_path / "idx_health")
    try:
        _rpc(w2, "memory.edit_or_create", {"subject": "IdxSig", "text": "Embedding signature guard test note.", "kind": "fact"})

        # Configured L0 supervisor with eligible chunks but no vectors -> vectors_not_ready.
        sup = SimpleNamespace(ready=lambda _k: True, close=lambda: None, model_asset_root=model_a)
        monkeypatch.setattr(w2, "supervisor", sup)
        monkeypatch.setattr(w2, "model_asset_root", model_a)
        monkeypatch.setattr(w2, "_local_models_snapshot", lambda: {
            "embed": {"status": "ready", "error": None}, "reranker": {"status": "ready", "error": None},
        })
        rh_no_vec = _rpc(w2, "health.status")["result"]["retrieval_health"]
        assert rh_no_vec["vectors_ready"] is False
        assert rh_no_vec["degraded"] is True and rh_no_vec["reason"] == "vectors_not_ready"

        # Populate vectors with model_a signature -> ready and non-degraded!
        with closing(connect(db2)) as conn:
            written = shadow.sync_vectors_incremental(conn, _StubEmbedder(), model_sig=sig_a)
            assert written
            assert shadow.read_embed_model_sig(conn) == sig_a
            assert shadow.inspect_index_health(conn)["modelSigMismatch"] is False
            assert shadow.inspect_index_health(conn, expected_model_sig=sig_a)["ready"] is True
            bad_h = shadow.inspect_index_health(conn, expected_model_sig=sig_b)
            assert bad_h["storedModelSig"] == sig_a and bad_h["modelSigMismatch"] is True and bad_h["ready"] is False

        rh_ok = _rpc(w2, "health.status")["result"]["retrieval_health"]
        assert rh_ok["vectors_ready"] is True and rh_ok["model_sig_mismatch"] is False
        assert rh_ok["degraded"] is False and rh_ok["reason"] is None

        # Switch worker model root to model_b -> model_sig_mismatch flagged!
        monkeypatch.setattr(w2, "model_asset_root", model_b)
        sup.model_asset_root = model_b
        rh_mm = _rpc(w2, "health.status")["result"]["retrieval_health"]
        assert rh_mm["model_sig_mismatch"] is True
        assert rh_mm["degraded"] is True and rh_mm["reason"] == "model_sig_mismatch"

        # Full rebuild with sig_b updates stored embed_model_sig and restores clean health.
        with closing(connect(db2)) as conn:
            shadow.rebuild_all_shadow_indexes(conn, _StubEmbedder(), model_sig=sig_b)
            assert shadow.read_embed_model_sig(conn) == sig_b
        rh_rebuilt = _rpc(w2, "health.status")["result"]["retrieval_health"]
        assert rh_rebuilt["model_sig_mismatch"] is False and rh_rebuilt["vectors_ready"] is True and not rh_rebuilt["degraded"]

        # Dirty FTS row (written via raw sqlite3 connection bypassing ShadowConnection) -> dirty_fts degradation flagged!
        with closing(sqlite3.connect(str(db2))) as conn:
            cid = conn.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0]
            conn.execute("INSERT OR REPLACE INTO cfts_dirty VALUES(?, 'test', unixepoch())", (cid,))
            conn.commit()
        rh_dirty = _rpc(w2, "health.status")["result"]["retrieval_health"]
        assert rh_dirty["dirty_fts"] >= 1
        assert rh_dirty["degraded"] is True and rh_dirty["reason"] == "dirty_fts"
    finally:
        w2.close()


def test_v020_round1_fixes_env_sig_backfill_exclusions_and_query_only_mig(tmp_path: Path, monkeypatch):
    import hashlib
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    from sandbox_v2 import model_supervisor as ms, retrieval_index as shadow, worker_v2
    from sandbox_v2.core import db as core_db
    from sandbox_v2.migrations import index as mig
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)

    def _make_model_root(root: Path, gguf_bytes: bytes) -> tuple[Path, str]:
        files = {}
        for rel in sorted(ms.REQUIRED):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            data = gguf_bytes if rel == ms.GGUF else f"asset:{rel}".encode()
            p.write_bytes(data)
            files[rel] = hashlib.sha256(data).hexdigest()
        (root / ms.MANIFEST).write_text(json.dumps({"files": files}), encoding="utf-8")
        return root, files[ms.GGUF]

    model_a, sig_a = _make_model_root(tmp_path / "env_models_a", b"env-gguf-v1")
    model_b, sig_b = _make_model_root(tmp_path / "env_models_b", b"env-gguf-v2")

    class _EnvEmbedder:
        name = shadow.CTX
        supervisor = SimpleNamespace(ready=lambda _k: True, model_asset_root=None, close=lambda: None)
        def embed(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    # 1. P1-1: DSH_MEM_MODEL_ROOT alone (with model_asset_root=None) persists embed_model_sig and flags drift.
    monkeypatch.setenv("DSH_MEM_MODEL_ROOT", str(model_a))
    w_env, db_env, _ = _make_worker(tmp_path / "env_sig_worker")
    try:
        assert w_env.model_asset_root is None
        _rpc(w_env, "memory.edit_or_create", {"subject": "EnvSig", "text": "Model signature via DSH_MEM_MODEL_ROOT.", "kind": "fact"})
        sup = SimpleNamespace(ready=lambda _k: True, model_asset_root=None, close=lambda: None)
        monkeypatch.setattr(w_env, "supervisor", sup)
        monkeypatch.setattr(w_env, "_local_models_snapshot", lambda: {
            "embed": {"status": "ready", "error": None}, "reranker": {"status": "ready", "error": None},
        })
        assert w_env._expected_model_sig() == sig_a
        assert shadow._embedder_model_sig(_EnvEmbedder()) == sig_a
        with closing(connect(db_env)) as conn:
            written = shadow.sync_vectors_incremental(conn, _EnvEmbedder())
            assert written and shadow.read_embed_model_sig(conn) == sig_a
        rh_ok = _rpc(w_env, "health.status")["result"]["retrieval_health"]
        assert rh_ok["vectors_ready"] is True and rh_ok["model_sig_mismatch"] is False and not rh_ok["degraded"]

        monkeypatch.setenv("DSH_MEM_MODEL_ROOT", str(model_b))
        assert w_env._expected_model_sig() == sig_b
        rh_drift = _rpc(w_env, "health.status")["result"]["retrieval_health"]
        assert rh_drift["model_sig_mismatch"] is True
        assert rh_drift["degraded"] is True and rh_drift["reason"] == "model_sig_mismatch"

        # With DSH_MEM_MODEL_ROOT set, supervisor=None (pure CPU/L3 worker & stub embedder) must ignore env and return None.
        class _StubEmbedderNoSup:
            name = shadow.CTX
            def embed(self, texts):
                return [[1.0] + [0.0] * 1023 for _ in texts]

        assert shadow._embedder_model_sig(_StubEmbedderNoSup()) is None
        monkeypatch.setattr(w_env, "supervisor", None)
        assert w_env._expected_model_sig() is None
        rh_l3_env = _rpc(w_env, "health.status")["result"]["retrieval_health"]
        assert rh_l3_env["model_sig_mismatch"] is False
        assert rh_l3_env["degraded"] is False and rh_l3_env["reason"] == "models_unconfigured"

        # Default discovery fallback when supervisor exists and both model_asset_root and env are unset.
        monkeypatch.setattr(w_env, "supervisor", sup)
        monkeypatch.delenv("DSH_MEM_MODEL_ROOT", raising=False)
        called_default = []
        real_expected = shadow.expected_embed_model_sig
        def _spy_expected(root=None, *, allow_default=False):
            called_default.append((root, allow_default))
            return sig_a if allow_default else real_expected(root, allow_default=allow_default)
        monkeypatch.setattr(worker_v2, "expected_embed_model_sig", _spy_expected)
        assert w_env._expected_model_sig() == sig_a
        assert called_default == [(None, True)]
        monkeypatch.setattr(worker_v2, "expected_embed_model_sig", real_expected)
        monkeypatch.setattr(w_env, "supervisor", None)
        assert w_env._expected_model_sig() is None
    finally:
        w_env.close()

    # 2. P1-2: _backfill_local checks at most once (no per-second connect/lock loop) and never stamps non-shadow vectors.
    monkeypatch.setenv("DSH_MEM_MODEL_ROOT", str(model_a))
    w_bf, db_bf, _ = _make_worker(tmp_path / "bf_non_shadow")
    try:
        _rpc(w_bf, "memory.edit_or_create", {"subject": "LegacyVec", "text": "Chunk with legacy local-0.6b vector only.", "kind": "fact"})
        with closing(connect(db_bf)) as conn:
            cid = conn.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0]
            with transaction(conn):
                core_db.put_vector(conn, cid, "local-0.6b", [1.0] + [0.0] * 1023)
                conn.execute("DELETE FROM vector_dirty")
        sup_ready = SimpleNamespace(ready=lambda _k: True, model_asset_root=None, close=lambda: None)
        monkeypatch.setattr(w_bf, "supervisor", sup_ready)
        monkeypatch.setattr(worker_v2._background, "_backfill_local", lambda _f, _s: None)
        connect_calls = 0
        real_connect = worker_v2.connect
        def _counting_connect(*a, **kw):
            nonlocal connect_calls
            connect_calls += 1
            return real_connect(*a, **kw)
        monkeypatch.setattr(worker_v2, "connect", _counting_connect)

        # First call inspects DB once, sees only non-shadow vector -> must NOT stamp embed_model_sig.
        w_bf._backfill_local()
        assert connect_calls == 1 and w_bf._embed_sig_checked is True
        with closing(real_connect(db_bf, read_only=True)) as conn:
            assert shadow.read_embed_model_sig(conn) is None

        # Subsequent ticks must perform ZERO connect/lock operations.
        for _ in range(5):
            w_bf._backfill_local()
        assert connect_calls == 1

        # Existing v0.1.x DB with shadow vectors but pending vector_dirty -> defer _embed_sig_checked until dirty drains.
        w_bf._embed_sig_checked = False
        with closing(real_connect(db_bf)) as conn:
            with transaction(conn):
                core_db.put_vector(conn, cid, shadow.CTX, [1.0] + [0.0] * 1023)
                conn.execute("INSERT OR REPLACE INTO vector_dirty(chunk_id,backend,reason,updated_at) VALUES(?,?,'test',unixepoch())", (cid, shadow.CTX))
        w_bf._backfill_local()
        assert connect_calls == 2 and w_bf._embed_sig_checked is False
        with closing(real_connect(db_bf, read_only=True)) as conn:
            assert shadow.read_embed_model_sig(conn) is None

        # Once vector_dirty drains, next tick stamps once and locks _embed_sig_checked = True.
        with closing(real_connect(db_bf)) as conn:
            with transaction(conn):
                conn.execute("DELETE FROM vector_dirty")
        w_bf._backfill_local()
        assert connect_calls == 3 and w_bf._embed_sig_checked is True
        with closing(real_connect(db_bf, read_only=True)) as conn:
            assert shadow.read_embed_model_sig(conn) == sig_a
        w_bf._backfill_local()
        assert connect_calls == 3
    finally:
        w_bf.close()

    # 3. P2-1 (worker): all chunks excluded by vector_exclusions (expectedVectors == 0) must not flag vectors_not_ready.
    w_ex, db_ex, _ = _make_worker(tmp_path / "all_excluded")
    try:
        _rpc(w_ex, "memory.edit_or_create", {"subject": "ExcludedOnly", "text": "Chunk excluded from vectors.", "kind": "fact"})
        with closing(connect(db_ex)) as conn:
            cid = conn.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0]
            with transaction(conn):
                conn.execute("INSERT OR REPLACE INTO vector_exclusions(chunk_id, reason, updated_at) VALUES(?, 'credential', '2026-12-25')", (cid,))
        sup = SimpleNamespace(ready=lambda _k: True, model_asset_root=model_a, close=lambda: None)
        monkeypatch.setattr(w_ex, "supervisor", sup)
        monkeypatch.setattr(w_ex, "model_asset_root", model_a)
        monkeypatch.setattr(w_ex, "_local_models_snapshot", lambda: {
            "embed": {"status": "ready", "error": None}, "reranker": {"status": "ready", "error": None},
        })
        rh_ex = _rpc(w_ex, "health.status")["result"]["retrieval_health"]
        assert rh_ex["degraded"] is False and rh_ex["reason"] is None

        # P2-2: dirty_fts == 0 but eligible_chunks > 0 and clean_fts_ready is False -> index_not_ready & degraded=True.
        with closing(sqlite3.connect(str(db_ex))) as raw_conn:
            raw_conn.execute("DELETE FROM clean_fts")
            raw_conn.commit()
        rh_not_ready = _rpc(w_ex, "health.status")["result"]["retrieval_health"]
        assert rh_not_ready["dirty_fts"] == 0
        assert rh_not_ready["degraded"] is True and rh_not_ready["reason"] == "index_not_ready"
        monkeypatch.setattr(w_ex, "supervisor", None)
        rh_l3_not_ready = _rpc(w_ex, "health.status")["result"]["retrieval_health"]
        assert rh_l3_not_ready["dirty_fts"] == 0
        assert rh_l3_not_ready["degraded"] is True and rh_l3_not_ready["reason"] == "index_not_ready"
    finally:
        w_ex.close()

    # 4. P2-5: migrations/index.py _prepare checks PRAGMA query_only so read-only conn never triggers VACUUM INTO .bak.
    v3_ro = tmp_path / "query_only_v3.sqlite"
    with closing(sqlite3.connect(str(v3_ro))) as conn:
        mig.ensure_schema(conn)
        conn.execute("PRAGMA main.user_version = 3")
        conn.commit()
    with closing(sqlite3.connect(str(v3_ro))) as ro_conn:
        ro_conn.execute("PRAGMA query_only = ON")
        res_ro = mig._prepare(ro_conn, {**mig.SPEC, "read_only": False})
        assert res_ro["ok"] is True and res_ro["read_only"] is True and res_ro["needs_migration"] is True
        assert "backup_path" not in res_ro
    assert list(tmp_path.glob("query_only_v3.sqlite*.bak*")) == []



