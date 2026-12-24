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
    from sandbox_v2 import c1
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

    # 2. #06-active dynamic ceiling (up to 5 on multi-signal active, capped at 3 on auto / single-hop, capped at 2 on L2/L3)
    multi_cands = [
        make_cand(10, "Activity one: pottery class in January", source="locomo/c0/s01/D1:1", heading="M (1 Jan, 2023)", vec_rank=1, fts_rank=1),
        make_cand(11, "Activity two: mountain biking in February", source="locomo/c0/s02/D2:1", heading="M (5 Feb, 2023)", vec_rank=2, fts_rank=2),
        make_cand(12, "Activity three: ocean kayaking in March", source="locomo/c0/s03/D3:1", heading="M (9 Mar, 2023)", vec_rank=3, fts_rank=3),
        make_cand(13, "Activity four: jazz piano recital in April", source="locomo/c0/s04/D4:1", heading="M (14 Apr, 2023)", vec_rank=4, fts_rank=4),
        make_cand(14, "Activity five: botanical painting in May", source="locomo/c0/s05/D5:1", heading="M (20 May, 2023)", vec_rank=5, fts_rank=5),
        make_cand(15, "Activity six: archery lessons in June", source="locomo/c0/s06/D6:1", heading="M (25 Jun, 2023)", vec_rank=6, fts_rank=6),
    ]
    rr_multi = _FixedReranker({
        "pottery": 0.90,
        "biking": 0.85,
        "kayaking": 0.80,
        "piano": 0.72,
        "botanical": 0.68,
        "archery": 0.62,
    })
    multi_q = "List all activities done across the months"
    picked_active5, _ = c1.rerank(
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
        top_k=6,
        budget=4000,
        stitch=lambda item: None,
        count_gray=False,
    )
    assert len(picked_active5) == 5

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
    from sandbox_v2 import c1, retrieval, retrieval_index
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
    from sandbox_v2 import c1, model_supervisor as ms, retrieval, retrieval_index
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
