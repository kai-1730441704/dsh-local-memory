"""Offline unit tests for v0.2.0 Track B Ops CLIs (setup-models, doctor, backup-restore)."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import types
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = REPO_ROOT / "runtime"
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_worker_db(tmp_path: Path) -> tuple[Path, Path]:
    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    from sandbox_v2.worker_v2 import WorkerV2

    db_path = tmp_path / "mem_v2.sqlite"
    hot_dir = tmp_path / "runtime"
    hot_dir.mkdir(parents=True, exist_ok=True)
    worker = WorkerV2(
        db_path, hot_dir=hot_dir, background=False, prewarm=False,
        embedder=None, reranker=None, retrieval_profile="c1_live",
        cloud_llm_enabled=False, route_status="disabled",
    )
    try:
        resp = worker._dispatch_one({
            "jsonrpc": "2.0", "id": 1, "method": "memory.edit_or_create",
            "params": {"subject": "OpsCLI", "text": "Workspace uses Python 3.13 and SQLite WAL.", "kind": "fact", "importance": 4},
        })
        assert resp and "result" in resp
    finally:
        worker.close()
    return db_path, hot_dir


def _build_valid_model_root(root: Path, setup_mod) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / setup_mod.GGUF_NAME).write_bytes(b"gguf-placeholder")
    llama = root / setup_mod.LLAMA_DIR
    if os.name == "nt":
        (llama / "cuda_v12").mkdir(parents=True, exist_ok=True)
        for rel in ("llama-server.exe", "libllama.dll", "ggml.dll", "cuda_v12/ggml-cuda.dll"):
            (llama / rel).write_bytes(f"bin:{rel}".encode())
    else:
        llama.mkdir(parents=True, exist_ok=True)
        (llama / "llama-server").write_bytes(b"elf-placeholder")
    rerank = root / setup_mod.RERANK_DIR
    rerank.mkdir(parents=True, exist_ok=True)
    for fname in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
        (rerank / fname).write_bytes(b"{}")
    setup_mod.generate_manifest(root)
    return root


# ---------------------------------------------------------------------------
# 1. scripts/setup-models.py
# ---------------------------------------------------------------------------

def test_setup_models_dry_run_and_hf_mirror_validation(tmp_path: Path, capsys):
    mod = _load_script("setup-models")
    target = tmp_path / "models_plan"
    rc = mod.main([
        "--model-root", str(target), "--download-all",
        "--hf-mirror", "https://hf-mirror.example.com/",
        "--llama-tag", "b5400", "--dry-run",
    ])
    assert rc == 0
    assert not target.exists()
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["hf_endpoint"] == "https://hf-mirror.example.com"
    assert [a["step"] for a in plan["actions"]] == [
        "download_reranker", "download_embed", "download_llama", "generate_manifest", "verify"
    ]
    assert plan["actions"][2]["api_url"].endswith("/tags/b5400")

    for bad_mirror in (
        "http://insecure.example.com",
        "file:///etc/passwd",
        "https://user:pass@mirror.example.com",
        "https://mirror.example.com?foo=bar",
        "https://mirror.example.com/bad space",
    ):
        assert mod.main(["--model-root", str(target), "--hf-mirror", bad_mirror, "--dry-run"]) == 2
        capsys.readouterr()

    assert mod.main(["--model-root", str(target), "--llama-tag", "../bad", "--dry-run"]) == 2
    capsys.readouterr()


def test_setup_models_mocked_download_all_and_windows_cuda_layout(tmp_path: Path, monkeypatch):
    mod = _load_script("setup-models")
    root = tmp_path / "models"
    hf_cache = tmp_path / "hf_cache"
    hf_cache.mkdir()
    fake_gguf = hf_cache / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    fake_gguf.write_bytes(b"mock-q8-gguf-data")

    seen_env = {}
    fake_hf = types.SimpleNamespace(
        snapshot_download=lambda repo_id, local_dir, ignore_patterns=None: (
            seen_env.update({"rerank_endpoint": os.environ.get("HF_ENDPOINT"), "rerank_repo": repo_id}),
            [Path(local_dir, fn).write_bytes(b"{}") for fn in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")],
        ),
        hf_hub_download=lambda repo_id, filename: (
            seen_env.update({"embed_endpoint": os.environ.get("HF_ENDPOINT"), "embed_repo": repo_id, "embed_file": filename}),
            str(fake_gguf),
        )[1],
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    # Create mock Windows CUDA main + cudart zips (using llama.dll to verify libllama.dll compat copy)
    win_main_buf = io.BytesIO()
    with zipfile.ZipFile(win_main_buf, "w") as zf:
        zf.writestr("build/bin/llama-server.exe", b"exe")
        zf.writestr("build/bin/llama.dll", b"llama-dll")
        zf.writestr("build/bin/ggml.dll", b"ggml-dll")
        zf.writestr("build/bin/ggml-cuda.dll", b"cuda-dll")
        zf.writestr("build/bin/llama-cli.exe", b"ignored-tool")
    win_cudart_buf = io.BytesIO()
    with zipfile.ZipFile(win_cudart_buf, "w") as zf:
        zf.writestr("cudart64_12.dll", b"cudart-dll")
        zf.writestr("cublas64_12.dll", b"cublas-dll")

    linux_tar_buf = io.BytesIO()
    with tarfile.open(fileobj=linux_tar_buf, mode="w:gz") as tf:
        for name, data in (("build/bin/llama-server", b"elf"), ("build/bin/libllama.so", b"so")):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    release_json = json.dumps({
        "assets": [
            {"name": "llama-b5400-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://dl.example.com/main.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://dl.example.com/cudart.zip"},
            {"name": "llama-b5400-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://dl.example.com/linux.tar.gz"},
        ]
    }).encode()
    payloads = {
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest": release_json,
        "https://dl.example.com/main.zip": win_main_buf.getvalue(),
        "https://dl.example.com/cudart.zip": win_cudart_buf.getvalue(),
        "https://dl.example.com/linux.tar.gz": linux_tar_buf.getvalue(),
    }

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.close()

    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda req, timeout=30: _Resp(payloads[req.full_url]))
    rc = mod.main(["--model-root", str(root), "--download-all", "--hf-mirror", "https://mirror.example.com"])
    assert rc == 0
    assert seen_env["rerank_endpoint"] == "https://mirror.example.com"
    assert seen_env["embed_endpoint"] == "https://mirror.example.com"
    assert (root / mod.GGUF_NAME).read_bytes() == b"mock-q8-gguf-data"
    assert (root / mod.MANIFEST_NAME).is_file()
    if os.name == "nt":
        assert (root / "llama-server/llama-server.exe").is_file()
        assert (root / "llama-server/libllama.dll").is_file()
        assert (root / "llama-server/ggml.dll").is_file()
        assert (root / "llama-server/cuda_v12/ggml-cuda.dll").is_file()
        assert (root / "llama-server/cuda_v12/cudart64_12.dll").is_file()
        assert not (root / "llama-server/llama-cli.exe").exists()
    else:
        assert (root / "llama-server/llama-server").is_file()

    # Also exercise POSIX asset selection & extraction on any host
    linux_assets = mod.select_llama_assets(json.loads(release_json)["assets"], plat="linux")
    assert linux_assets == [("main", "llama-b5400-bin-ubuntu-x64.tar.gz", "https://dl.example.com/linux.tar.gz")]
    linux_arc = tmp_path / "llama-linux.tar.gz"
    linux_arc.write_bytes(linux_tar_buf.getvalue())
    linux_root = tmp_path / "linux_models"
    mod.place_llama_files(mod.safe_extract_archive(linux_arc, tmp_path / "linux_ext"), linux_root, role="main", plat="linux")
    assert (linux_root / "llama-server/llama-server").is_file()
    assert (linux_root / "llama-server/libllama.so").is_file()


def test_setup_models_rejects_zip_slip_tar_traversal_and_symlinks(tmp_path: Path):
    mod = _load_script("setup-models")

    # 1. Zip traversal
    z_trav = tmp_path / "trav.zip"
    with zipfile.ZipFile(z_trav, "w") as zf:
        zf.writestr("good.txt", b"ok")
        zf.writestr("../../evil.txt", b"pwn")
    out1 = tmp_path / "out1"
    with pytest.raises(ValueError, match="traversal"):
        mod.safe_extract_archive(z_trav, out1)
    assert not (out1 / "good.txt").exists()

    # 2. Zip absolute path & symlink
    z_abs = tmp_path / "abs.zip"
    with zipfile.ZipFile(z_abs, "w") as zf:
        zf.writestr("/etc/evil.txt", b"pwn")
    with pytest.raises(ValueError):
        mod.safe_extract_archive(z_abs, tmp_path / "out2")

    z_sym = tmp_path / "sym.zip"
    with zipfile.ZipFile(z_sym, "w") as zf:
        zi = zipfile.ZipInfo("link.dll")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "target.dll")
    with pytest.raises(ValueError, match="symlink"):
        mod.safe_extract_archive(z_sym, tmp_path / "out3")

    # 3. Tar traversal & symlink
    t_trav = tmp_path / "trav.tar.gz"
    with tarfile.open(t_trav, "w:gz") as tf:
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = 3
        tf.addfile(ti, io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="traversal"):
        mod.safe_extract_archive(t_trav, tmp_path / "out4")

    t_sym = tmp_path / "sym.tar.gz"
    with tarfile.open(t_sym, "w:gz") as tf:
        ti = tarfile.TarInfo("evil_link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="Unsafe tar"):
        mod.safe_extract_archive(t_sym, tmp_path / "out5")


# ---------------------------------------------------------------------------
# 2. scripts/doctor.py
# ---------------------------------------------------------------------------

def test_doctor_repo_defaults_and_healthy_stack(tmp_path: Path, capsys):
    doc = _load_script("doctor")
    setup = _load_script("setup-models")

    # Repo defaults: exit 0 with explicit env_and_contracts_only scope and all 8 contract groups
    assert doc.main(["--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True
    assert rep["scope"] == "env_and_contracts_only"
    assert rep["checks"]["runtime_env"]["ok"] is True
    assert rep["checks"]["contracts"]["ok"] is True
    assert len(rep["checks"]["contracts"]["groups"]) == 8
    assert set(rep["checks"]["contracts"]["groups"]) == {
        "credentials.json", "owner-date.json", "policy.json", "markers.json",
        "privacy-fields.json", "qwen-single-han.b64", "sqlite-stores.json", "rerank-instructs.json",
    }
    assert rep["checks"]["database"]["status"] == "skipped"
    assert rep["checks"]["models"]["status"] == "L3_cpu_mode"

    assert doc.main([]) == 0
    bare_human = capsys.readouterr().out
    assert "env+contracts only; pass --db/--model-root for full check" in bare_human

    # Full healthy stack (DB with synced vectors + hot dir + model root + trace log)
    db_path, hot_dir = _make_worker_db(tmp_path)
    (hot_dir / "USER.md").write_text("# Profile\nPrefers concise responses.\n", encoding="utf-8")
    (hot_dir / "MEMORY.md").write_text("# Memory\nUses SQLite WAL.\n", encoding="utf-8")
    model_root = _build_valid_model_root(tmp_path / "models", setup)
    from sandbox_v2 import retrieval_index as shadow
    from sandbox_v2.sandbox_guard import connect

    class _StubEmbedder:
        name = shadow.CTX
        def embed(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    with closing(connect(db_path)) as conn:
        shadow.sync_vectors_incremental(conn, _StubEmbedder(), model_sig=shadow.expected_embed_model_sig(model_root))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    trace_log = tmp_path / "auto-recall.jsonl"
    secret_prose = "SUPER_PRIVATE_DIARY_PROSE_MUST_NOT_LEAK"
    trace_log.write_text(
        "\n".join([
            json.dumps({
                "ts": 1700000001, "id": "tr_1", "requestId": "req-aaa-111", "turnId": "turn-1",
                "channel": "auto", "gate": "admit", "level": "L0", "elapsedMs": 42,
                "fallback": False, "injected": [{"text": secret_prose}],
                "rejectedReasons": {"low_margin": 2}, "query": secret_prose,
            }),
            "not-valid-json",
            json.dumps({
                "ts": 1700000002, "id": "tr_2", "requestId": "req-bbb-222", "turnId": "turn-2",
                "channel": "active", "gate": "admit", "level": "L2", "elapsedMs": 19,
                "rerankFallback": "reranker_unavailable", "fallback": True, "injected": 1,
                "query": secret_prose,
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    mtime_before = db_path.stat().st_mtime_ns
    capsys.readouterr()
    rc = doc.main([
        "--db", str(db_path), "--hot-dir", str(hot_dir), "--model-root", str(model_root),
        "--trace-log", str(trace_log), "--request-id", "req-aaa-111", "--json",
    ])
    assert rc == 0
    assert db_path.stat().st_mtime_ns == mtime_before
    raw_out = capsys.readouterr().out
    assert secret_prose not in raw_out
    full = json.loads(raw_out)
    assert full["ok"] is True
    assert full["scope"] == "configured_targets"
    assert full["checks"]["database"]["user_version"] == 4
    assert full["checks"]["database"]["schema_version"] == "5"
    assert full["checks"]["database"]["tombstone_resurrections"] == 0
    assert full["checks"]["database"]["index_health"]["vectors_ready"] is True
    assert full["checks"]["database"]["index_health"]["modelSigMismatch"] is False
    assert full["checks"]["database"]["governance_audit"]["ok"] is True
    assert not Path(str(db_path) + "-wal").exists()
    assert not Path(str(db_path) + "-shm").exists()
    assert full["checks"]["models"]["status"] == "L0_ready"
    assert full["checks"]["traces"]["matched"] == 1
    assert full["checks"]["traces"]["parse_errors"] == 1
    assert full["checks"]["traces"]["entries"][0]["requestId"] == "req-aaa-111"
    assert full["checks"]["traces"]["entries"][0]["injected"] == 1
    assert full["checks"]["traces"]["entries"][0]["rejectedReasons"] == {"low_margin": 2}

    # Tail-trace + human output mode (never leaks raw private prose)
    assert doc.main(["--trace-log", str(trace_log), "--tail-trace", "1"]) == 0
    human_out = capsys.readouterr().out
    assert secret_prose not in human_out
    assert "req-bbb-222" in human_out
    assert "Overall: PASS" in human_out


def test_doctor_detects_failures_db_hot_models_contracts(tmp_path: Path, capsys):
    doc = _load_script("doctor")
    setup = _load_script("setup-models")

    # Corrupt DB
    bad_db = tmp_path / "corrupt.sqlite"
    bad_db.write_bytes(b"definitely-not-a-sqlite-file")
    assert doc.main(["--db", str(bad_db), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["checks"]["database"]["ok"] is False

    # Hot-layer credential leak + oversized file (dynamically built so privacy audit stays clean)
    hot_dir = tmp_path / "hot_bad"
    hot_dir.mkdir()
    fake_tok = "ghp" + "_" + ("a1B2c3D4" * 5)
    (hot_dir / "USER.md").write_text(f"token={fake_tok}\n", encoding="utf-8")
    (hot_dir / "MEMORY.md").write_text("x" * 18000, encoding="utf-8")
    assert doc.main(["--hot-dir", str(hot_dir), "--json"]) == 1
    raw = capsys.readouterr().out
    assert fake_tok not in raw
    hot_res = json.loads(raw)["checks"]["hot_layer"]
    assert hot_res["ok"] is False
    assert hot_res["files"]["USER.md"]["credential_clean"] is False
    assert hot_res["files"]["MEMORY.md"]["size_ok"] is False

    # Tampered model root
    model_root = _build_valid_model_root(tmp_path / "models_bad", setup)
    capsys.readouterr()
    (model_root / setup.GGUF_NAME).write_bytes(b"tampered")
    assert doc.main(["--model-root", str(model_root), "--json"]) == 1
    m_res = json.loads(capsys.readouterr().out)["checks"]["models"]
    assert m_res["ok"] is False
    assert setup.GGUF_NAME in m_res["mismatched"]

    # Contract mismatch detection
    fake_repo = tmp_path / "fake_repo"
    for rels in doc.CONTRACT_GROUPS.values():
        for rel in rels:
            dst = fake_repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / rel, dst)
    (fake_repo / "plugins/dsh-auto-recall/lib/_contracts/credentials.json").write_text('{"drift":true}\n', encoding="utf-8")
    c_res = doc.check_contracts(fake_repo)
    assert c_res["ok"] is False
    assert c_res["groups"]["credentials.json"]["ok"] is False


# ---------------------------------------------------------------------------
# 3. scripts/backup-restore.py
# ---------------------------------------------------------------------------

def test_backup_refuses_in_repo_and_handles_live_wal_roundtrip(tmp_path: Path, capsys):
    br = _load_script("backup-restore")
    db_path, hot_dir = _make_worker_db(tmp_path)
    (hot_dir / "USER.md").write_text("# User\nLoves tea.\n", encoding="utf-8")
    (hot_dir / "MEMORY.md").write_text("# Mem\nPinned fact.\n", encoding="utf-8")
    (hot_dir / "aliases.json").write_text('{"k":"v"}\n', encoding="utf-8")

    # Continuity dir with its own WAL SQLite + sidecars
    cont_dir = tmp_path / "continuity"
    cont_dir.mkdir()
    cont_db = cont_dir / "continuity_state.sqlite"
    c_conn = sqlite3.connect(str(cont_db))
    c_conn.execute("PRAGMA journal_mode=WAL")
    c_conn.execute("CREATE TABLE state(k TEXT PRIMARY KEY, v TEXT)")
    c_conn.execute("INSERT INTO state VALUES('focus', 'track-b')")
    c_conn.commit()
    (cont_dir / "notes.json").write_text('{"ok":true}\n', encoding="utf-8")

    # Open live WAL writer on main DB without checkpointing to verify online WAL backup
    live_conn = sqlite3.connect(str(db_path))
    live_conn.execute("PRAGMA journal_mode=WAL")
    live_conn.execute("PRAGMA wal_autocheckpoint=0")
    live_conn.execute("CREATE TABLE IF NOT EXISTS ops_probe(id INTEGER PRIMARY KEY, val TEXT)")
    live_conn.execute("INSERT INTO ops_probe VALUES(1, 'live-wal-row')")
    live_conn.commit()
    assert Path(str(db_path) + "-wal").exists()

    try:
        # Refuse writing inside repository root
        in_repo_out = REPO_ROOT / "tmp-refused-backup.tar.gz"
        assert br.main(["backup", "--db", str(db_path), "--out", str(in_repo_out)]) == 1
        assert not in_repo_out.exists()
        capsys.readouterr()

        # Valid online WAL backup outside repo
        arc = tmp_path / "snap.tar.gz"
        assert br.main([
            "backup", "--db", str(db_path), "--hot-dir", str(hot_dir),
            "--continuity-dir", str(cont_dir), "--out", str(arc),
        ]) == 0
        b_out = json.loads(capsys.readouterr().out)
        assert b_out["ok"] is True
        assert b_out["db_user_version"] == 4
        assert b_out["db_schema_version"] == "5"
    finally:
        live_conn.close()
        c_conn.close()

    # Verify archive
    assert br.main(["verify", "--archive", str(arc)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # Restore to fresh target
    rest_db = tmp_path / "restored" / "mem_v2.sqlite"
    rest_hot = tmp_path / "restored" / "hot"
    rest_cont = tmp_path / "restored" / "cont"
    assert br.main([
        "restore", "--archive", str(arc), "--db", str(rest_db),
        "--hot-dir", str(rest_hot), "--continuity-dir", str(rest_cont),
    ]) == 0
    capsys.readouterr()

    check = sqlite3.connect(str(rest_db))
    try:
        assert check.execute("SELECT val FROM ops_probe WHERE id=1").fetchone()[0] == "live-wal-row"
    finally:
        check.close()
    assert (rest_hot / "USER.md").read_text(encoding="utf-8") == "# User\nLoves tea.\n"
    assert (rest_cont / "notes.json").read_text(encoding="utf-8") == '{"ok":true}\n'

    # Refuse overwrite without --force
    assert br.main(["restore", "--archive", str(arc), "--db", str(rest_db), "--hot-dir", str(rest_hot)]) == 1
    capsys.readouterr()

    # Overwrite with --force cleans stale -wal and -shm sidecars
    stale_wal = Path(str(rest_db) + "-wal")
    stale_shm = Path(str(rest_db) + "-shm")
    stale_wal.write_bytes(b"stale-wal-garbage")
    stale_shm.write_bytes(b"stale-shm-garbage")
    assert br.main([
        "restore", "--archive", str(arc), "--db", str(rest_db),
        "--hot-dir", str(rest_hot), "--force",
    ]) == 0
    r_out = json.loads(capsys.readouterr().out)
    assert r_out["ok"] is True
    assert not stale_wal.exists()
    assert not stale_shm.exists()
    assert len(r_out["cleaned_sidecars"]) == 2


def test_backup_verify_rejects_tamper_unmanifested_corrupt_and_unsafe_tar(tmp_path: Path, capsys):
    br = _load_script("backup-restore")
    db_path, _ = _make_worker_db(tmp_path)
    good_arc = tmp_path / "good.tar.gz"
    assert br.main(["backup", "--db", str(db_path), "--out", str(good_arc)]) == 0
    capsys.readouterr()

    def _repack(out_arc: Path, modifier):
        with tarfile.open(good_arc, "r:gz") as src, tarfile.open(out_arc, "w:gz") as dst:
            items = [(m, src.extractfile(m).read()) for m in src.getmembers()]
            modifier(dst, items)

    # 1. Tampered payload (SHA-256 mismatch)
    tampered = tmp_path / "tampered.tar.gz"
    def _mod_tamper(dst, items):
        for info, data in items:
            if info.name == br.DB_MEMBER:
                data = b"X" + data[1:]
                info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
    _repack(tampered, _mod_tamper)
    assert br.main(["verify", "--archive", str(tampered)]) == 1
    capsys.readouterr()

    # 2. Extra unmanifested file
    extra = tmp_path / "extra.tar.gz"
    def _mod_extra(dst, items):
        for info, data in items:
            dst.addfile(info, io.BytesIO(data))
        ti = tarfile.TarInfo("hot/sneaky.txt")
        ti.size = 4
        dst.addfile(ti, io.BytesIO(b"evil"))
    _repack(extra, _mod_extra)
    assert br.main(["verify", "--archive", str(extra)]) == 1
    capsys.readouterr()

    # 3. Corrupt SQLite DB even with matching SHA-256 in manifest
    corrupt_arc = tmp_path / "corrupt_db.tar.gz"
    bad_bytes = b"not-a-valid-sqlite-database-at-all"
    manifest = {
        "version": 1, "created_utc": "2026-12-25T00:00:00Z", "db_member": br.DB_MEMBER,
        "db_user_version": 4, "db_schema_version": "5",
        "files": {br.DB_MEMBER: {"sha256": hashlib.sha256(bad_bytes).hexdigest(), "bytes": len(bad_bytes)}},
    }
    m_bytes = json.dumps(manifest).encode()
    with tarfile.open(corrupt_arc, "w:gz") as tf:
        for name, data in ((br.MANIFEST_NAME, m_bytes), (br.DB_MEMBER, bad_bytes)):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    assert br.main(["verify", "--archive", str(corrupt_arc)]) == 1
    capsys.readouterr()

    # 4. Path traversal, symlink, hardlink, duplicate members
    for case_name, builder in (
        ("trav", lambda tf: tf.addfile(tarfile.TarInfo("../evil.txt"), io.BytesIO(b""))),
        ("abs", lambda tf: tf.addfile(tarfile.TarInfo("/etc/evil.txt"), io.BytesIO(b""))),
        ("sym", lambda tf: tf.addfile(_tar_special("hot/link", tarfile.SYMTYPE, "/etc/passwd"))),
        ("lnk", lambda tf: tf.addfile(_tar_special("hot/hlink", tarfile.LNKTYPE, br.DB_MEMBER))),
        ("dup", lambda tf: [tf.addfile(tarfile.TarInfo(br.MANIFEST_NAME), io.BytesIO(b"")) for _ in range(2)]),
    ):
        bad = tmp_path / f"bad_{case_name}.tar.gz"
        with tarfile.open(bad, "w:gz") as tf:
            builder(tf)
        assert br.main(["verify", "--archive", str(bad)]) == 1, case_name
        capsys.readouterr()


def _tar_special(name: str, kind: bytes, target: str) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.type = kind
    ti.linkname = target
    return ti


def test_doctor_v020_hardening_signals_and_trace_stream(tmp_path: Path, capsys):
    doc = _load_script("doctor")
    setup = _load_script("setup-models")
    from sandbox_v2 import retrieval_index as shadow
    from sandbox_v2.core.security import digest
    from sandbox_v2.sandbox_guard import connect

    # 1. L0_ready models + DB with eligibleChunks > 0 and no vectors -> vectors_not_ready (no false green)
    db_path, _ = _make_worker_db(tmp_path / "vec_guard")
    model_root = _build_valid_model_root(tmp_path / "models", setup)
    capsys.readouterr()
    assert doc.main(["--db", str(db_path), "--model-root", str(model_root), "--json"]) == 1
    rep_novec = json.loads(capsys.readouterr().out)
    assert rep_novec["checks"]["database"]["ok"] is False
    assert rep_novec["checks"]["database"]["error"] == "vectors_not_ready"

    # 2. Populate vectors with mismatched model sig -> model_sig_mismatch
    class _StubEmbedder:
        name = shadow.CTX
        def embed(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    with closing(connect(db_path)) as conn:
        shadow.sync_vectors_incremental(conn, _StubEmbedder(), model_sig="0" * 64)
    assert doc.main(["--db", str(db_path), "--model-root", str(model_root), "--json"]) == 1
    rep_mm = json.loads(capsys.readouterr().out)
    assert rep_mm["checks"]["database"]["ok"] is False
    assert rep_mm["checks"]["database"]["error"] == "model_sig_mismatch"
    assert rep_mm["checks"]["database"]["index_health"]["modelSigMismatch"] is True

    # 3. Tombstone resurrection spot-check detects live memory ID colliding with forget_tombstones
    with closing(connect(db_path)) as conn:
        shadow.record_embed_model_sig(conn, shadow.expected_embed_model_sig(model_root), overwrite=True)
        mid = conn.execute("SELECT id FROM memories WHERE status='live' LIMIT 1").fetchone()[0]
        conn.execute("INSERT OR REPLACE INTO forget_tombstones(digest, epoch) VALUES(?, 1)", (digest("mem_id", str(mid)),))
        conn.commit()
    assert doc.main(["--db", str(db_path), "--model-root", str(model_root), "--json"]) == 1
    rep_tomb = json.loads(capsys.readouterr().out)
    assert rep_tomb["checks"]["database"]["tombstone_resurrections"] >= 1
    assert rep_tomb["checks"]["database"]["error"] == "tombstone_resurrection"

    # 4. Contract drift checks for .b64 raw parity + sliced policy.json & sqlite-stores.json
    fake_repo = tmp_path / "fake_repo_v020"
    for rels in doc.CONTRACT_GROUPS.values():
        for rel in rels:
            dst = fake_repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / rel, dst)
    assert doc.check_contracts(fake_repo)["ok"] is True

    (fake_repo / "plugins/dsh-auto-recall/lib/_contracts/qwen-single-han.b64").write_bytes(b"DRIFTED_BASE64")
    c_b64 = doc.check_contracts(fake_repo)
    assert c_b64["ok"] is False and c_b64["groups"]["qwen-single-han.b64"]["ok"] is False
    shutil.copyfile(REPO_ROOT / "plugins/dsh-auto-recall/lib/_contracts/qwen-single-han.b64",
                    fake_repo / "plugins/dsh-auto-recall/lib/_contracts/qwen-single-han.b64")

    pol_path = fake_repo / "plugins/dsh-continuity/src/_contracts/policy.json"
    pol_obj = json.loads(pol_path.read_text(encoding="utf-8"))
    pol_obj["ownerTimeZone"] = "UTC"
    pol_path.write_text(json.dumps(pol_obj), encoding="utf-8")
    c_pol = doc.check_contracts(fake_repo)
    assert c_pol["ok"] is False and c_pol["groups"]["policy.json"]["ok"] is False

    # 5. Streaming tail-trace + rejectedReasons credential key redaction
    fake_tok = "ghp" + "_" + ("Z9y8X7w6" * 5)
    trace_log = tmp_path / "stream.jsonl"
    lines = [
        json.dumps({
            "ts": 1700000000 + i, "requestId": f"req-{i:03d}", "level": "L0", "elapsedMs": i,
            "rejectedReasons": {f"token={fake_tok}": 1, "low_margin": i},
        })
        for i in range(40)
    ]
    trace_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert doc.main(["--trace-log", str(trace_log), "--tail-trace", "3", "--json"]) == 0
    raw_tr = capsys.readouterr().out
    assert fake_tok not in raw_tr
    tr = json.loads(raw_tr)["checks"]["traces"]
    assert tr["matched"] == 40
    assert [e["requestId"] for e in tr["entries"]] == ["req-037", "req-038", "req-039"]
    assert tr["entries"][-1]["rejectedReasons"] == {"[REDACTED]": 1, "low_margin": 39}


def test_backup_restore_v020_forget_epoch_prerestore_and_companions(tmp_path: Path, capsys):
    br = _load_script("backup-restore")
    from sandbox_v2 import forgetting
    from sandbox_v2.sandbox_guard import connect

    db_path, hot_dir = _make_worker_db(tmp_path / "br_v020")
    (hot_dir / "USER.md").write_text("# User\nPrefers dark mode.\n", encoding="utf-8")
    (hot_dir / "retire_ledger.jsonl").write_text('{"op":"retire"}\n', encoding="utf-8")
    (hot_dir / "hot_proposals.json").write_text('{"proposals":[]}\n', encoding="utf-8")
    (hot_dir / ".env").write_text("SECRET_SHOULD_NEVER_BE_ARCHIVED=1\n", encoding="utf-8")

    # Backup at forgetEpoch=0 includes companion files and excludes .env
    arc_e0 = tmp_path / "snap_e0.tar.gz"
    assert br.main(["backup", "--db", str(db_path), "--hot-dir", str(hot_dir), "--out", str(arc_e0)]) == 0
    b0 = json.loads(capsys.readouterr().out)
    assert b0["db_forget_epoch"] == 0
    with tarfile.open(arc_e0, "r:gz") as tf:
        names = set(tf.getnames())
    assert "hot/retire_ledger.jsonl" in names
    assert "hot/hot_proposals.json" in names
    assert "hot/.env" not in names

    # Permanently forget memory in target DB -> target forgetEpoch advances to 1
    with closing(connect(db_path)) as conn:
        mid = conn.execute("SELECT id FROM memories WHERE status='live' LIMIT 1").fetchone()[0]
        forgetting.cascade_forget(conn, mem_id=mid)
        assert int(conn.execute("SELECT v FROM meta WHERE k='forgetEpoch'").fetchone()[0]) >= 1

    # Restoring epoch 0 archive over epoch 1 target MUST be refused without --allow-forget-rollback
    assert br.main(["restore", "--archive", str(arc_e0), "--db", str(db_path), "--force"]) == 1
    err_out = json.loads(capsys.readouterr().err)
    assert "forgetEpoch" in err_out["error"] and "--allow-forget-rollback" in err_out["error"]

    # Explicit --allow-forget-rollback succeeds, creates .pre-restore.*.bak, and runs deep audit
    rest_hot = tmp_path / "restored_hot"
    assert br.main([
        "restore", "--archive", str(arc_e0), "--db", str(db_path),
        "--hot-dir", str(rest_hot), "--force", "--allow-forget-rollback",
    ]) == 0
    r_ok = json.loads(capsys.readouterr().out)
    assert r_ok["ok"] is True
    assert r_ok["archive_forget_epoch"] == 0 and r_ok["target_forget_epoch"] >= 1
    assert r_ok["governance_ok"] is True and r_ok["index_ok"] is True
    pre_bak = Path(r_ok["pre_restore_backup"])
    assert pre_bak.is_file() and ".pre-restore." in pre_bak.name
    assert br._read_forget_epoch(pre_bak) >= 1
    assert (rest_hot / "retire_ledger.jsonl").is_file()
    assert (rest_hot / "hot_proposals.json").is_file()
    assert not (rest_hot / ".env").exists()

    # Corrupted target DB can still be recovered with --force (target_forget_epoch=None + raw .pre-restore bak)
    corrupt_target = tmp_path / "corrupt_target" / "mem_v2.sqlite"
    corrupt_target.parent.mkdir(parents=True)
    corrupt_target.write_bytes(b"corrupted-sqlite-bytes")
    assert br.main(["restore", "--archive", str(arc_e0), "--db", str(corrupt_target), "--force"]) == 0
    r_corrupt = json.loads(capsys.readouterr().out)
    assert r_corrupt["ok"] is True
    assert r_corrupt["target_forget_epoch"] is None
    assert r_corrupt["governance_ok"] is True and r_corrupt["index_ok"] is True
    corrupt_bak = Path(r_corrupt["pre_restore_backup"])
    assert corrupt_bak.is_file() and corrupt_bak.read_bytes() == b"corrupted-sqlite-bytes"


def test_setup_models_v020_atomic_manifest_staged_llama_and_missing_hf_hint(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script("setup-models")

    # 1. Dry-run with --llama-tag latest includes pinning note
    assert mod.main(["--model-root", str(tmp_path / "m_plan"), "--download-llama", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "Pin --llama-tag" in plan["actions"][0]["note"]

    # 2. Missing Windows CUDA 12 asset yields actionable L3 / --llama-tag error
    with pytest.raises(RuntimeError, match="CPU-only L3"):
        mod.select_llama_assets([{"name": "llama-b5400-bin-win-vulkan-x64.zip", "browser_download_url": "https://x/y.zip"}], plat="nt")

    # 3. Missing huggingface_hub yields requirements-setup.txt guidance
    import builtins
    real_import = builtins.__import__
    monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **kw: (_ for _ in ()).throw(ImportError("no hf")) if name == "huggingface_hub" else real_import(name, *a, **kw))
    with pytest.raises(SystemExit) as exc_info:
        mod._hf_hub()
    assert "requirements-setup.txt" in str(exc_info.value)
    monkeypatch.undo()

    # 4. Atomic manifest write leaves zero temp files, and ancestor .cache dir does not drop model assets.
    mroot = _build_valid_model_root(tmp_path / ".cache" / "dsh" / "atomic_root", mod)
    capsys.readouterr()
    (mroot / mod.RERANK_DIR / ".cache").mkdir(parents=True, exist_ok=True)
    (mroot / mod.RERANK_DIR / ".cache" / "ignored.tmp").write_bytes(b"skip-me")
    collected_rel = [p.relative_to(mroot).as_posix() for p in mod.collect_asset_files(mroot)]
    assert any(rel.startswith(f"{mod.RERANK_DIR}/") for rel in collected_rel)
    assert all(".cache" not in rel for rel in collected_rel)
    assert (mroot / mod.MANIFEST_NAME).is_file()
    assert list(mroot.glob("*.tmp")) == []

    # 5. Staged download_llama leaves target llama-server untouched if validation fails
    bad_root = tmp_path / "staged_fail"
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("build/bin/unrelated.txt", b"no-server-binary-here")
    bad_tar = io.BytesIO()
    with tarfile.open(fileobj=bad_tar, mode="w:gz") as tf:
        ti = tarfile.TarInfo("build/bin/unrelated.txt")
        ti.size = 4
        tf.addfile(ti, io.BytesIO(b"nope"))
    rel_json = json.dumps({
        "assets": [
            {"name": "llama-b5400-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://dl.example.com/bad.zip"},
            {"name": "llama-b5400-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://dl.example.com/bad.tar.gz"},
        ]
    }).encode()
    payloads = {
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b5400": rel_json,
        "https://dl.example.com/bad.zip": bad_zip.getvalue(),
        "https://dl.example.com/bad.tar.gz": bad_tar.getvalue(),
    }

    class _Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): self.close()

    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda req, timeout=30: _Resp(payloads[req.full_url]))
    with pytest.raises(RuntimeError, match="failed validation"):
        mod.download_llama(bad_root, "b5400")
    assert not (bad_root / mod.LLAMA_DIR).exists()


def test_backup_restore_round1_security_and_sidecars(tmp_path: Path, monkeypatch, capsys):
    br = _load_script("backup-restore")
    from sandbox_v2 import forgetting
    from sandbox_v2.sandbox_guard import connect

    db_path, hot_dir = _make_worker_db(tmp_path / "br_r1")
    (hot_dir / "USER.md").write_text("# Original User\n", encoding="utf-8")
    cont_dir = tmp_path / "br_r1_cont"
    cont_dir.mkdir()
    (cont_dir / "state.json").write_text('{"v":1}\n', encoding="utf-8")

    arc_e0 = tmp_path / "e0.tar.gz"
    assert br.main([
        "backup", "--db", str(db_path), "--hot-dir", str(hot_dir),
        "--continuity-dir", str(cont_dir), "--out", str(arc_e0),
    ]) == 0
    capsys.readouterr()

    # 1. P1-3a: Forged backup-manifest.json (inflated db_forget_epoch) rejected by BOTH verify and restore.
    forged_arc = tmp_path / "forged_epoch.tar.gz"
    with tarfile.open(arc_e0, "r:gz") as src, tarfile.open(forged_arc, "w:gz") as dst:
        for info in src.getmembers():
            data = src.extractfile(info).read()
            if info.name == br.MANIFEST_NAME:
                obj = json.loads(data.decode("utf-8"))
                obj["db_forget_epoch"] = 999
                data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
                info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
    assert br.main(["verify", "--archive", str(forged_arc)]) == 1
    assert "db_forget_epoch" in json.loads(capsys.readouterr().err)["error"]
    assert br.main(["restore", "--archive", str(forged_arc), "--db", str(tmp_path / "forged_out.sqlite")]) == 1
    assert "db_forget_epoch" in json.loads(capsys.readouterr().err)["error"]
    assert not (tmp_path / "forged_out.sqlite").exists()

    # 2. P1-3c: Refused rollback leaves hot_dir, continuity_dir, target DB, and .pre-restore untouched.
    with closing(connect(db_path)) as conn:
        mid = conn.execute("SELECT id FROM memories WHERE status='live' LIMIT 1").fetchone()[0]
        forgetting.cascade_forget(conn, mem_id=mid)
    (hot_dir / "USER.md").write_text("# Mutated After Forget\n", encoding="utf-8")
    (cont_dir / "state.json").write_text('{"v":2}\n', encoding="utf-8")
    db_bytes_before = db_path.read_bytes()
    assert br.main([
        "restore", "--archive", str(arc_e0), "--db", str(db_path),
        "--hot-dir", str(hot_dir), "--continuity-dir", str(cont_dir), "--force",
    ]) == 1
    assert "forgetEpoch" in json.loads(capsys.readouterr().err)["error"]
    assert db_path.read_bytes() == db_bytes_before
    assert (hot_dir / "USER.md").read_text(encoding="utf-8") == "# Mutated After Forget\n"
    assert (cont_dir / "state.json").read_text(encoding="utf-8") == '{"v":2}\n'
    assert list(db_path.parent.glob("*.pre-restore.*")) == []

    # 3. P1-3b: Locked target DB fails closed on restore --force (never skips forgetEpoch, zero mutations).
    locked_dir = tmp_path / "locked_case"
    locked_db, locked_hot = _make_worker_db(locked_dir)
    locked_cont = locked_dir / "cont"
    locked_cont.mkdir()
    (locked_hot / "USER.md").write_text("# Locked Hot\n", encoding="utf-8")
    (locked_cont / "state.json").write_text('{"locked":true}\n', encoding="utf-8")
    # Switch to DELETE journal mode and hold an EXCLUSIVE write transaction so readers get OperationalError: locked.
    holder = sqlite3.connect(str(locked_db), isolation_level=None)
    try:
        holder.execute("PRAGMA journal_mode=DELETE").fetchall()
        holder.execute("BEGIN EXCLUSIVE")
        holder.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('lock_probe', '1')")
        # Use short busy timeout via monkeypatching _open_ro timeout? Keep real sqlite3 lock check fast & authentic.
        orig_connect = br.sqlite3.connect
        monkeypatch.setattr(br.sqlite3, "connect", lambda *a, **kw: orig_connect(*a, **{**kw, "timeout": 0.1}))
        assert br.main([
            "restore", "--archive", str(arc_e0), "--db", str(locked_db),
            "--hot-dir", str(locked_hot), "--continuity-dir", str(locked_cont), "--force",
        ]) == 1
        err_lock = json.loads(capsys.readouterr().err)["error"].lower()
        assert "locked" in err_lock or "busy" in err_lock
        assert (locked_hot / "USER.md").read_text(encoding="utf-8") == "# Locked Hot\n"
        assert (locked_cont / "state.json").read_text(encoding="utf-8") == '{"locked":true}\n'
        assert list(locked_db.parent.glob("*.pre-restore.*")) == []
    finally:
        monkeypatch.undo()
        holder.execute("ROLLBACK")
        holder.close()

    # 4. P1-4: restore --force cleans -journal sidecar in addition to -wal and -shm.
    jrn_dir = tmp_path / "journal_clean"
    jrn_db, _ = _make_worker_db(jrn_dir)
    stale_jrn = Path(str(jrn_db) + "-journal")
    stale_jrn.write_bytes(b"")  # empty rollback journal left over
    assert br.main(["restore", "--archive", str(arc_e0), "--db", str(jrn_db), "--force"]) == 0
    r_jrn = json.loads(capsys.readouterr().out)
    assert not stale_jrn.exists()
    assert str(stale_jrn) in r_jrn["cleaned_sidecars"]

    # 5. P2-2a: cmd_backup rejects symlink source database before .resolve().
    sym_link = tmp_path / "link_mem.sqlite"
    try:
        os.symlink(db_path, sym_link)
        used_real_symlink = True
    except OSError:
        used_real_symlink = False
    if used_real_symlink:
        assert br.main(["backup", "--db", str(sym_link), "--out", str(tmp_path / "sym_out.tar.gz")]) == 1
        assert "symlink" in json.loads(capsys.readouterr().err)["error"].lower()
    else:
        real_is_symlink = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda self: True if self == db_path else real_is_symlink(self))
        assert br.main(["backup", "--db", str(db_path), "--out", str(tmp_path / "sym_out.tar.gz")]) == 1
        assert "symlink" in json.loads(capsys.readouterr().err)["error"].lower()
        monkeypatch.undo()

    # 6. P2-2b: Case-colliding tar members rejected by verify & restore.
    case_arc = tmp_path / "case_collide.tar.gz"
    with tarfile.open(arc_e0, "r:gz") as src, tarfile.open(case_arc, "w:gz") as dst:
        for info in src.getmembers():
            dst.addfile(info, io.BytesIO(src.extractfile(info).read()))
        ti = tarfile.TarInfo("hot/user.md")
        ti.size = 4
        dst.addfile(ti, io.BytesIO(b"dup!"))
    assert br.main(["verify", "--archive", str(case_arc)]) == 1
    assert "case-colliding" in json.loads(capsys.readouterr().err)["error"].lower()


def test_setup_models_round1_cache_cleanup_empty_mirror_and_asset_regex(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script("setup-models")

    # 1. P1-5: download_reranker removes huggingface_hub >= 0.25 .cache/ dir so verify_root passes.
    root = _build_valid_model_root(tmp_path / "cache_clean_models", mod)
    capsys.readouterr()

    def _fake_snapshot(repo_id, local_dir, ignore_patterns=None):
        ld = Path(local_dir)
        for fn in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
            (ld / fn).write_bytes(b"{}")
        cache_meta = ld / ".cache" / "huggingface" / "download" / "meta.json"
        cache_meta.parent.mkdir(parents=True, exist_ok=True)
        cache_meta.write_text('{"etag":"abc"}', encoding="utf-8")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=_fake_snapshot))
    mod.download_reranker(root, mod.DEFAULT_RERANKER_REPO)
    assert not (root / mod.RERANK_DIR / ".cache").exists()
    mod.generate_manifest(root)
    capsys.readouterr()
    assert mod.verify_root(root) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # P2-3: Standalone --generate-manifest --verify cleans pre-existing external .cache/ under reranker dir.
    ext_root = _build_valid_model_root(tmp_path / "ext_cache_models", mod)
    capsys.readouterr()
    leftover = ext_root / mod.RERANK_DIR / ".cache" / "huggingface" / "download" / "leftover.metadata"
    leftover.parent.mkdir(parents=True, exist_ok=True)
    leftover.write_text('{"etag":"ext"}', encoding="utf-8")
    assert mod.main(["--model-root", str(ext_root), "--generate-manifest", "--verify"]) == 0
    ext_out = capsys.readouterr().out
    assert not (ext_root / mod.RERANK_DIR / ".cache").exists()
    assert json.loads(ext_out[ext_out.index("{"):])["ok"] is True

    # 2. P2-3a: Empty/blank --hf-mirror returns exit code 2 instead of silently skipping validation.
    for empty_val in ("", "   "):
        assert mod.main(["--model-root", str(tmp_path / "m_empty"), "--hf-mirror", empty_val, "--dry-run"]) == 2
        capsys.readouterr()

    # 3. P2-3b: Regex rejects path separators in GitHub release asset names.
    evil_assets = [
        {"name": "llama-../evil-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://dl.example.com/a.zip"},
        {"name": "llama-a\\b-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://dl.example.com/b.tar.gz"},
    ]
    with pytest.raises(RuntimeError):
        mod.select_llama_assets(evil_assets, plat="nt")
    with pytest.raises(RuntimeError):
        mod.select_llama_assets(evil_assets, plat="linux")


def test_doctor_round1_trace_nan_bool_zero_wal_b64_and_excluded_chunks(tmp_path: Path, capsys):
    doc = _load_script("doctor")
    setup = _load_script("setup-models")
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    # 1. P2-1a: NaN/Infinity rejected by check_traces; _safe_trace_record strips bool/NaN/Infinity.
    safe_rec = doc._safe_trace_record({
        "ts": 1700000000, "elapsedMs": float("nan"), "fallback": False,
        "rejectedReasons": {"ok_int": 2, "ok_flt": 3.0, "flag_bool": True, "nan_v": float("nan"), "inf_v": float("inf")},
    })
    assert "elapsedMs" not in safe_rec and safe_rec["fallback"] is False
    assert safe_rec["rejectedReasons"] == {"ok_int": 2, "ok_flt": 3}

    trace_log = tmp_path / "bad_const.jsonl"
    trace_log.write_text(
        '{"ts": 1, "requestId": "r-nan", "elapsedMs": NaN}\n'
        '{"ts": 2, "requestId": "r-inf", "rejectedReasons": {"a": Infinity}}\n'
        '{"ts": 3, "requestId": "r-ok", "elapsedMs": 12, "rejectedReasons": {"flag": true, "low": 4}}\n',
        encoding="utf-8",
    )
    assert doc.main(["--trace-log", str(trace_log), "--json"]) == 0
    tr_rep = json.loads(capsys.readouterr().out)["checks"]["traces"]
    assert tr_rep["parse_errors"] == 2 and tr_rep["matched"] == 1
    assert tr_rep["entries"][0]["rejectedReasons"] == {"low": 4}

    # 2. P2-1b: 0-byte -wal without -shm uses immutable=1 and creates ZERO -shm; non-empty -wal without -shm fails cleanly.
    db_path, _ = _make_worker_db(tmp_path / "wal_ro_test")
    wal, shm = Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")
    wal.write_bytes(b"")
    shm.unlink(missing_ok=True)
    assert doc.main(["--db", str(db_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["checks"]["database"]["ok"] is True
    assert not shm.exists()

    wal.write_bytes(b"non-empty-uncheckpointed-wal")
    assert doc.main(["--db", str(db_path), "--json"]) == 1
    rep_wal = json.loads(capsys.readouterr().out)["checks"]["database"]
    assert rep_wal["ok"] is False and "non_empty_wal_without_shm" in rep_wal["error"]
    assert not shm.exists()
    wal.unlink()

    # 3. P2-1c: Contract validation rejects corrupt/wrong-length .b64, missing policy keys, and out-of-range applicationId.
    fake_repo = tmp_path / "fake_repo_r1"
    for rels in doc.CONTRACT_GROUPS.values():
        for rel in rels:
            dst = fake_repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO_ROOT / rel, dst)

    for bad_b64 in (b"not@@@base64!!!", b"AAAA"):
        for rel in doc.CONTRACT_GROUPS["qwen-single-han.b64"]:
            (fake_repo / rel).write_bytes(bad_b64)
        c_bad_b64 = doc.check_contracts(fake_repo)
        assert c_bad_b64["ok"] is False and c_bad_b64["groups"]["qwen-single-han.b64"]["ok"] is False
    for rel in doc.CONTRACT_GROUPS["qwen-single-han.b64"]:
        shutil.copyfile(REPO_ROOT / rel, fake_repo / rel)

    pol_path = fake_repo / "plugins/dsh-continuity/src/_contracts/policy.json"
    pol_path.write_text('{"continuity":{"workFocusTtlMs":14400000}}\n', encoding="utf-8")
    c_pol = doc.check_contracts(fake_repo)
    assert c_pol["ok"] is False and c_pol["groups"]["policy.json"]["ok"] is False
    shutil.copyfile(REPO_ROOT / "plugins/dsh-continuity/src/_contracts/policy.json", pol_path)

    st_path = fake_repo / "runtime/sandbox_v2/_contracts/sqlite-stores.json"
    st_path.write_text('{"memory_v2":{"applicationId":0,"hex":"0x0"}}\n', encoding="utf-8")
    c_st = doc.check_contracts(fake_repo)
    assert c_st["ok"] is False and c_st["groups"]["sqlite-stores.json"]["ok"] is False

    # 4. P2-1d: All chunks excluded by vector_exclusions (expectedVectors == 0) must NOT trigger vectors_not_ready.
    db_ex, _ = _make_worker_db(tmp_path / "doc_excluded")
    model_root = _build_valid_model_root(tmp_path / "doc_models", setup)
    capsys.readouterr()
    with closing(connect(db_ex)) as conn:
        cid = conn.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0]
        with transaction(conn):
            conn.execute("INSERT OR REPLACE INTO vector_exclusions(chunk_id, reason, updated_at) VALUES(?, 'credential', '2026-12-25')", (cid,))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    assert doc.main(["--db", str(db_ex), "--model-root", str(model_root), "--json"]) == 0
    rep_ex = json.loads(capsys.readouterr().out)["checks"]["database"]
    assert rep_ex["ok"] is True and rep_ex["index_health"]["expectedVectors"] == 0

