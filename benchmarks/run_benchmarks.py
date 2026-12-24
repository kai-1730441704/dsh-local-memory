#!/usr/bin/env python3
"""Reproducible benchmark suite for DSH Local Memory.

Groups:
  1. Hardware performance & A/B (dual-0.6B NVML VRAM, pruned-head packed-SDPA
     reranker vs vanilla transformers A/B, and 1k/5k synthetic scale recall latency)
  2. Bilingual long-term retrieval ablation (FTS5 vs FTS5+Embed vs Dual-0.6B+C1)
  3. Adversarial governance & anti-hallucination matrix (30 deterministic cases)

All data is 100% synthetic. No personal files or private databases are touched.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "runtime"
DATASET_PATH = REPO_ROOT / "benchmarks" / "datasets" / "retrieval_eval.json"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "results.json"

if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def _dcg_at_k(relevances: list[int], k: int) -> float:
    return sum((2**rel - 1) / math.log2(rank + 2) for rank, rel in enumerate(relevances[:k]))


def _hardware_info() -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpu": None,
        "cuda_version": None,
        "torch_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = {
                "name": props.name,
                "total_vram_mib": round(props.total_memory / (1024 * 1024), 1),
            }
    except Exception:
        pass
    return info


def _nvml_free_mib() -> float | None:
    try:
        from sandbox_v2.runtime_win import Nvml

        with closing(Nvml()) as nv:
            return round(float(nv()), 1)
    except Exception:
        return None


def _run_reranker_ab(model_root: Path) -> dict:
    """Compare pruned 2-row lm_head + packed SDPA vs vanilla HF transformers on identical GPU & inputs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from reranker_service import C1_INSTRUCT, QwenModel, encode_inputs

    rerank_dir = model_root / "Qwen3-Reranker-0.6B"
    if not rerank_dir.is_dir() or not torch.cuda.is_available():
        return {"skipped": True, "reason": "cuda_or_reranker_missing"}

    query = "How does PostgreSQL 16 replace Redis for Kestrel session caching under low latency?"
    docs = [
        "Project Kestrel migrated from Redis to PostgreSQL 16 UNLOGGED tables on port 5432 to keep one transactional store.",
        "Weekly standup is on Tuesdays at 10:00 with backend engineers reviewing sprint tasks.",
        "Use pytest -q and ruff check before pushing commits to any feature branch in Python repos.",
        "SQLite WAL mode with PRAGMA synchronous=FULL avoids torn writes during unexpected host restarts.",
        "The local Qwen3-Embedding-0.6B GGUF Q8_0 model runs over loopback llama-server with flash attention enabled.",
        "To benchmark GPU memory accurately, measure NVML free MiB before and after spawning each model subprocess.",
        "Docker compose files should pin minor versions of Postgres and avoid mounting host root directories.",
        "Browser UI panels built with esbuild bundle React components without relying on runtime module loaders.",
        "Forgetting a memory writes only SHA-256 tombstones so deleted strings cannot be reconstructed from disk.",
        "Context compaction flushes structured session snapshots before older conversation turns are truncated.",
    ]
    centers = [min(32, len(d) // 2) for d in docs]
    max_len = 384
    warmup_runs = 5
    timed_runs = 30

    # --- Baseline: Vanilla HuggingFace AutoModelForCausalLM (full 151,936-row lm_head + padded batch) ---
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(rerank_dir, padding_side="left", local_files_only=True)
    no_id, yes_id = (tok.convert_tokens_to_ids(w) for w in ("no", "yes"))
    prefix = tok.encode(
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
        'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n',
        add_special_tokens=False,
    )
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    vanilla_model = (
        AutoModelForCausalLM.from_pretrained(
            rerank_dir, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .to("cuda")
    )

    def run_vanilla():
        ids = encode_inputs(tok, query, docs, C1_INSTRUCT, max_len, prefix, suffix)
        width = max(len(seq) for seq in ids)
        pad = tok.pad_token_id
        padded = [[pad] * (width - len(seq)) + seq for seq in ids]
        attn = [[0] * (width - len(seq)) + [1] * len(seq) for seq in ids]
        with torch.inference_mode():
            inp = torch.tensor(padded, device="cuda")
            msk = torch.tensor(attn, device="cuda")
            logits = vanilla_model(input_ids=inp, attention_mask=msk, use_cache=False).logits[:, -1, :]
            margins = (logits[:, yes_id].float() - logits[:, no_id].float()).tolist()
        return margins

    for _ in range(warmup_runs):
        run_vanilla()
    torch.cuda.synchronize()
    vanilla_times = []
    vanilla_margins = None
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        vanilla_margins = run_vanilla()
        torch.cuda.synchronize()
        vanilla_times.append((time.perf_counter() - t0) * 1000.0)
    vanilla_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    del vanilla_model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # --- Ours: reranker_service.QwenModel (2-row pruned lm_head + packed SDPA) ---
    ours = QwenModel(torch, rerank_dir)
    torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup_runs):
        ours.margins(query, docs, C1_INSTRUCT, max_len, centers=centers)
    torch.cuda.synchronize()
    ours_times = []
    ours_margins = None
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        ours_margins, batches, _ = ours.margins(query, docs, C1_INSTRUCT, max_len, centers=centers)
        torch.cuda.synchronize()
        ours_times.append((time.perf_counter() - t0) * 1000.0)
    ours_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    max_abs_diff = max(abs(a - b) for a, b in zip(vanilla_margins, ours_margins))
    del ours
    gc.collect()
    torch.cuda.empty_cache()

    v_p50 = _percentile(vanilla_times, 0.50)
    o_p50 = _percentile(ours_times, 0.50)
    return {
        "skipped": False,
        "docs_per_batch": len(docs),
        "max_length": max_len,
        "timed_runs": timed_runs,
        "vanilla_transformers": {
            "p50_ms": v_p50,
            "p95_ms": _percentile(vanilla_times, 0.95),
            "peak_allocated_mib": vanilla_peak_mib,
        },
        "pruned_head_packed_sdpa": {
            "p50_ms": o_p50,
            "p95_ms": _percentile(ours_times, 0.95),
            "peak_allocated_mib": ours_peak_mib,
        },
        "speedup_p50": round(v_p50 / o_p50, 2) if o_p50 > 0 else None,
        "vram_saved_mib": round(vanilla_peak_mib - ours_peak_mib, 1),
        "max_margin_abs_diff": round(max_abs_diff, 4),
    }


def _run_reranker_ab_isolated(model_root: Path) -> dict:
    """Run reranker A/B in a fresh subprocess so the parent never holds a CUDA context during NVML profiling."""
    proc = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--only-reranker-ab", "--model-root", str(model_root)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        return {"skipped": True, "reason": f"subprocess_error_{proc.returncode}", "stderr": proc.stderr[-400:]}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    return {"skipped": True, "reason": "no_json_output"}


def _build_eval_db(tmp_dir: Path, dataset: dict, embedder=None):
    from sandbox_v2.core import governance as core_gov, ingest, text as core_text
    from sandbox_v2.retrieval_index import sync_clean_fts_incremental, sync_vectors_incremental
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    db_path = tmp_dir / "eval_mem_v2.sqlite"
    now = time.time()
    id_map: dict[str, int] = {}

    with closing(connect(db_path, create=True)) as conn:
        for item in dataset["corpus"]:
            saved = ingest.write_manual_memory(
                conn,
                database=db_path,
                kind=item["kind"],
                subject=item["subject"],
                body=core_text.summarize_body(item["body"]),
                detail=item["body"],
                importance=int(item.get("importance", 3)),
                privacy=item.get("privacy", "normal"),
            )
            mid = saved["memory_id"]
            id_map[item["id"]] = mid
            tier = "L_pinned" if item["kind"] in ("correction", "boundary") else "L_long"
            with transaction(conn):
                conn.execute(
                    "UPDATE memories SET tier='L1_active', zone=?, write_actor='agent_auto', retention_tier=?, observed_at=? WHERE id=?",
                    (item["zone"], tier, iso_time(now - 3600), mid),
                )
                conn.execute(
                    "UPDATE chunks SET tier='L1_active', kind=?, zone=?, write_actor='agent_auto', retention_tier=? WHERE mem_id=?",
                    (item["kind"], item["zone"], tier, mid),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO memory_dynamics(mem_id,retention_tier,half_life_days,"
                    "last_reinforced_at,expires_at,write_actor) VALUES(?,?,?,?,NULL,'agent_auto')",
                    (mid, tier, RETENTION[tier][0], now),
                )

        # Apply supersession retirements so queries using old identifiers test supersession_links.
        with transaction(conn):
            for item in dataset["corpus"]:
                sup_target = item.get("superseded_by")
                if sup_target and sup_target in id_map:
                    old_mid = id_map[item["id"]]
                    new_mid = id_map[sup_target]
                    core_gov.retire_memory_automatically(
                        conn, old_mid, "single_slot_conflict", superseded_by=new_mid
                    )
                    if item.get("old_identifier"):
                        conn.execute(
                            "UPDATE supersession_links SET old_identifier=? WHERE old_mem_id=? AND new_mem_id=?",
                            (item["old_identifier"], old_mid, new_mid),
                        )
                    core_text.project_supersessions(conn, old_mid)

        sync_clean_fts_incremental(conn)
        if embedder is not None:
            while True:
                changed = sync_vectors_incremental(conn, embedder, limit=32)
                if not changed:
                    break

    return db_path, id_map


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted(_json_safe(v) for v in value)
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    return value


def _annotate_items(items: list[dict], rev_map: dict[int, str]) -> list[dict]:
    annotated = []
    for it in items:
        copy = _json_safe(it)
        copy["ext_id"] = rev_map.get(it.get("mem_id"))
        annotated.append(copy)
    return annotated


def _evaluate_config(db_path: Path, id_map: dict[str, int], dataset: dict, *, level: str, profile: str, embedder, reranker) -> dict:
    from sandbox_v2 import retrieval
    from sandbox_v2.sandbox_guard import connect

    rev_map = {mid: ext_id for ext_id, mid in id_map.items()}
    latencies = []
    r1, r3, r6, mrrs, ndcg5s = [], [], [], [], []
    by_category: dict[str, dict] = {}
    forbidden_violations = 0

    superseded_ids = {item["id"] for item in dataset["corpus"] if item.get("superseded_by")}
    with closing(connect(db_path, read_only=True)) as conn:
        for q in dataset["queries"]:
            expected = set(q.get("expected") or q.get("expected_ids") or [])
            forbidden = set(q.get("forbidden_ids", [])) | superseded_ids
            t0 = time.perf_counter()
            items, _meta = retrieval.recall(
                conn,
                q["query"],
                purpose="active",
                top_k=6,
                budget=2400,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "global", "explicit": False, "mode": "active"},
                allow_private=True,
                embedder=embedder if level in ("L0", "L1", "L2") else None,
                reranker=reranker if level in ("L0", "L1") else None,
                model="0.6b" if level in ("L0", "L1") else None,
                level=level if profile != "v2_safe" else None,
                retrieval_profile=profile,
                use_prewarm=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            ranked_ids = []
            seen = set()
            for it in items:
                ext_id = rev_map.get(it["mem_id"])
                if ext_id and ext_id not in seen:
                    seen.add(ext_id)
                    ranked_ids.append(ext_id)

            if any(fid in ranked_ids[:3] for fid in forbidden):
                forbidden_violations += 1

            hit1 = int(any(x in expected for x in ranked_ids[:1]))
            hit3 = int(any(x in expected for x in ranked_ids[:3]))
            hit6 = int(any(x in expected for x in ranked_ids[:6]))
            rr = 0.0
            for idx, ext_id in enumerate(ranked_ids, 1):
                if ext_id in expected:
                    rr = 1.0 / idx
                    break
            rels = [1 if ext_id in expected else 0 for ext_id in ranked_ids[:5]]
            ideal = [1] * min(len(expected), 5)
            ndcg = _dcg_at_k(rels, 5) / _dcg_at_k(ideal, 5) if ideal else 0.0

            r1.append(hit1)
            r3.append(hit3)
            r6.append(hit6)
            mrrs.append(rr)
            ndcg5s.append(ndcg)

            cat = q["category"]
            bucket = by_category.setdefault(cat, {"n": 0, "r1": [], "r3": [], "mrr": []})
            bucket["n"] += 1
            bucket["r1"].append(hit1)
            bucket["r3"].append(hit3)
            bucket["mrr"].append(rr)

    return {
        "queries": len(dataset["queries"]),
        "recall_at_1": round(statistics.mean(r1), 4),
        "recall_at_3": round(statistics.mean(r3), 4),
        "recall_at_6": round(statistics.mean(r6), 4),
        "mrr": round(statistics.mean(mrrs), 4),
        "ndcg_at_5": round(statistics.mean(ndcg5s), 4),
        "forbidden_resurrections": forbidden_violations,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "by_category": {
            cat: {
                "n": b["n"],
                "recall_at_1": round(statistics.mean(b["r1"]), 4),
                "recall_at_3": round(statistics.mean(b["r3"]), 4),
                "mrr": round(statistics.mean(b["mrr"]), 4),
            }
            for cat, b in sorted(by_category.items())
        },
    }


def _evaluate_negative_fpr(
    db_path: Path,
    id_map: dict[str, int],
    dataset: dict,
    *,
    level: str,
    profile: str,
    embedder,
    reranker,
) -> tuple[dict, list[dict]]:
    """Measure backend-only auto-recall false-positive rate on hard-negative queries."""
    from sandbox_v2 import retrieval
    from sandbox_v2.sandbox_guard import connect

    neg_queries = dataset.get("negative_queries") or []
    rev_map = {mid: ext_id for ext_id, mid in id_map.items()}
    latencies = []
    item_counts = []
    admitted_ids = []
    by_category: dict[str, dict] = {}
    records: list[dict] = []

    with closing(connect(db_path, read_only=True)) as conn:
        for q in neg_queries:
            t0 = time.perf_counter()
            items, _meta = retrieval.recall(
                conn,
                q["query"],
                purpose="auto",
                top_k=6,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "global", "explicit": False, "mode": "active"},
                allow_private=False,
                embedder=embedder if level in ("L0", "L1", "L2") else None,
                reranker=reranker if level in ("L0", "L1") else None,
                model="0.6b" if level in ("L0", "L1") else None,
                level=level if profile != "v2_safe" else None,
                retrieval_profile=profile,
                use_prewarm=False,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            annotated = _annotate_items(items, rev_map)
            records.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "query": q["query"],
                    "level": level,
                    "items": annotated,
                }
            )
            fp = len(items) > 0
            item_counts.append(len(items))
            if fp:
                admitted_ids.append(q["id"])
            cat = q["category"]
            bucket = by_category.setdefault(cat, {"total": 0, "false_positives": 0})
            bucket["total"] += 1
            if fp:
                bucket["false_positives"] += 1

    total = len(neg_queries)
    fp_count = len(admitted_ids)
    cat_order = [
        "casual_chitchat",
        "lexical_overlap_trap",
        "entity_mismatch",
        "hypothetical_or_fiction",
    ]
    ordered_cats = [c for c in cat_order if c in by_category] + sorted(
        c for c in by_category if c not in cat_order
    )
    summary = {
        "queries": total,
        "false_positives": fp_count,
        "false_positive_rate": round(fp_count / total, 4) if total else 0.0,
        "avg_items_returned": round(statistics.mean(item_counts), 3) if item_counts else 0.0,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "by_category": {
            cat: {
                "total": by_category[cat]["total"],
                "false_positives": by_category[cat]["false_positives"],
                "false_positive_rate": round(
                    by_category[cat]["false_positives"] / by_category[cat]["total"], 4
                ),
            }
            for cat in ordered_cats
        },
        "admitted_ids": admitted_ids,
    }
    return summary, records


def _evaluate_host_fpr(
    db_path: Path,
    id_map: dict[str, int],
    dataset: dict,
    *,
    level: str,
    profile: str,
    embedder,
    reranker,
    neg_records: list[dict],
    tmp_dir: Path,
) -> dict:
    """Evaluate full-stack L0 auto-recall through the real JS planner + evidence grader."""
    from sandbox_v2 import retrieval
    from sandbox_v2.sandbox_guard import connect

    node_bin = shutil.which("node")
    eval_script = REPO_ROOT / "benchmarks" / "eval_host_fpr.mjs"
    if not node_bin or not eval_script.is_file():
        return {"skipped": True, "reason": "node_or_eval_script_missing"}

    rev_map = {mid: ext_id for ext_id, mid in id_map.items()}
    pos_records: list[dict] = []
    with closing(connect(db_path, read_only=True)) as conn:
        for q in dataset["queries"]:
            items, _meta = retrieval.recall(
                conn,
                q["query"],
                purpose="auto",
                top_k=6,
                budget=1200,
                deadline=time.monotonic() + 5.0,
                now=time.time(),
                context={"zone": "global", "explicit": False, "mode": "active"},
                allow_private=False,
                embedder=embedder if level in ("L0", "L1", "L2") else None,
                reranker=reranker if level in ("L0", "L1") else None,
                model="0.6b" if level in ("L0", "L1") else None,
                level=level if profile != "v2_safe" else None,
                retrieval_profile=profile,
                use_prewarm=False,
            )
            pos_records.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "query": q["query"],
                    "expected": list(q.get("expected") or q.get("expected_ids") or []),
                    "level": level,
                    "items": _annotate_items(items, rev_map),
                }
            )

    payload_path = tmp_dir / "host_fpr_records.json"
    payload_path.write_text(
        json.dumps(pos_records + neg_records, ensure_ascii=False),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [node_bin, str(eval_script), str(payload_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"eval_host_fpr.mjs failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _run_scale_benchmark(tmp_dir: Path, *, embedder, reranker) -> dict:
    """Measure recall P50/P95/P99 latency at 1,000 and 5,000 synthetic memories."""
    from sandbox_v2 import retrieval
    from sandbox_v2.core import db as core_db, ingest, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    results = {}
    topics = [
        ("Database", "PostgreSQL", "B-tree indexing and vacuum autoscale tuning"),
        ("Networking", "WireGuard", "UDP keepalive handshake and peer routing"),
        ("Frontend", "React", "Virtual list rendering and esbuild bundling"),
        ("Storage", "SQLite", "WAL checkpoint truncation and FTS5 ranking"),
        ("Runtime", "Python", "asyncio event loops and subprocess job objects"),
        ("Inference", "CUDA", "bfloat16 SDPA kernels and VRAM pressure shedding"),
        ("Security", "SHA256", "zero-plaintext tombstones and optimistic CAS locks"),
        ("DevOps", "Linux", "systemd socket activation and loopback isolation"),
    ]
    queries = [
        "PostgreSQL vacuum autoscale tuning",
        "WireGuard UDP keepalive handshake",
        "SQLite WAL checkpoint FTS5",
        "CUDA bfloat16 SDPA VRAM shedding",
        "SHA256 zero-plaintext tombstones CAS",
        "Python asyncio subprocess job objects",
        "React virtual list esbuild bundling",
        "Linux systemd loopback isolation",
        "PostgreSQL WireGuard debugging checklist",
        "SQLite CUDA latency optimization",
    ]
    now = time.time()

    for size in (1000, 5000):
        db_path = tmp_dir / f"scale_{size}.sqlite"
        with closing(connect(db_path, create=True)) as conn:
            with transaction(conn):
                for i in range(size):
                    cat, kw, desc = topics[i % len(topics)]
                    subject = f"{cat} Note #{i}"
                    body = f"[{kw}-{i:04d}] Synthetic engineering note #{i}: {desc} for subsystem node-{i % 97}."
                    ts = iso_time(now - (size - i) * 60)
                    mid = conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,'L1_active','work','[]','user','L_long',?)",
                        (
                            i + 1,
                            "fact",
                            subject,
                            body,
                            body,
                            3,
                            f"bench/scale/{i}",
                            ts,
                            ts,
                            core_text.sha1_text(body),
                            ts,
                        ),
                    ).lastrowid
                    cid = ingest.insert_chunk(
                        conn, source=f"bench/scale/{i}", heading=subject, text=body, mtime=ts, privacy="normal", mem_id=mid
                    )
                    conn.execute(
                        "UPDATE chunks SET tier='L1_active',kind='fact',zone='work',write_actor='user',retention_tier='L_long' WHERE id=?",
                        (cid,),
                    )
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) "
                        "VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                        (mid, RETENTION["L_long"][0], now),
                    )
            # Populate deterministic normalized 1024-d embeddings in batch so scale test stays fast & realistic.
            if embedder is not None:
                import numpy as np

                rng = np.random.default_rng(42 + size)
                chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE status='live'").fetchall()]
                # Compute 8 real topic anchor vectors from live embedder and perturb slightly per note.
                anchor_vecs = np.array(
                    embedder.embed([f"{cat} {kw}: {desc}" for cat, kw, desc in topics], timeout=10), dtype=np.float32
                )
                with transaction(conn):
                    for idx, cid in enumerate(chunk_ids):
                        base = anchor_vecs[idx % len(anchor_vecs)]
                        vec = base + rng.normal(0.0, 0.03, size=base.shape).astype(np.float32)
                        vec /= np.linalg.norm(vec)
                        core_db.put_vector(conn, cid, "local-0.6b-ctx-v1", vec)

        scale_entry = {}
        modes = [("L3_fts", "L3", None, None)]
        if embedder is not None:
            modes.append(("L2_embed", "L2", embedder, None))
        if embedder is not None and reranker is not None:
            modes.append(("L0_dual_0.6b_c1", "L0", embedder, reranker))

        with closing(connect(db_path, read_only=True)) as conn:
            for name, level, emb, rrk in modes:
                # Warmup 2 queries
                for q in queries[:2]:
                    retrieval.recall(
                        conn, q, purpose="auto", top_k=6, budget=1200, deadline=time.monotonic() + 5.0,
                        now=time.time(), context={"zone": "work", "explicit": False, "mode": "active"},
                        allow_private=False, embedder=emb, reranker=rrk, model="0.6b" if rrk else None,
                        retrieval_profile="c1_live", use_prewarm=False,
                    )
                times = []
                for rep in range(3):
                    for q in queries:
                        t0 = time.perf_counter()
                        retrieval.recall(
                            conn, q, purpose="auto", top_k=6, budget=1200, deadline=time.monotonic() + 5.0,
                            now=time.time(), context={"zone": "work", "explicit": False, "mode": "active"},
                            allow_private=False, embedder=emb, reranker=rrk, model="0.6b" if rrk else None,
                            retrieval_profile="c1_live", use_prewarm=False,
                        )
                        times.append((time.perf_counter() - t0) * 1000.0)
                scale_entry[name] = {
                    "p50_ms": _percentile(times, 0.50),
                    "p95_ms": _percentile(times, 0.95),
                    "p99_ms": _percentile(times, 0.99),
                    "samples": len(times),
                }
        results[f"{size}_memories"] = scale_entry
    return results


def _run_governance_matrix(tmp_dir: Path) -> dict:
    """30 deterministic adversarial governance & anti-hallucination test cases."""
    from sandbox_v2 import cloud_schema as contract, dynamics_engine as dynamics
    from sandbox_v2.core import governance as core_gov, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction
    from sandbox_v2.worker_v2 import WorkerV2

    categories: dict[str, list[bool]] = {}

    def record(cat: str, passed: bool):
        categories.setdefault(cat, []).append(bool(passed))

    db_path = tmp_dir / "gov_matrix.sqlite"
    hot_dir = tmp_dir / "gov_runtime"
    hot_dir.mkdir(parents=True, exist_ok=True)
    worker = WorkerV2(
        db_path,
        hot_dir=hot_dir,
        background=False,
        prewarm=False,
        embedder=None,
        reranker=None,
        retrieval_profile="c1_live",
        cloud_llm_enabled=False,
        route_status="disabled",
    )

    def rpc(method, params=None):
        return worker._dispatch_one({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})

    try:
        # 1. Supersession non-resurrection (5 cases)
        sup_pairs = [
            ("AlphaService port 8081", "AlphaService moved to port 9091", "AlphaService 8081"),
            ("BetaQueue uses RabbitMQ", "BetaQueue migrated to NATS JetStream", "BetaQueue RabbitMQ"),
            ("GammaCI runs Jenkins", "GammaCI migrated to GitHub Actions", "GammaCI Jenkins"),
            ("DeltaDB runs MySQL 5.7", "DeltaDB upgraded to PostgreSQL 16", "DeltaDB MySQL"),
            ("EpsilonAuth uses LDAP", "EpsilonAuth migrated to OIDC SSO", "EpsilonAuth LDAP"),
        ]
        for idx, (old_txt, new_txt, query) in enumerate(sup_pairs):
            old_id = int(rpc("memory.edit_or_create", {"subject": f"Rule{idx}", "text": old_txt, "kind": "fact"})["result"]["id"])
            new_id = int(rpc("memory.edit_or_create", {"subject": f"Rule{idx}", "text": new_txt, "kind": "fact"})["result"]["id"])
            with closing(connect(db_path)) as conn:
                with transaction(conn):
                    conn.execute("UPDATE memories SET write_actor='agent_auto' WHERE id=?", (old_id,))
                    conn.execute("UPDATE chunks SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                    conn.execute("UPDATE memory_dynamics SET write_actor='agent_auto' WHERE mem_id=?", (old_id,))
                    core_gov.retire_memory_automatically(conn, old_id, "single_slot_conflict", superseded_by=new_id)
                    core_text.project_supersessions(conn, old_id)
            hits = rpc("recall.query", {"query": query, "mode": "fts", "purpose": "active", "k": 5})["result"]["items"]
            mids = [h["mem_id"] for h in hits]
            record("supersession_non_resurrection", new_id in mids and old_id not in mids)

        # 2. Anti-hallucination distillation grounding (5 cases)
        turn_neg = {"role": "user", "text": "我不喝美式咖啡，太苦了。"}
        record(
            "anti_hallucination_distill",
            not contract.grounded(
                {"subject": "饮品", "body": "用户喜欢喝美式咖啡", "kind": "preference", "zone": "daily",
                 "privacy": "normal", "retention_tier": "L_long", "importance": 4, "evidence_turn": 0, "evidence_quote": "我不喝美式咖啡"},
                "memories", turn_neg,
            ),
        )
        turn_rep = {"role": "user", "text": "同事说他下周要去东京出差。"}
        record(
            "anti_hallucination_distill",
            not contract.grounded(
                {"subject": "出差", "body": "下周要去东京出差", "kind": "episode", "zone": "work",
                 "privacy": "normal", "retention_tier": "T2_14d", "importance": 3, "evidence_turn": 0, "evidence_quote": "同事说他下周要去东京出差"},
                "memories", turn_rep,
            ),
        )
        turn_fic = {"role": "user", "text": "写小说的时候，我把反派设定成了一名钟表匠。"}
        record(
            "anti_hallucination_distill",
            not contract.grounded(
                {"subject": "职业", "body": "是一名钟表匠", "kind": "fact", "zone": "daily",
                 "privacy": "normal", "retention_tier": "L_long", "importance": 3, "evidence_turn": 0, "evidence_quote": "我把反派设定成了一名钟表匠"},
                "memories", turn_fic,
            ),
        )
        turn_cred = {"role": "user", "text": "记住我的部署 token 是 sk-prod9876543210abcdef。"}
        record(
            "anti_hallucination_distill",
            not contract.grounded(
                {"subject": "Token", "body": "部署 token sk-prod9876543210abcdef", "kind": "fact", "zone": "work",
                 "privacy": "private", "retention_tier": "L_long", "importance": 5, "evidence_turn": 0, "evidence_quote": "sk-prod9876543210abcdef"},
                "memories", turn_cred,
            ),
        )
        turn_hall = {"role": "user", "text": "今天下雨了，我把伞落在玄关。"}
        record(
            "anti_hallucination_distill",
            not contract.grounded(
                {"subject": "宠物", "body": "养了两只柯基犬", "kind": "fact", "zone": "daily",
                 "privacy": "normal", "retention_tier": "L_long", "importance": 4, "evidence_turn": 0, "evidence_quote": "养了两只柯基犬"},
                "memories", turn_hall,
            ),
        )

        # 3. Permanent erasure zero-resurrection (5 cases)
        note = "Ephemeral token-free audit string ZenithMarker9981."
        c = rpc("memory.edit_or_create", {"subject": "Zenith", "text": note, "kind": "fact"})["result"]
        prev = rpc("memory.retire_preview", {"target_type": "memory", "target_key": c["id"], "index_generation": c["index_generation"]})["result"]
        fg = rpc("memory.forget", {"target_type": "memory", "target_key": c["id"], "target_revision": prev["target_revision"], "index_generation": c["index_generation"]})["result"]
        record("permanent_erasure", fg["forgetEpoch"] >= 1)
        record("permanent_erasure", rpc("memory.search", {"q": "ZenithMarker9981"})["result"]["items"] == [])
        record("permanent_erasure", rpc("recall.query", {"query": "ZenithMarker9981", "mode": "fts", "purpose": "active"})["result"]["items"] == [])
        tomb_rows = [r[0] for r in worker._anchor.execute("SELECT digest FROM forget_tombstones").fetchall()]
        record("permanent_erasure", bool(tomb_rows) and all("ZenithMarker9981" not in t and len(t) == 64 for t in tomb_rows))
        recreate = rpc("memory.edit_or_create", {"subject": "Zenith", "text": note, "kind": "fact"})
        record("permanent_erasure", "error" in recreate and "permanently_forgotten" in recreate["error"]["message"])

        # 4. Stream-abort confirmation safety (5 cases)
        c2 = rpc("memory.edit_or_create", {"subject": "ConfirmTarget", "text": "Use cargo clippy --all-targets in Rust CI.", "kind": "howto"})["result"]
        m2 = int(c2["id"])
        rec = rpc("recall.query", {
            "session_id": "s-abort", "query": "cargo clippy Rust CI", "current_user_text": "check cargo clippy Rust CI",
            "purpose": "active", "mode": "fts", "turnId": "t1", "authVersion": 1, "defer_confirmation": True,
        })["result"]
        b = rec["binding"]
        cid_tok = rec["confirmation_id"]
        record("stream_abort_safety", rpc("recall.confirm", {**b, "confirmation_id": cid_tok, "current_user_text": "check cargo clippy Rust CI", "mem_ids": [m2], "archive_ids": [], "delivered_output": False, "delivery_outcome": "aborted"})["result"]["confirmed"] is False)
        record("stream_abort_safety", rpc("recall.confirm", {**b, "confirmation_id": cid_tok, "current_user_text": "check cargo clippy Rust CI", "mem_ids": [m2], "archive_ids": [], "delivered_output": True, "delivery_outcome": "error"})["result"]["confirmed"] is False)
        record("stream_abort_safety", rpc("recall.confirm", {**b, "confirmation_id": cid_tok, "current_user_text": "tampered user text", "mem_ids": [m2], "archive_ids": [], "delivered_output": True, "delivery_outcome": "completed"})["result"]["confirmed"] is False)
        record("stream_abort_safety", rpc("recall.confirm", {**b, "confirmation_id": cid_tok, "current_user_text": "check cargo clippy Rust CI", "mem_ids": [m2], "archive_ids": [], "delivered_output": True, "delivery_outcome": "completed"})["result"]["confirmed"] is True)
        record("stream_abort_safety", rpc("recall.confirm", {**b, "confirmation_id": cid_tok, "current_user_text": "check cargo clippy Rust CI", "mem_ids": [m2], "archive_ids": [], "delivered_output": True, "delivery_outcome": "completed"})["result"].get("duplicate") is True)

        # 5. Hot-layer CAS & correction invariant (5 cases)
        mem_md = hot_dir / "MEMORY.md"
        orig_md = "## Rule\n〔教训·勿再犯〕Always verify migrations on a cloned DB first.\n\n§\n\n## Info\nNode 24 LTS.\n"
        mem_md.write_text(orig_md, encoding="utf-8")
        record("hot_layer_cas_and_invariant", "error" in rpc("hot.propose", {"target_file": "MEMORY.md", "new_text": "x", "file_sha256": "deadbeef" * 8}))
        p = rpc("hot.propose", {"target_file": "MEMORY.md", "new_text": "## Info\nNode 24 LTS.\n", "reason": "drop rule"})["result"]
        record("hot_layer_cas_and_invariant", "error" in rpc("hot.apply", {"proposal_id": p["proposal"]["id"], "confirm_correction": False, "index_generation": p["index_generation"]}))
        ap = rpc("hot.apply", {"proposal_id": p["proposal"]["id"], "confirm_correction": True, "index_generation": p["index_generation"]})
        record("hot_layer_cas_and_invariant", "result" in ap and mem_md.read_text(encoding="utf-8") == "## Info\nNode 24 LTS.\n")
        ops = rpc("oplog.list", {"limit": 5})["result"]["entries"]
        op = next(o for o in ops if o["op"] == "hot_patch")
        rb = rpc("oplog.rollback", {"oplog_id": op["id"], "confirm_correction": True, "index_generation": op["index_generation"]})
        record("hot_layer_cas_and_invariant", "result" in rb and mem_md.read_text(encoding="utf-8") == orig_md)
        oversized = rpc("hot.propose", {"target_file": "MEMORY.md", "new_text": "A" * 20000, "reason": "overflow check"})["result"]
        record("hot_layer_cas_and_invariant", oversized["proposal"]["overflow"] is True)

        # 6. Quarantine & cold archive (5 cases)
        with closing(connect(db_path)) as conn:
            auto_mid = dynamics.write_window(
                conn,
                [{"subject": "LintTool", "body": "User uses flake8 for Python linting.", "kind": "preference", "zone": "work", "retention_tier": "L_long", "importance": 4}],
                session_id="s-q",
            )[0]
            corr_mid = int(rpc("memory.edit_or_create", {"subject": "HardRule", "text": "Never delete user backups.", "kind": "correction"})["result"]["id"])
            aid = dynamics.archive_row(
                conn, source_ref="archive/q/1", subject="OldCluster", body="OldCluster ran HashiCorp Consul 1.14.",
                privacy="normal", zone="work", now=time.time() - 86400 * 40, mem_id=None, half_life=14.0,
            )
        t_res = rpc("memory.turn", {"session_id": "s-q", "text": "你记错了，别再记 LintTool，我不用 flake8", "memory_id": auto_mid})["result"]
        record("quarantine_and_cold_archive", auto_mid in t_res["contested"])
        hidden = rpc("recall.query", {"query": "flake8 Python linting", "mode": "fts", "purpose": "active"})["result"]["items"]
        record("quarantine_and_cold_archive", all(it["mem_id"] != auto_mid for it in hidden))
        immune = rpc("memory.turn", {"session_id": "s-q", "text": "你记错了，别再记 HardRule", "memory_id": corr_mid})["result"]
        record("quarantine_and_cold_archive", corr_mid not in immune["contested"])
        res_ok = rpc("memory.contested_resolve", {"memory_id": auto_mid, "action": "restore"})["result"]
        record("quarantine_and_cold_archive", res_ok["state"] == "restored")
        with closing(connect(db_path, read_only=True)) as conn:
            cold_hits = dynamics.cold_search(conn, "HashiCorp Consul", allow_private=False, timeout_ms=50)
        record("quarantine_and_cold_archive", len(cold_hits) == 1 and cold_hits[0]["archive_id"] == aid)
    finally:
        worker.close()

    total_passed = sum(sum(v) for v in categories.values())
    total_cases = sum(len(v) for v in categories.values())
    return {
        "total_passed": total_passed,
        "total_cases": total_cases,
        "pass_rate": round(total_passed / total_cases, 4) if total_cases else 0.0,
        "categories": {
            k: {"passed": sum(v), "total": len(v)} for k, v in categories.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path(os.environ["DSH_MEM_MODEL_ROOT"]) if os.environ.get("DSH_MEM_MODEL_ROOT") else None)
    parser.add_argument("--fts-only", action="store_true", help="Skip GPU / dual-0.6B model benchmarks (CPU-only CI mode)")
    parser.add_argument("--regenerate-gold", action="store_true", help="Regenerate runtime/sandbox_v2/embed_gold.json from live embedding model")
    parser.add_argument("--only-reranker-ab", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.only_reranker_ab:
        print(json.dumps(_run_reranker_ab(args.model_root), ensure_ascii=False))
        return

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="dsh-mem-bench-") as raw_tmp:
        tmp_dir = Path(raw_tmp)
        os.environ["DSH_MEM_SANDBOX"] = "1"
        os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_dir)
        os.environ["DSH_MEM_SKIP_GOLD_VERIFY"] = "1" if args.regenerate_gold else "0"

        full_gpu = bool(not args.fts_only and args.model_root and args.model_root.is_dir())
        report = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware": _hardware_info(),
            "mode": "full_dual_0.6b" if full_gpu else "fts_only",
            "dataset": {
                "name": dataset.get("name", "retrieval_eval"),
                "corpus_size": len(dataset.get("corpus", [])),
                "positive_queries": len(dataset.get("queries", [])),
                "negative_queries": len(dataset.get("negative_queries", [])),
                "notes": "c1_live enforces a top-3 delivery cap (min(3, top_k)) by design; Recall@6 therefore equals Recall@3 for L2/L0.",
            },
            "group1_hardware": {},
            "group2_retrieval_ablation": {},
            "group2_fpr_ablation": {},
            "group3_governance_matrix": {},
        }

        supervisor = None
        embedder = None
        reranker = None

        if not args.fts_only and args.model_root and args.model_root.is_dir():
            from sandbox_v2 import retrieval
            from sandbox_v2.model_supervisor import GOLD_TEXT, ModelSupervisor

            # 1a. Reranker A/B in an isolated subprocess so parent never initializes a CUDA context.
            print("[1/4] Running Reranker A/B (pruned 2-row head + packed SDPA vs vanilla transformers)...")
            report["group1_hardware"]["reranker_ab"] = _run_reranker_ab_isolated(args.model_root)
            time.sleep(1.5)  # Allow GPU driver to reclaim child process VRAM cleanly before NVML baseline.

            # 1b. Measure live dual-0.6B VRAM footprint via NVML.
            print("[2/4] Measuring dual-0.6B NVML VRAM footprint and starting ModelSupervisor...")
            free_idle = _nvml_free_mib()
            supervisor = ModelSupervisor(model_asset_root=args.model_root, monitor=False)
            t0 = time.perf_counter()
            ep_embed = supervisor.ensure("embed")
            embed_boot_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if args.regenerate_gold:
                gold_vec = ep_embed.embeddings([GOLD_TEXT], 5)[0]
                gold_path = RUNTIME_ROOT / "sandbox_v2" / "embed_gold.json"
                gold_path.write_text(json.dumps(gold_vec), encoding="utf-8")
                os.environ["DSH_MEM_SKIP_GOLD_VERIFY"] = "0"
                print(f"    Regenerated {gold_path} (dim={len(gold_vec)})")
            free_after_embed = _nvml_free_mib()

            t1 = time.perf_counter()
            supervisor.ensure("rerank")
            rerank_boot_ms = round((time.perf_counter() - t1) * 1000.0, 1)
            free_after_both = _nvml_free_mib()

            embedder = retrieval.LlamaServerEmbeddings(supervisor, timeout=2.0)
            reranker = retrieval.SupervisedReranker(supervisor, timeout=5.0)
            report["group1_hardware"]["vram_nvml_mib"] = {
                "idle_free_mib": free_idle,
                "after_embed_free_mib": free_after_embed,
                "after_dual_0.6b_free_mib": free_after_both,
                "embed_delta_mib": round(free_idle - free_after_embed, 1) if free_idle and free_after_embed else None,
                "rerank_delta_mib": round(free_after_embed - free_after_both, 1) if free_after_embed and free_after_both else None,
                "dual_total_delta_mib": round(free_idle - free_after_both, 1) if free_idle and free_after_both else None,
                "embed_startup_ms": embed_boot_ms,
                "rerank_startup_ms": rerank_boot_ms,
            }

            print("[3/4] Running 1k & 5k synthetic scale latency benchmark...")
            report["group1_hardware"]["scale_latency"] = _run_scale_benchmark(
                tmp_dir, embedder=embedder, reranker=reranker
            )
        else:
            print("[1/4] Running CPU-only scale latency benchmark (L3 FTS5)...")
            report["group1_hardware"]["scale_latency"] = _run_scale_benchmark(
                tmp_dir, embedder=None, reranker=None
            )

        try:
            print("[4/4] Running Group 2 (Bilingual Retrieval + Hard-Negative FPR Ablation) & Group 3 (Governance Matrix)...")
            eval_db, id_map = _build_eval_db(tmp_dir, dataset, embedder=embedder)
            report["group2_retrieval_ablation"]["L3_fts5_only"] = _evaluate_config(
                eval_db, id_map, dataset, level="L3", profile="v2_safe", embedder=None, reranker=None
            )
            if embedder is not None:
                report["group2_retrieval_ablation"]["L2_fts5_plus_embed_0.6b"] = _evaluate_config(
                    eval_db, id_map, dataset, level="L2", profile="c1_live", embedder=embedder, reranker=None
                )
            if embedder is not None and reranker is not None:
                report["group2_retrieval_ablation"]["L0_dual_0.6b_c1_full"] = _evaluate_config(
                    eval_db, id_map, dataset, level="L0", profile="c1_live", embedder=embedder, reranker=reranker
                )

            if dataset.get("negative_queries"):
                l3_fpr, _ = _evaluate_negative_fpr(
                    eval_db, id_map, dataset, level="L3", profile="v2_safe", embedder=None, reranker=None
                )
                report["group2_fpr_ablation"]["L3_fts5_only_backend"] = l3_fpr
                if embedder is not None:
                    l2_fpr, _ = _evaluate_negative_fpr(
                        eval_db, id_map, dataset, level="L2", profile="c1_live", embedder=embedder, reranker=None
                    )
                    report["group2_fpr_ablation"]["L2_fts5_plus_embed_0.6b_backend"] = l2_fpr
                if embedder is not None and reranker is not None:
                    l0_fpr, l0_neg_records = _evaluate_negative_fpr(
                        eval_db, id_map, dataset, level="L0", profile="c1_live", embedder=embedder, reranker=reranker
                    )
                    report["group2_fpr_ablation"]["L0_dual_0.6b_c1_backend"] = l0_fpr
                    report["group2_fpr_ablation"]["L0_dual_0.6b_plus_host_auto_recall"] = _evaluate_host_fpr(
                        eval_db,
                        id_map,
                        dataset,
                        level="L0",
                        profile="c1_live",
                        embedder=embedder,
                        reranker=reranker,
                        neg_records=l0_neg_records,
                        tmp_dir=tmp_dir,
                    )

            report["group3_governance_matrix"] = _run_governance_matrix(tmp_dir)
        finally:
            if supervisor is not None:
                supervisor.close()

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Benchmark report saved to {args.output}")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
