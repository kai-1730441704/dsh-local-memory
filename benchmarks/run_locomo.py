#!/usr/bin/env python3
"""Official public LoCoMo (Long-Term Conversational Memory) retrieval benchmark for DSH Local Memory.

Evaluates DSH Local Memory on the Snap Research LoCoMo-10 dataset (10 long multi-session
conversations, ~5,882 turns, 1,986 QA items across 5 categories) without bundling the dataset
in this repository.

Usage:
  # Download locomo10.json to %TEMP%/dsh-locomo-cache/locomo10.json and run CPU-only FTS5 baseline:
  python -B benchmarks/run_locomo.py --download --fts-only

  # Run full Dual-0.6B GPU ablation (L3 FTS5 vs L2 Hybrid Embed-0.6B vs L0 Dual-0.6B + C1):
  python -B benchmarks/run_locomo.py --model-root /abs/path/to/models --output benchmarks/locomo_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import statistics
import sys
import tempfile
import time
import urllib.request
from contextlib import closing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "runtime"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEFAULT_DATASET = Path(tempfile.gettempdir()) / "dsh-locomo-cache" / "locomo10.json"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "locomo_results.json"

CATEGORY_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}
ANSWERABLE_CATEGORIES = (1, 2, 3, 4)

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


def _download_dataset(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    print(f"Downloading LoCoMo-10 dataset from {LOCOMO_URL} -> {dest} ...")
    req = urllib.request.Request(LOCOMO_URL, headers={"User-Agent": "dsh-local-memory-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    # Validate JSON before moving into place.
    parsed = json.loads(data.decode("utf-8"))
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Downloaded LoCoMo payload is not a non-empty JSON list")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    print(f"Downloaded {len(parsed)} conversations ({len(data) / (1024 * 1024):.2f} MiB).")


def _parse_evidence_ids(raw_evidence: list, valid_dia_ids: set[str]) -> set[str]:
    found: set[str] = set()
    for entry in raw_evidence or []:
        normalized = re.sub(r"D:(\d+:\d+)", r"D\1", str(entry))
        for match in re.findall(r"D\d+:\d+", normalized):
            if match in valid_dia_ids:
                found.add(match)
    return found


def _iter_sessions(conv: dict) -> list[tuple[int, str, list[dict]]]:
    sessions = []
    for key, val in conv.items():
        m = re.fullmatch(r"session_(\d+)", key)
        if m and isinstance(val, list):
            idx = int(m.group(1))
            dt = str(conv.get(f"session_{idx}_date_time") or "").strip()
            sessions.append((idx, dt, val))
    sessions.sort(key=lambda x: x[0])
    return sessions


def _batch_sync_vectors(conn, embedder, *, batch_size: int = 16) -> int:
    """Populate RAW and CTX shadow vectors in batches (falling back per-item on overflow)."""
    import numpy as np
    from sandbox_v2.core import db as core_db, text as core_text
    from sandbox_v2.retrieval_index import BACKENDS, CTX, _hash, sync_clean_fts_incremental, vector_text
    from sandbox_v2.schema import transaction

    sync_clean_fts_incremental(conn)
    rows = conn.execute(
        """SELECT d.backend, f.*, i.input_hash, v.dim
           FROM vector_dirty d
           JOIN retrieval_features f USING(chunk_id)
           JOIN chunks c ON c.id = d.chunk_id
           LEFT JOIN vector_inputs i ON i.chunk_id = d.chunk_id AND i.backend = d.backend
           LEFT JOIN vectors v ON v.chunk_id = d.chunk_id AND v.backend = d.backend
           WHERE d.backend IN (?, ?) AND c.source NOT LIKE 'skills/%'
             AND NOT EXISTS (SELECT 1 FROM vector_exclusions e WHERE e.chunk_id = d.chunk_id)
           ORDER BY d.backend, d.chunk_id""",
        BACKENDS,
    ).fetchall()

    jobs = []
    for row in rows:
        txt = vector_text(row, row["backend"], conn)
        digest = _hash(txt)
        if digest != row["input_hash"] or not row["dim"]:
            jobs.append((row, txt, digest))

    written = 0
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        texts = [item[1] for item in batch]
        try:
            vectors = embedder.embed(texts, timeout=30.0)
        except core_text.BackendUnavailable:
            vectors = []
            for single in texts:
                vectors.append(embedder.embed([single], timeout=15.0)[0])

        with transaction(conn):
            for (row, _txt, digest), raw_vec in zip(batch, vectors):
                cid = row["chunk_id"]
                be = row["backend"]
                vec = np.asarray(raw_vec, dtype="<f4")
                if vec.ndim != 1 or not np.isfinite(vec).all() or not np.linalg.norm(vec):
                    raise ValueError(f"Invalid embedding vector for chunk {cid}")
                core_db.put_vector(conn, cid, be, vec)
                conn.execute(
                    "INSERT OR REPLACE INTO vector_inputs VALUES(?,?,?,?,?)",
                    (cid, be, digest, digest if be == CTX else "", row["updated_at"]),
                )
                conn.execute("DELETE FROM vector_dirty WHERE chunk_id=? AND backend=?", (cid, be))
                written += 1

    return written


def _build_conversation_db(tmp_dir: Path, conv_idx: int, sample: dict, *, embedder) -> tuple[Path, dict[int, str], dict]:
    from sandbox_v2.core import ingest, security, text as core_text
    from sandbox_v2.retrieval_index import sync_clean_fts_incremental
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, iso_time, transaction

    db_path = tmp_dir / f"locomo_conv_{conv_idx:02d}.sqlite"
    conv = sample["conversation"]
    sessions = _iter_sessions(conv)
    now = time.time()

    rev_map: dict[int, str] = {}
    valid_dia_ids: set[str] = set()
    cred_guarded_turns = 0
    turns_with_caption = 0
    turn_counter = 0

    with closing(connect(db_path, create=True)) as conn:
        with transaction(conn):
            for sess_idx, session_date, turns in sessions:
                for turn in turns:
                    turn_counter += 1
                    dia_id = str(turn["dia_id"])
                    valid_dia_ids.add(dia_id)
                    speaker = str(turn.get("speaker") or "").strip()
                    raw_text = str(turn.get("text") or "").strip()
                    caption = str(turn.get("blip_caption") or "").strip()
                    if caption:
                        turns_with_caption += 1
                    body = f"[{dia_id}] ({session_date}) {speaker}: {raw_text}"
                    if caption:
                        body += f" [Photo: {caption}]"
                    subject = f"{speaker} ({session_date}) [{dia_id}]"
                    if security.contains_credential(body, subject):
                        cred_guarded_turns += 1

                    ts = iso_time(now - (10000 - turn_counter))
                    source = f"locomo/conv_{conv_idx:02d}/s{sess_idx:02d}/{dia_id}"
                    meta_json = json.dumps({"actor": speaker, "actor_src": "turn_speaker"}, ensure_ascii=False)
                    mid = conn.execute(
                        "INSERT INTO memories(id,kind,subject,body,detail,importance,source_path,source_kind,privacy,"
                        "created_at,updated_at,status,content_hash,meta,tier,zone,sub_zones,write_actor,retention_tier,observed_at) "
                        "VALUES(?,?,?,?,?,?,?,'manual','normal',?,?,'live',?,?,'L1_active','daily','[]','user','L_long',?)",
                        (
                            turn_counter,
                            "episode",
                            subject,
                            body,
                            body,
                            3,
                            source,
                            ts,
                            ts,
                            core_text.sha1_text(body),
                            meta_json,
                            ts,
                        ),
                    ).lastrowid
                    cid = ingest.insert_chunk(
                        conn,
                        source=source,
                        heading=subject,
                        text=body,
                        mtime=ts,
                        privacy="normal",
                        mem_id=mid,
                    )
                    conn.execute(
                        "UPDATE chunks SET tier='L1_active',kind='episode',zone='daily',write_actor='user',retention_tier='L_long' WHERE id=?",
                        (cid,),
                    )
                    conn.execute(
                        "INSERT INTO memory_dynamics(mem_id,retention_tier,half_life_days,last_reinforced_at,expires_at,write_actor) "
                        "VALUES(?, 'L_long', ?, ?, NULL, 'user')",
                        (mid, RETENTION["L_long"][0], now),
                    )
                    rev_map[mid] = dia_id

        sync_clean_fts_incremental(conn)
        vectors_written = _batch_sync_vectors(conn, embedder, batch_size=16) if embedder is not None else 0

    stats = {
        "turns": turn_counter,
        "sessions": len(sessions),
        "turns_with_caption": turns_with_caption,
        "credential_guarded_turns": cred_guarded_turns,
        "vectors_written": vectors_written,
        "valid_dia_ids": valid_dia_ids,
    }
    return db_path, rev_map, stats


def _summarize_mode(acc: dict) -> dict:
    by_cat = {}
    for cat_id in ANSWERABLE_CATEGORIES:
        cat_name = CATEGORY_NAMES[cat_id]
        b = acc["by_category"].get(cat_name, {"hit1": [], "hit3": [], "hit6": [], "ev_r3": [], "ev_r5": [], "mrr": []})
        n = len(b["hit1"])
        by_cat[cat_name] = {
            "n": n,
            "recall_at_1": round(statistics.mean(b["hit1"]), 4) if n else 0.0,
            "recall_at_3": round(statistics.mean(b["hit3"]), 4) if n else 0.0,
            "recall_at_6": round(statistics.mean(b["hit6"]), 4) if n else 0.0,
            "evidence_recall_at_3": round(statistics.mean(b["ev_r3"]), 4) if n else 0.0,
            "evidence_recall_at_5": round(statistics.mean(b["ev_r5"]), 4) if n else 0.0,
            "mrr": round(statistics.mean(b["mrr"]), 4) if n else 0.0,
        }

    total_n = len(acc["hit1"])
    return {
        "evaluated_qa": total_n,
        "recall_at_1": round(statistics.mean(acc["hit1"]), 4) if total_n else 0.0,
        "recall_at_3": round(statistics.mean(acc["hit3"]), 4) if total_n else 0.0,
        "recall_at_6": round(statistics.mean(acc["hit6"]), 4) if total_n else 0.0,
        "evidence_recall_at_3": round(statistics.mean(acc["ev_r3"]), 4) if total_n else 0.0,
        "evidence_recall_at_5": round(statistics.mean(acc["ev_r5"]), 4) if total_n else 0.0,
        "mrr": round(statistics.mean(acc["mrr"]), 4) if total_n else 0.0,
        "latency_p50_ms": _percentile(acc["latencies"], 0.50),
        "latency_p95_ms": _percentile(acc["latencies"], 0.95),
        "by_category": by_cat,
    }


def _summarize_adversarial(acc: dict) -> dict:
    n = acc["total"]
    return {
        "evaluated_qa": n,
        "auto_recall_non_empty_rate": round(acc["non_empty"] / n, 4) if n else 0.0,
        "auto_recall_abstention_rate": round((n - acc["non_empty"]) / n, 4) if n else 0.0,
        "distractor_evidence_hit_at_3": round(statistics.mean(acc["hit3"]), 4) if acc["hit3"] else 0.0,
        "avg_items_returned": round(statistics.mean(acc["counts"]), 3) if acc["counts"] else 0.0,
        "latency_p50_ms": _percentile(acc["latencies"], 0.50),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--download", action="store_true", help="Download official locomo10.json if missing or refresh")
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ["DSH_MEM_MODEL_ROOT"]) if os.environ.get("DSH_MEM_MODEL_ROOT") else None,
    )
    parser.add_argument("--fts-only", action="store_true", help="Run CPU-only FTS5 baseline without GPU models")
    parser.add_argument("--limit-convs", type=int, default=None, help="Optional limit on number of conversations (default: all 10)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.download or not args.dataset.is_file():
        if args.download:
            _download_dataset(args.dataset)
        else:
            print(
                f"LoCoMo dataset not found at {args.dataset}. Re-run with --download or --dataset <path>.",
                file=sys.stderr,
            )
            sys.exit(2)

    raw_data = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit_convs is not None:
        raw_data = raw_data[: max(1, args.limit_convs)]

    from sandbox_v2 import retrieval, retrieval_index
    from sandbox_v2.sandbox_guard import connect

    with tempfile.TemporaryDirectory(prefix="dsh-locomo-bench-") as raw_tmp:
        tmp_dir = Path(raw_tmp)
        os.environ["DSH_MEM_SANDBOX"] = "1"
        os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_dir)

        full_gpu = bool(not args.fts_only and args.model_root and args.model_root.is_dir())
        supervisor = None
        embedder = None
        reranker = None

        if full_gpu:
            from sandbox_v2.model_supervisor import ModelSupervisor

            print("Starting ModelSupervisor (Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B)...")
            supervisor = ModelSupervisor(model_asset_root=args.model_root, monitor=False)
            supervisor.ensure("embed")
            supervisor.ensure("rerank")
            embedder = retrieval.LlamaServerEmbeddings(supervisor, timeout=10.0)
            reranker = retrieval.SupervisedReranker(supervisor, timeout=10.0)

        modes = [
            ("L3_fts5_only", dict(level=None, profile="v2_safe", embedder=None, reranker=None, model=None)),
        ]
        if embedder is not None:
            modes.append(
                ("L2_embed_0.6b_hybrid", dict(level=None, profile="v2_safe", embedder=embedder, reranker=None, model=None))
            )
        if embedder is not None and reranker is not None:
            modes.append(
                ("L0_dual_0.6b_c1", dict(level="L0", profile="c1_live", embedder=embedder, reranker=reranker, model="0.6b"))
            )

        accumulators = {
            name: {"hit1": [], "hit3": [], "hit6": [], "ev_r3": [], "ev_r5": [], "mrr": [], "latencies": [], "by_category": {}}
            for name, _ in modes
        }
        adv_accumulators = {
            name: {"total": 0, "non_empty": 0, "hit3": [], "counts": [], "latencies": []}
            for name, _ in modes
        }

        total_turns = 0
        total_sessions = 0
        total_caption_turns = 0
        total_cred_guarded_turns = 0
        total_qa_raw = 0
        skipped_no_evidence = 0
        embed_total_s = 0.0

        try:
            for conv_idx, sample in enumerate(raw_data):
                t_build = time.perf_counter()
                db_path, rev_map, stats = _build_conversation_db(tmp_dir, conv_idx, sample, embedder=embedder)
                build_s = time.perf_counter() - t_build
                embed_total_s += build_s
                total_turns += stats["turns"]
                total_sessions += stats["sessions"]
                total_caption_turns += stats["turns_with_caption"]
                total_cred_guarded_turns += stats["credential_guarded_turns"]

                valid_dia_ids = stats["valid_dia_ids"]
                answerable_qas = []
                adversarial_qas = []
                for qa in sample.get("qa") or []:
                    total_qa_raw += 1
                    cat_id = int(qa["category"])
                    ev_ids = _parse_evidence_ids(qa.get("evidence") or [], valid_dia_ids)
                    if cat_id in ANSWERABLE_CATEGORIES:
                        if not ev_ids:
                            skipped_no_evidence += 1
                            continue
                        answerable_qas.append((cat_id, qa["question"], ev_ids))
                    elif cat_id == 5:
                        adversarial_qas.append((qa["question"], ev_ids))

                print(
                    f"[Conv {conv_idx + 1}/{len(raw_data)}] {stats['turns']} turns ({stats['sessions']} sessions, "
                    f"cred_guarded={stats['credential_guarded_turns']}) indexed in {build_s:.1f}s | "
                    f"{len(answerable_qas)} answerable + {len(adversarial_qas)} adversarial QAs"
                )

                with closing(connect(db_path, read_only=True)) as conn:
                    for mode_name, cfg in modes:
                        acc = accumulators[mode_name]
                        for cat_id, question, ev_ids in answerable_qas:
                            t0 = time.perf_counter()
                            items, _meta = retrieval.recall(
                                conn,
                                question,
                                purpose="active",
                                top_k=6,
                                budget=2400,
                                deadline=time.monotonic() + 10.0,
                                now=time.time(),
                                context={"zone": "daily", "explicit": False, "mode": "active"},
                                allow_private=True,
                                embedder=cfg["embedder"],
                                reranker=cfg["reranker"],
                                model=cfg["model"],
                                level=cfg["level"],
                                retrieval_profile=cfg["profile"],
                                use_prewarm=False,
                            )
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            acc["latencies"].append(elapsed_ms)

                            ranked: list[str] = []
                            seen: set[str] = set()
                            for it in items:
                                dia_id = rev_map.get(it["mem_id"])
                                if dia_id and dia_id not in seen:
                                    seen.add(dia_id)
                                    ranked.append(dia_id)

                            hit1 = int(any(d in ev_ids for d in ranked[:1]))
                            hit3 = int(any(d in ev_ids for d in ranked[:3]))
                            hit6 = int(any(d in ev_ids for d in ranked[:6]))
                            ev_r3 = len(ev_ids & set(ranked[:3])) / len(ev_ids)
                            ev_r5 = len(ev_ids & set(ranked[:5])) / len(ev_ids)
                            rr = 0.0
                            for rank, dia_id in enumerate(ranked, 1):
                                if dia_id in ev_ids:
                                    rr = 1.0 / rank
                                    break

                            acc["hit1"].append(hit1)
                            acc["hit3"].append(hit3)
                            acc["hit6"].append(hit6)
                            acc["ev_r3"].append(ev_r3)
                            acc["ev_r5"].append(ev_r5)
                            acc["mrr"].append(rr)

                            cat_name = CATEGORY_NAMES[cat_id]
                            bucket = acc["by_category"].setdefault(
                                cat_name, {"hit1": [], "hit3": [], "hit6": [], "ev_r3": [], "ev_r5": [], "mrr": []}
                            )
                            bucket["hit1"].append(hit1)
                            bucket["hit3"].append(hit3)
                            bucket["hit6"].append(hit6)
                            bucket["ev_r3"].append(ev_r3)
                            bucket["ev_r5"].append(ev_r5)
                            bucket["mrr"].append(rr)

                        # Category 5 (Adversarial, unanswerable) evaluated separately under purpose="auto".
                        adv = adv_accumulators[mode_name]
                        for question, ev_ids in adversarial_qas:
                            t0 = time.perf_counter()
                            items, _meta = retrieval.recall(
                                conn,
                                question,
                                purpose="auto",
                                top_k=6,
                                budget=1200,
                                deadline=time.monotonic() + 10.0,
                                now=time.time(),
                                context={"zone": "daily", "explicit": False, "mode": "active"},
                                allow_private=False,
                                embedder=cfg["embedder"],
                                reranker=cfg["reranker"],
                                model=cfg["model"],
                                level=cfg["level"],
                                retrieval_profile=cfg["profile"],
                                use_prewarm=False,
                            )
                            adv["latencies"].append((time.perf_counter() - t0) * 1000.0)
                            adv["total"] += 1
                            adv["counts"].append(len(items))
                            if items:
                                adv["non_empty"] += 1
                            ranked = []
                            seen = set()
                            for it in items:
                                dia_id = rev_map.get(it["mem_id"])
                                if dia_id and dia_id not in seen:
                                    seen.add(dia_id)
                                    ranked.append(dia_id)
                            if ev_ids:
                                adv["hit3"].append(int(any(d in ev_ids for d in ranked[:3])))

                retrieval_index.clear_ram(db_path)
        finally:
            if supervisor is not None:
                supervisor.close()

        report = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "benchmark": "LoCoMo-10 (Snap Research public long-term conversational memory benchmark)",
            "source_url": LOCOMO_URL,
            "mode": "full_dual_0.6b" if full_gpu else "fts_only",
            "hardware": _hardware_info(),
            "dataset_stats": {
                "conversations": len(raw_data),
                "total_sessions": total_sessions,
                "total_turns": total_turns,
                "turns_with_blip_caption": total_caption_turns,
                "credential_guarded_turns": total_cred_guarded_turns,
                "total_qa_raw": total_qa_raw,
                "evaluated_answerable_qa_cat1_to_4": len(accumulators[modes[0][0]]["hit1"]),
                "evaluated_adversarial_qa_cat5": adv_accumulators[modes[0][0]]["total"],
                "skipped_missing_or_malformed_evidence": skipped_no_evidence,
                "indexing_total_seconds": round(embed_total_s, 1),
            },
            "metric_definitions": {
                "recall_at_1": "Fraction of QA items where at least one gold evidence dia_id appears at rank 1 (Hit@1).",
                "recall_at_3": "Fraction of QA items where at least one gold evidence dia_id appears in top 3 (Hit@3).",
                "recall_at_6": "Fraction of QA items where at least one gold evidence dia_id appears in top 6 (Hit@6; c1_live caps auto at 3 items and active at 3 items, expanding up to 5 on multi-hop signals — see evidence_recall_at_5).",
                "evidence_recall_at_3": "Mean fraction of all gold evidence dia_ids recovered in top 3 (important for Multi-Hop QA with multiple evidence turns).",
                "evidence_recall_at_5": "Mean fraction of all gold evidence dia_ids recovered in top 5 (captures active multi-hop dynamic ceiling up to 5 slots).",
                "mrr": "Mean Reciprocal Rank of the highest-ranked gold evidence dia_id.",
                "c1_top_k_cap": {"auto": 3, "active_default": 3, "active_multihop": 5},
                "credential_guard_note": "Turns matching security.contains_credential() (e.g., false-positive 'basic <8+chars>' regex matches) are kept unedited and excluded by the real runtime guard, never sanitized.",
                "category_5_note": "LoCoMo Category 5 (Adversarial) questions are unanswerable premise-swapped queries; evaluated separately under purpose='auto' to measure backend abstention vs distractor-turn retrieval.",
            },
            "results_cat1_to_4": {name: _summarize_mode(accumulators[name]) for name, _ in modes},
            "results_cat5_adversarial_auto": {name: _summarize_adversarial(adv_accumulators[name]) for name, _ in modes},
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nLoCoMo benchmark report saved to {args.output}")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
