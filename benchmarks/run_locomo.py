#!/usr/bin/env python3
"""Official public LoCoMo (Long-Term Conversational Memory) retrieval & QA benchmark for DSH Local Memory.

Evaluates DSH Local Memory on the Snap Research LoCoMo-10 dataset (10 long multi-session
conversations, ~5,882 turns, 1,986 QA items across 5 categories) without bundling the dataset
in this repository.

Causal LoCoMo v3 Harness features:
- Frozen DB snapshots (--snapshot-save / --fork-from) with SHA-256 integrity verification.
- Strict slot-parity provenance mapping (prov_map: each returned slot credits <= 1 primary_dia_id).
- Per-conversation deltas (by_conversation) and --baseline-report / --regression-pp gating.
- Zero-LLM Cat 5 adversarial FP 4-bucket diagnostics (fp_breakdown).
- Optional end-to-end QA evaluation (--qa-eval) with lazy httpx + nltk.PorterStemmer.

Usage:
  # Download locomo10.json to %TEMP%/dsh-locomo-cache/locomo10.json and run CPU-only FTS5 baseline:
  python -B benchmarks/run_locomo.py --download --fts-only

  # Run full Dual-0.6B GPU ablation (L3 FTS5 vs L2 Hybrid Embed-0.6B vs L0 Dual-0.6B + C1):
  python -B benchmarks/run_locomo.py --model-root /abs/path/to/models --output benchmarks/locomo_results.json

  # Save frozen dev2 snapshot and fork from it for causal A/B retrieval runs:
  python -B benchmarks/run_locomo.py --split dev2 --pipeline enriched --snapshot-save %TEMP%/dsh-locomo-snap
  python -B benchmarks/run_locomo.py --split dev2 --fork-from %TEMP%/dsh-locomo-snap --baseline-report base.json

  # Estimate end-to-end QA Reader + Judge cost on dev2 with zero network calls or eval deps:
  python -B benchmarks/run_locomo.py --split dev2 --pipeline enriched --qa-eval --dry-run-cost
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
RUNTIME_ROOT = REPO_ROOT / "runtime"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
DEFAULT_DATASET = Path(tempfile.gettempdir()) / "dsh-locomo-cache" / "locomo10.json"
DEFAULT_QA_CACHE = Path(tempfile.gettempdir()) / "dsh-locomo-cache" / "qa_cache.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "locomo_results.json"

SCHEMA_VERSION = 3
ACTIVE_TOP_K = 8
ACTIVE_BUDGET = 2400
AUTO_TOP_K = 6
AUTO_BUDGET = 1200

CATEGORY_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}
ANSWERABLE_CATEGORIES = (1, 2, 3, 4)
PIPELINE_CHOICES = ("raw", "enriched")
SPLIT_CHOICES = ("all", "dev2", "test8")
SPLIT_ROLES = {
    "dev2": "dev2_tune",
    "test8": "test8_locked",
    "all": "all",
}

if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from sandbox_v2 import bitemporal

try:
    from benchmarks import locomo_qa_eval as qa_eval
except ImportError:
    import locomo_qa_eval as qa_eval  # type: ignore[no-redef]


def parse_session_date(raw: Any) -> str | None:
    """Delegate directly to sandbox_v2.bitemporal.parse_session_date, normalizing to UTC ISO-8601."""
    parsed = bitemporal.parse_session_date(raw)
    if isinstance(parsed, datetime):
        dt = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(parsed, str) and parsed.strip():
        return parsed.strip()
    return None


def anchor_view(text: str, ref_ts_or_iso: Any, tz: Any = timezone.utc) -> str:
    """Delegate directly to sandbox_v2.bitemporal.anchor_view."""
    return bitemporal.anchor_view(text, ref_ts_or_iso, tz=tz)


def _turn_iso_timestamp(
    session_date: str,
    turn_in_session: int,
    *,
    fallback_now: float,
    turn_counter: int,
    min_epoch: float | None = None,
) -> tuple[str, float]:
    """Compute real UTC ISO timestamp for a turn with +turn_in_session seconds monotonic tie-breaking."""
    from sandbox_v2.schema import iso_time

    parsed = parse_session_date(session_date)
    if parsed:
        iso_norm = parsed[:-1] + "+00:00" if parsed.endswith(("Z", "z")) else parsed
        dt = datetime.fromisoformat(iso_norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        turn_dt = dt + timedelta(seconds=int(turn_in_session))
        epoch = turn_dt.timestamp()
        if min_epoch is not None and epoch <= min_epoch:
            epoch = min_epoch + 1.0
        return iso_time(epoch), epoch

    epoch = fallback_now - (10000 - turn_counter)
    if min_epoch is not None and epoch <= min_epoch:
        epoch = min_epoch + 1.0
    return iso_time(epoch), epoch


def select_split_conversations(
    raw_data: list[dict[str, Any]],
    split: str = "all",
    limit_convs: int | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    """Partition LoCoMo-10 into all (0..9), dev2 (0..1), or test8 (2..9) while preserving conv_idx."""
    if split not in SPLIT_CHOICES:
        raise ValueError(f"Unsupported split {split!r}; expected one of {SPLIT_CHOICES}")
    if split == "dev2":
        selected = [(i, c) for i, c in enumerate(raw_data) if i < 2]
    elif split == "test8":
        selected = [(i, c) for i, c in enumerate(raw_data) if i >= 2]
    else:
        selected = list(enumerate(raw_data))
    if limit_convs is not None:
        selected = selected[: max(1, int(limit_convs))]
    return selected


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo_root: Path = REPO_ROOT) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else "unknown"
    except Exception:
        return "unknown"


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


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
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
    req = urllib.request.Request(LOCOMO_URL, headers={"User-Agent": "dsh-local-memory-benchmark/3.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    parsed = json.loads(data.decode("utf-8"))
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Downloaded LoCoMo payload is not a non-empty JSON list")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    print(f"Downloaded {len(parsed)} conversations ({len(data) / (1024 * 1024):.2f} MiB).")


def _parse_evidence_ids(raw_evidence: list[Any], valid_dia_ids: set[str]) -> set[str]:
    found: set[str] = set()
    for entry in raw_evidence or []:
        normalized = re.sub(r"D:(\d+:\d+)", r"D\1", str(entry))
        for match in re.findall(r"D\d+:\d+", normalized):
            if match in valid_dia_ids:
                found.add(match)
    return found


def _iter_sessions(conv: dict[str, Any]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    sessions = []
    for key, val in conv.items():
        m = re.fullmatch(r"session_(\d+)", key)
        if m and isinstance(val, list):
            idx = int(m.group(1))
            dt = str(conv.get(f"session_{idx}_date_time") or "").strip()
            sessions.append((idx, dt, val))
    sessions.sort(key=lambda x: x[0])
    return sessions


def rank_items_strict_slot_parity(
    items: list[dict[str, Any]],
    prov_map: dict[int, dict[str, Any]],
) -> list[str | None]:
    """Map retrieved items to slot-aligned primary_dia_ids under strict_slot_parity.

    Each returned slot credits at most 1 primary_dia_id (never multi-crediting
    source_dia_ids). Duplicate or unmapped slots remain None in place so later
    slots never shift upward into earlier rank cutoffs.
    """
    slot_credits: list[str | None] = []
    seen: set[str] = set()
    for it in items:
        entry = prov_map.get(it.get("mem_id"))
        primary = entry.get("primary_dia_id") if isinstance(entry, dict) else None
        if isinstance(primary, str) and primary and primary not in seen:
            seen.add(primary)
            slot_credits.append(primary)
        else:
            slot_credits.append(None)
    return slot_credits


def score_ranked_slots(slot_credits: list[str | None], ev_ids: set[str]) -> dict[str, float]:
    """Compute Hit@K, Evidence-Recall@K, and MRR from strict_slot_parity slot credits."""
    if not ev_ids:
        return {
            "hit1": 0,
            "hit3": 0,
            "hit6": 0,
            "hit8": 0,
            "ev_r3": 0.0,
            "ev_r5": 0.0,
            "ev_r8": 0.0,
            "mrr": 0.0,
        }

    def _top(k: int) -> set[str]:
        return {d for d in slot_credits[:k] if d is not None}

    top1 = _top(1)
    top3 = _top(3)
    top5 = _top(5)
    top6 = _top(6)
    top8 = _top(8)
    rr = 0.0
    for rank, dia_id in enumerate(slot_credits, 1):
        if dia_id is not None and dia_id in ev_ids:
            rr = 1.0 / rank
            break
    return {
        "hit1": int(bool(ev_ids & top1)),
        "hit3": int(bool(ev_ids & top3)),
        "hit6": int(bool(ev_ids & top6)),
        "hit8": int(bool(ev_ids & top8)),
        "ev_r3": len(ev_ids & top3) / len(ev_ids),
        "ev_r5": len(ev_ids & top5) / len(ev_ids),
        "ev_r8": len(ev_ids & top8) / len(ev_ids),
        "mrr": rr,
    }


def _build_conversation_db(
    tmp_dir: Path,
    conv_idx: int,
    sample: dict[str, Any],
    *,
    embedder: Any,
    pipeline: str = "raw",
) -> tuple[Path, dict[int, dict[str, Any]], dict[str, Any]]:
    if pipeline not in PIPELINE_CHOICES:
        raise ValueError(f"Unsupported pipeline {pipeline!r}; expected one of {PIPELINE_CHOICES}")

    from sandbox_v2 import retrieval_index as shadow
    from sandbox_v2.core import ingest, security, text as core_text
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import RETENTION, transaction

    db_path = tmp_dir / f"locomo_conv_{conv_idx:02d}.sqlite"
    conv = sample["conversation"]
    sessions = _iter_sessions(conv)
    now = time.time()

    prov_map: dict[int, dict[str, Any]] = {}
    valid_dia_ids: set[str] = set()
    cred_guarded_turns = 0
    turns_with_caption = 0
    turn_next_edges = 0
    turn_counter = 0
    last_epoch: float | None = None

    with closing(connect(db_path, create=True)) as conn:
        with transaction(conn):
            for sess_idx, session_date, turns in sessions:
                prev_cid: int | None = None
                for sess_turn_idx, turn in enumerate(turns, 1):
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

                    ts, last_epoch = _turn_iso_timestamp(
                        session_date,
                        sess_turn_idx,
                        fallback_now=now,
                        turn_counter=turn_counter,
                        min_epoch=last_epoch,
                    )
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
                    if pipeline == "enriched" and prev_cid is not None:
                        conn.execute(
                            "INSERT OR IGNORE INTO edges(src_id, dst_id, type, weight) VALUES(?, ?, 'turn_next', 1.0)",
                            (prev_cid, cid),
                        )
                        shadow.depend(conn, "turn_lead", prev_cid, "ctx_lead", cid)
                        turn_next_edges += 1
                    prev_cid = cid
                    prov_map[int(mid)] = {
                        "kind": "turn",
                        "primary_dia_id": dia_id,
                        "source_dia_ids": [dia_id],
                    }

        shadow.sync_clean_fts_incremental(conn)
        if embedder is not None:
            synced = shadow.sync_vectors_incremental(conn, embedder, limit=100000, batch_size=16)
            vectors_written = synced if isinstance(synced, int) else len(synced)
        else:
            vectors_written = 0
        # Flush WAL into the primary SQLite image so snapshots are self-contained and quiescent.
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    stats = {
        "turns": turn_counter,
        "sessions": len(sessions),
        "turns_with_caption": turns_with_caption,
        "credential_guarded_turns": cred_guarded_turns,
        "turn_next_edges": turn_next_edges,
        "vectors_written": vectors_written,
        "valid_dia_ids": valid_dia_ids,
    }
    return db_path, prov_map, stats


def _save_snapshot_conversation(
    snapshot_dir: Path,
    conv_idx: int,
    db_path: Path,
    prov_map: dict[int, dict[str, Any]],
    stats: dict[str, Any],
) -> dict[str, Any]:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    db_file = f"locomo_conv_{conv_idx:02d}.sqlite"
    dst_db = snapshot_dir / db_file
    shutil.copy2(db_path, dst_db)
    db_sha256 = _sha256_file(dst_db)
    serializable_stats = {
        **stats,
        "valid_dia_ids": sorted(stats["valid_dia_ids"]),
    }
    return {
        "conv_idx": conv_idx,
        "db_file": db_file,
        "db_sha256": db_sha256,
        "prov_map": {str(mid): meta for mid, meta in sorted(prov_map.items())},
        "stats": serializable_stats,
    }


def _write_snapshot_manifest(
    snapshot_dir: Path,
    manifest: dict[str, Any],
    *,
    secret_values: tuple[str, ...] = (),
) -> str:
    qa_eval.assert_no_secrets(manifest, secret_values=secret_values)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = snapshot_dir / "manifest.json"
    encoded = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def _load_snapshot_manifest(
    fork_dir: Path,
    *,
    expected_dataset_sha256: str,
    expected_mode: str | None = None,
) -> tuple[dict[str, Any], str]:
    manifest_path = fork_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Snapshot manifest not found: {manifest_path}")
    raw_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    manifest = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("conversations"), dict):
        raise ValueError(f"Invalid snapshot manifest structure in {manifest_path}")
    if manifest.get("dataset_sha256") != expected_dataset_sha256:
        raise ValueError(
            "Snapshot dataset_sha256 mismatch: "
            f"snapshot={manifest.get('dataset_sha256')!r}, dataset={expected_dataset_sha256!r}"
        )
    if expected_mode == "full_dual_0.6b":
        snap_mode = manifest.get("mode")
        if snap_mode == "fts_only":
            raise ValueError("Cannot fork an fts_only snapshot into full_dual_0.6b mode (vectors missing).")
        if snap_mode != "full_dual_0.6b":
            raise ValueError(
                f"Cannot fork snapshot with mode={snap_mode!r} into full_dual_0.6b mode (vectors missing)."
            )
    return manifest, manifest_sha256


def _fork_conversation_db(
    fork_dir: Path,
    tmp_dir: Path,
    conv_idx: int,
    manifest: dict[str, Any],
) -> tuple[Path, dict[int, dict[str, Any]], dict[str, Any]]:
    entry = manifest["conversations"].get(str(conv_idx))
    if not isinstance(entry, dict):
        raise ValueError(f"Snapshot manifest is missing conversation {conv_idx}")
    db_file = str(entry.get("db_file") or "")
    expected_sha = str(entry.get("db_sha256") or "")
    if not db_file or not expected_sha:
        raise ValueError(f"Snapshot entry for conversation {conv_idx} is missing db_file or db_sha256")
    src_db = (fork_dir / db_file).resolve()
    if src_db.parent != fork_dir.resolve() or not src_db.is_file():
        raise ValueError(f"Invalid or missing snapshot DB file for conversation {conv_idx}: {db_file!r}")
    actual_sha = _sha256_file(src_db)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Snapshot SHA-256 verification failed for conversation {conv_idx} ({db_file}): "
            f"expected {expected_sha}, got {actual_sha}"
        )
    dst_db = tmp_dir / db_file
    shutil.copy2(src_db, dst_db)

    raw_prov = entry.get("prov_map") or {}
    prov_map: dict[int, dict[str, Any]] = {int(k): v for k, v in raw_prov.items()}
    raw_stats = dict(entry.get("stats") or {})
    raw_stats["valid_dia_ids"] = set(raw_stats.get("valid_dia_ids") or [])
    return dst_db, prov_map, raw_stats


def _new_retrieval_bucket() -> dict[str, list[float]]:
    return {
        "hit1": [],
        "hit3": [],
        "hit6": [],
        "hit8": [],
        "ev_r3": [],
        "ev_r5": [],
        "ev_r8": [],
        "mrr": [],
    }


def _summarize_bucket(b: dict[str, list[float]]) -> dict[str, Any]:
    n = len(b["hit1"])
    return {
        "n": n,
        "recall_at_1": round(statistics.mean(b["hit1"]), 4) if n else 0.0,
        "recall_at_3": round(statistics.mean(b["hit3"]), 4) if n else 0.0,
        "recall_at_6": round(statistics.mean(b["hit6"]), 4) if n else 0.0,
        "recall_at_8": round(statistics.mean(b["hit8"]), 4) if n else 0.0,
        "evidence_recall_at_3": round(statistics.mean(b["ev_r3"]), 4) if n else 0.0,
        "evidence_recall_at_5": round(statistics.mean(b["ev_r5"]), 4) if n else 0.0,
        "evidence_recall_at_8": round(statistics.mean(b["ev_r8"]), 4) if n else 0.0,
        "mrr": round(statistics.mean(b["mrr"]), 4) if n else 0.0,
    }


def compute_baseline_regressions(
    current_by_conv: dict[str, dict[str, Any]],
    baseline_by_conv: dict[str, dict[str, Any]] | None,
    *,
    mode_name: str,
    regression_pp: float = 2.0,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Attach per-conversation deltas against baseline and collect regressions exceeding regression_pp."""
    annotated: dict[str, dict[str, Any]] = {}
    regressions: list[dict[str, Any]] = []
    threshold = float(regression_pp)

    for conv_key in sorted(current_by_conv, key=lambda k: int(k)):
        cur = dict(current_by_conv[conv_key])
        base = baseline_by_conv.get(conv_key) if isinstance(baseline_by_conv, dict) else None
        if isinstance(base, dict) and "recall_at_8" in base and "mrr" in base:
            base_r8 = float(base["recall_at_8"])
            base_mrr = float(base["mrr"])
            cur_r8 = float(cur["recall_at_8"])
            cur_mrr = float(cur["mrr"])
            delta_r8_pp = round((cur_r8 - base_r8) * 100.0, 2)
            delta_mrr_pp = round((cur_mrr - base_mrr) * 100.0, 2)
            cur["baseline_recall_at_8"] = round(base_r8, 4)
            cur["baseline_mrr"] = round(base_mrr, 4)
            cur["delta_recall_at_8_pp"] = delta_r8_pp
            cur["delta_mrr_pp"] = delta_mrr_pp

            drop_r8_pp = round((base_r8 - cur_r8) * 100.0, 4)
            drop_mrr_pp = round((base_mrr - cur_mrr) * 100.0, 4)
            triggered: list[str] = []
            if drop_r8_pp > threshold:
                triggered.append("recall_at_8")
            if drop_mrr_pp > threshold:
                triggered.append("mrr")
            if triggered:
                regressions.append(
                    {
                        "conv_idx": int(conv_key),
                        "mode": mode_name,
                        "metrics": triggered,
                        "threshold_pp": round(threshold, 4),
                        "baseline_recall_at_8": round(base_r8, 4),
                        "current_recall_at_8": round(cur_r8, 4),
                        "delta_recall_at_8_pp": delta_r8_pp,
                        "baseline_mrr": round(base_mrr, 4),
                        "current_mrr": round(cur_mrr, 4),
                        "delta_mrr_pp": delta_mrr_pp,
                    }
                )
        annotated[conv_key] = cur
    return annotated, regressions


def _summarize_mode(
    acc: dict[str, Any],
    *,
    mode_name: str,
    baseline_by_conv: dict[str, dict[str, Any]] | None = None,
    regression_pp: float = 2.0,
) -> dict[str, Any]:
    by_cat = {}
    for cat_id in ANSWERABLE_CATEGORIES:
        cat_name = CATEGORY_NAMES[cat_id]
        b = acc["by_category"].get(cat_name, _new_retrieval_bucket())
        by_cat[cat_name] = _summarize_bucket(b)

    raw_by_conv = {
        conv_key: _summarize_bucket(bucket)
        for conv_key, bucket in sorted(acc["by_conversation"].items(), key=lambda kv: int(kv[0]))
    }
    by_conv, regressions = compute_baseline_regressions(
        raw_by_conv,
        baseline_by_conv,
        mode_name=mode_name,
        regression_pp=regression_pp,
    )

    total_n = len(acc["hit1"])
    return {
        "evaluated_qa": total_n,
        "recall_at_1": round(statistics.mean(acc["hit1"]), 4) if total_n else 0.0,
        "recall_at_3": round(statistics.mean(acc["hit3"]), 4) if total_n else 0.0,
        "recall_at_6": round(statistics.mean(acc["hit6"]), 4) if total_n else 0.0,
        "recall_at_8": round(statistics.mean(acc["hit8"]), 4) if total_n else 0.0,
        "evidence_recall_at_3": round(statistics.mean(acc["ev_r3"]), 4) if total_n else 0.0,
        "evidence_recall_at_5": round(statistics.mean(acc["ev_r5"]), 4) if total_n else 0.0,
        "evidence_recall_at_8": round(statistics.mean(acc["ev_r8"]), 4) if total_n else 0.0,
        "mrr": round(statistics.mean(acc["mrr"]), 4) if total_n else 0.0,
        "latency_p50_ms": _percentile(acc["latencies"], 0.50),
        "latency_p95_ms": _percentile(acc["latencies"], 0.95),
        "by_category": by_cat,
        "by_conversation": by_conv,
        "regressions": regressions,
    }


def _summarize_adversarial(acc: dict[str, Any]) -> dict[str, Any]:
    n = acc["total"]
    return {
        "evaluated_qa": n,
        "auto_recall_non_empty_rate": round(acc["non_empty"] / n, 4) if n else 0.0,
        "auto_recall_abstention_rate": round((n - acc["non_empty"]) / n, 4) if n else 0.0,
        "distractor_evidence_hit_at_3": round(statistics.mean(acc["hit3"]), 4) if acc["hit3"] else 0.0,
        "avg_items_returned": round(statistics.mean(acc["counts"]), 3) if acc["counts"] else 0.0,
        "latency_p50_ms": _percentile(acc["latencies"], 0.50),
        "fp_breakdown": qa_eval.aggregate_cat5_fp_breakdown(acc["fp_records"]),
    }


class _ExplicitStore(argparse.Action):
    """Store argument value while marking that the caller explicitly passed the flag."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--download", action="store_true", help="Download official locomo10.json if missing or refresh")
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ["DSH_MEM_MODEL_ROOT"]) if os.environ.get("DSH_MEM_MODEL_ROOT") else None,
    )
    parser.add_argument("--fts-only", action="store_true", help="Run CPU-only FTS5 baseline without GPU models")
    parser.add_argument("--limit-convs", type=int, default=None, help="Optional limit on number of conversations")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--pipeline",
        choices=PIPELINE_CHOICES,
        default="raw",
        action=_ExplicitStore,
        help="Indexing pipeline: 'raw' (default) or 'enriched' (wires intra-session chunks.id turn_next edges)",
    )
    parser.add_argument(
        "--split",
        choices=SPLIT_CHOICES,
        default="all",
        help="Dataset split: 'all' (convs 0-9), 'dev2' (convs 0-1), or 'test8' (convs 2-9)",
    )

    # Causal LoCoMo v3 snapshot & regression flags.
    parser.add_argument(
        "--snapshot-save",
        type=Path,
        default=None,
        help="Save frozen per-conversation SQLite DBs + SHA-256 manifest.json to an external directory",
    )
    parser.add_argument(
        "--fork-from",
        type=Path,
        default=None,
        help="Fork read-only from a previously saved external snapshot directory (SHA-256 verified)",
    )
    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=None,
        help="Optional baseline LoCoMo JSON report for per-conversation delta & regression gating",
    )
    parser.add_argument(
        "--regression-pp",
        type=float,
        default=2.0,
        help="Flag per-conversation R@8 or MRR drops exceeding this threshold in percentage points (default: 2.0)",
    )

    # Optional end-to-end QA evaluation flags (disabled by default: 100% offline & $0).
    parser.add_argument("--qa-eval", action="store_true", help="Enable end-to-end QA Reader + Token-F1/EM + Judge")
    parser.add_argument("--qa-all-modes", action="store_true", help="Run --qa-eval on all ablation modes instead of primary mode")
    parser.add_argument("--reader-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--judge-model", type=str, default="gpt-4o-mini")
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--judge-runs", type=int, choices=(1, 3), default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    parser.add_argument("--qa-cache", type=Path, default=DEFAULT_QA_CACHE)
    parser.add_argument("--save-preds", type=Path, default=None)
    parser.add_argument(
        "--allow-stdlib-stem",
        action="store_true",
        help="Allow approximate stdlib suffix normalizer if optional nltk>=3.9 is not installed",
    )
    parser.add_argument(
        "--dry-run-cost",
        action="store_true",
        help="Estimate QA Reader + Judge tokens and USD cost with zero network calls and exit 0",
    )
    return parser


def main(argv: list[str] | None = None, *, qa_transport: Any = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Anti-leakage guard: refuse tracked-repo paths for datasets, snapshots, predictions, or QA cache.
    qa_eval.validate_external_path(args.dataset, REPO_ROOT, flag_name="--dataset")
    if args.snapshot_save is not None:
        qa_eval.validate_external_path(args.snapshot_save, REPO_ROOT, flag_name="--snapshot-save")
    if args.fork_from is not None:
        qa_eval.validate_external_path(args.fork_from, REPO_ROOT, flag_name="--fork-from")
    if args.save_preds is not None:
        qa_eval.validate_external_path(args.save_preds, REPO_ROOT, flag_name="--save-preds")
    if args.qa_eval or args.dry_run_cost:
        qa_eval.validate_external_path(args.qa_cache, REPO_ROOT, flag_name="--qa-cache")

    if args.download or not args.dataset.is_file():
        if args.download:
            _download_dataset(args.dataset)
        else:
            print(
                f"LoCoMo dataset not found at {args.dataset}. Re-run with --download or --dataset <path>.",
                file=sys.stderr,
            )
            return 2

    dataset_bytes = args.dataset.read_bytes()
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    raw_data = json.loads(dataset_bytes.decode("utf-8"))
    selected_convs = select_split_conversations(raw_data, split=args.split, limit_convs=args.limit_convs)
    git_sha = _git_sha(REPO_ROOT)

    full_gpu = bool(not args.fts_only and args.model_root and args.model_root.is_dir())
    run_mode = "full_dual_0.6b" if full_gpu else "fts_only"
    planned_mode_count = (3 if full_gpu else 1) if args.qa_all_modes else 1

    if args.dry_run_cost:
        n_cat1_to_4 = sum(
            1
            for _, sample in selected_convs
            for qa in (sample.get("qa") or [])
            if int(qa["category"]) in ANSWERABLE_CATEGORIES
        )
        n_cat5 = sum(
            1
            for _, sample in selected_convs
            for qa in (sample.get("qa") or [])
            if int(qa["category"]) == 5
        )
        est = qa_eval.estimate_run_cost(
            n_cat1_to_4=n_cat1_to_4,
            n_cat5=n_cat5,
            reader_model=args.reader_model,
            judge_model=args.judge_model,
            judge_runs=args.judge_runs,
            n_modes=planned_mode_count,
        )
        est.update(
            {
                "schema_version": SCHEMA_VERSION,
                "pipeline": args.pipeline,
                "split": args.split,
                "split_role": SPLIT_ROLES[args.split],
                "conversations": len(selected_convs),
                "conversation_indices": [i for i, _ in selected_convs],
                "max_cost_usd": round(float(args.max_cost_usd), 4),
                "within_budget": est["estimated_cost_usd"]["total"] <= float(args.max_cost_usd),
                "dataset_sha256": dataset_sha256,
                "prompt_sha256": qa_eval.PROMPT_SHA256,
                "git_sha": git_sha,
            }
        )
        qa_eval.assert_no_secrets(est)
        print(json.dumps(est, ensure_ascii=False, indent=2))
        return 0

    # Fail fast on missing nltk before loading models or calling APIs when --qa-eval is active.
    stem_meta = qa_eval.get_stemmer_metadata(
        allow_stdlib_stem=args.allow_stdlib_stem,
        require=args.qa_eval,
    )

    fork_manifest: dict[str, Any] | None = None
    baseline_snapshot_sha256: str | None = None
    effective_pipeline = args.pipeline
    if args.fork_from is not None:
        fork_manifest, baseline_snapshot_sha256 = _load_snapshot_manifest(
            args.fork_from,
            expected_dataset_sha256=dataset_sha256,
            expected_mode=run_mode,
        )
        snap_pipeline = fork_manifest.get("pipeline")
        if snap_pipeline in PIPELINE_CHOICES:
            if getattr(args, "_pipeline_explicit", False) and args.pipeline != snap_pipeline:
                raise ValueError(
                    f"Snapshot pipeline mismatch: snapshot={snap_pipeline!r}, requested={args.pipeline!r}"
                )
            effective_pipeline = str(snap_pipeline)

    baseline_report_data: dict[str, Any] | None = None
    baseline_report_sha256: str | None = None
    if args.baseline_report is not None:
        base_bytes = args.baseline_report.read_bytes()
        baseline_report_sha256 = hashlib.sha256(base_bytes).hexdigest()
        baseline_report_data = json.loads(base_bytes.decode("utf-8"))

    from sandbox_v2 import retrieval, retrieval_index
    from sandbox_v2.sandbox_guard import connect

    qa_client = None
    qa_runner = None
    if args.qa_eval:
        qa_client = qa_eval.OpenAICompatClient(
            base_url=args.llm_base_url,
            api_key_env=args.api_key_env,
            cache_path=args.qa_cache,
            repo_root=REPO_ROOT,
            max_cost_usd=args.max_cost_usd,
            transport=qa_transport,
        )
        qa_runner = qa_eval.LoCoMoQAEvaluator(
            client=qa_client,
            reader_model=args.reader_model,
            judge_model=args.judge_model,
            judge_runs=args.judge_runs,
            seed=args.seed,
            anchor_fn=lambda text, ref: anchor_view(text, ref, tz=timezone.utc),
            allow_stdlib_stem=args.allow_stdlib_stem,
        )

    with tempfile.TemporaryDirectory(prefix="dsh-locomo-bench-") as raw_tmp:
        tmp_dir = Path(raw_tmp)
        os.environ["DSH_MEM_SANDBOX"] = "1"
        os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_dir)

        supervisor = None
        embedder = None
        reranker = None

        pred_rows: list[dict[str, Any]] = []
        saved_snapshot_convs: dict[str, dict[str, Any]] = {}

        total_turns = 0
        total_sessions = 0
        total_caption_turns = 0
        total_cred_guarded_turns = 0
        total_turn_next_edges = 0
        total_qa_raw = 0
        total_answerable_all = 0
        skipped_no_evidence = 0
        embed_total_s = 0.0

        try:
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

            qa_target_modes = {name for name, _ in modes} if args.qa_all_modes else {modes[-1][0]}

            accumulators = {
                name: {**_new_retrieval_bucket(), "latencies": [], "by_category": {}, "by_conversation": {}}
                for name, _ in modes
            }
            adv_accumulators = {
                name: {"total": 0, "non_empty": 0, "hit3": [], "counts": [], "latencies": [], "fp_records": []}
                for name, _ in modes
            }
            qa_answerable_records: dict[str, list[dict[str, Any]]] = {name: [] for name in qa_target_modes}
            qa_adversarial_records: dict[str, list[dict[str, Any]]] = {name: [] for name in qa_target_modes}

            for pos, (conv_idx, sample) in enumerate(selected_convs, 1):
                t_build = time.perf_counter()
                if args.fork_from is not None and fork_manifest is not None:
                    db_path, prov_map, stats = _fork_conversation_db(
                        args.fork_from,
                        tmp_dir,
                        conv_idx,
                        fork_manifest,
                    )
                else:
                    db_path, prov_map, stats = _build_conversation_db(
                        tmp_dir,
                        conv_idx,
                        sample,
                        embedder=embedder,
                        pipeline=effective_pipeline,
                    )
                if args.snapshot_save is not None:
                    saved_snapshot_convs[str(conv_idx)] = _save_snapshot_conversation(
                        args.snapshot_save,
                        conv_idx,
                        db_path,
                        prov_map,
                        stats,
                    )

                build_s = time.perf_counter() - t_build
                embed_total_s += build_s
                total_turns += stats["turns"]
                total_sessions += stats["sessions"]
                total_caption_turns += stats["turns_with_caption"]
                total_cred_guarded_turns += stats["credential_guarded_turns"]
                total_turn_next_edges += stats["turn_next_edges"]

                valid_dia_ids = stats["valid_dia_ids"]
                answerable_qas: list[tuple[str, int, str, str, set[str]]] = []
                adversarial_qas: list[tuple[str, str, str, set[str]]] = []
                for qa_idx, qa in enumerate(sample.get("qa") or []):
                    total_qa_raw += 1
                    qa_uid = f"conv{conv_idx:02d}_q{qa_idx:04d}"
                    cat_id = int(qa["category"])
                    question = str(qa["question"])
                    ev_ids = _parse_evidence_ids(qa.get("evidence") or [], valid_dia_ids)
                    if cat_id in ANSWERABLE_CATEGORIES:
                        total_answerable_all += 1
                        gold_ans = "" if qa.get("answer") is None else str(qa.get("answer"))
                        if not ev_ids:
                            skipped_no_evidence += 1
                        answerable_qas.append((qa_uid, cat_id, question, gold_ans, ev_ids))
                    elif cat_id == 5:
                        adv_ans = "" if qa.get("adversarial_answer") is None else str(qa.get("adversarial_answer"))
                        adversarial_qas.append((qa_uid, question, adv_ans, ev_ids))

                ev_linked_count = sum(1 for _, _, _, _, ev in answerable_qas if ev)
                action_verb = "forked" if args.fork_from is not None else "indexed"
                print(
                    f"[Conv {pos}/{len(selected_convs)} (id={conv_idx})] {stats['turns']} turns "
                    f"({stats['sessions']} sessions, pipeline={effective_pipeline}, turn_next={stats['turn_next_edges']}, "
                    f"cred_guarded={stats['credential_guarded_turns']}) {action_verb} in {build_s:.1f}s | "
                    f"{ev_linked_count}/{len(answerable_qas)} answerable + {len(adversarial_qas)} adversarial QAs"
                )

                conv_key = str(conv_idx)
                with closing(connect(db_path, read_only=True)) as conn:
                    for mode_name, cfg in modes:
                        acc = accumulators[mode_name]
                        run_qa = bool(qa_runner is not None and mode_name in qa_target_modes)

                        for qa_uid, cat_id, question, gold_ans, ev_ids in answerable_qas:
                            if not ev_ids and not run_qa:
                                continue
                            t0 = time.perf_counter()
                            items, _meta = retrieval.recall(
                                conn,
                                question,
                                purpose="active",
                                top_k=ACTIVE_TOP_K,
                                budget=ACTIVE_BUDGET,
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

                            slot_credits = rank_items_strict_slot_parity(items, prov_map)
                            ranked_non_null = [d for d in slot_credits if d is not None]

                            if ev_ids:
                                acc["latencies"].append(elapsed_ms)
                                scored = score_ranked_slots(slot_credits, ev_ids)
                                for k in ("hit1", "hit3", "hit6", "hit8", "ev_r3", "ev_r5", "ev_r8", "mrr"):
                                    acc[k].append(scored[k])

                                cat_name = CATEGORY_NAMES[cat_id]
                                cat_bucket = acc["by_category"].setdefault(cat_name, _new_retrieval_bucket())
                                conv_bucket = acc["by_conversation"].setdefault(conv_key, _new_retrieval_bucket())
                                for bucket in (cat_bucket, conv_bucket):
                                    for k in ("hit1", "hit3", "hit6", "hit8", "ev_r3", "ev_r5", "ev_r8", "mrr"):
                                        bucket[k].append(scored[k])

                            if run_qa:
                                qa_res = qa_runner.evaluate_answerable(question, gold_ans, cat_id, items)
                                rec = {
                                    "qa_uid": qa_uid,
                                    "conv_idx": conv_idx,
                                    "mode": mode_name,
                                    "category": cat_id,
                                    "category_name": CATEGORY_NAMES[cat_id],
                                    "has_evidence": bool(ev_ids),
                                    "retrieved_dia_ids": ranked_non_null,
                                    "question": question,
                                    "gold_answer": gold_ans,
                                    **qa_res,
                                }
                                qa_answerable_records[mode_name].append(rec)
                                if args.save_preds is not None:
                                    pred_rows.append(rec)

                        # Category 5 (Adversarial, unanswerable) strictly isolated under purpose="auto".
                        adv = adv_accumulators[mode_name]
                        for qa_uid, question, adv_ans, ev_ids in adversarial_qas:
                            t0 = time.perf_counter()
                            items, meta = retrieval.recall(
                                conn,
                                question,
                                purpose="auto",
                                top_k=AUTO_TOP_K,
                                budget=AUTO_BUDGET,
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

                            diag_meta = {**(meta or {}), "query": question}
                            fp_bucket = qa_eval.classify_cat5_fp_bucket(items, diag_meta)
                            adv["fp_records"].append(fp_bucket)

                            slot_credits = rank_items_strict_slot_parity(items, prov_map)
                            ranked_non_null = [d for d in slot_credits if d is not None]
                            if ev_ids:
                                top3 = {d for d in slot_credits[:3] if d is not None}
                                adv["hit3"].append(int(bool(ev_ids & top3)))

                            if run_qa:
                                adv_res = qa_runner.evaluate_adversarial(question, adv_ans, items)
                                rec = {
                                    "qa_uid": qa_uid,
                                    "conv_idx": conv_idx,
                                    "mode": mode_name,
                                    "category": 5,
                                    "category_name": CATEGORY_NAMES[5],
                                    "retrieved_dia_ids": ranked_non_null,
                                    "fp_bucket": fp_bucket,
                                    "question": question,
                                    "adversarial_answer": adv_ans,
                                    **adv_res,
                                }
                                qa_adversarial_records[mode_name].append(rec)
                                if args.save_preds is not None:
                                    pred_rows.append(rec)

                retrieval_index.clear_ram(db_path)
        finally:
            try:
                if qa_client is not None:
                    qa_client.close()
            finally:
                if supervisor is not None:
                    supervisor.close()

        secret_values = qa_client.secret_values if qa_client is not None else ()
        env_key = os.environ.get(args.api_key_env, "").strip()
        if env_key and env_key not in secret_values:
            secret_values = (*secret_values, env_key)

        if args.snapshot_save is not None:
            saved_manifest = {
                "schema_version": SCHEMA_VERSION,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "dataset_sha256": dataset_sha256,
                "git_sha": git_sha,
                "pipeline": effective_pipeline,
                "split": args.split,
                "split_role": SPLIT_ROLES[args.split],
                "mode": run_mode,
                "conversations": saved_snapshot_convs,
            }
            saved_manifest_sha256 = _write_snapshot_manifest(
                args.snapshot_save,
                saved_manifest,
                secret_values=secret_values,
            )
            if baseline_snapshot_sha256 is None:
                baseline_snapshot_sha256 = saved_manifest_sha256

        baseline_results = (
            baseline_report_data.get("results_cat1_to_4")
            if isinstance(baseline_report_data, dict)
            else None
        )

        results_cat1_to_4: dict[str, Any] = {}
        for name, _ in modes:
            base_mode = baseline_results.get(name) if isinstance(baseline_results, dict) else None
            base_by_conv = base_mode.get("by_conversation") if isinstance(base_mode, dict) else None
            results_cat1_to_4[name] = _summarize_mode(
                accumulators[name],
                mode_name=name,
                baseline_by_conv=base_by_conv,
                regression_pp=args.regression_pp,
            )

        provenance: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pipeline": effective_pipeline,
            "split": args.split,
            "split_role": SPLIT_ROLES[args.split],
            "dataset_sha256": dataset_sha256,
            "baseline_snapshot_sha256": baseline_snapshot_sha256,
            "prompt_sha256": qa_eval.PROMPT_SHA256,
            "git_sha": git_sha,
            "allow_private": {"active": True, "auto": False},
            "top_k": {"active": ACTIVE_TOP_K, "auto": AUTO_TOP_K},
            "budget": {"active": ACTIVE_BUDGET, "auto": AUTO_BUDGET},
            "strict_slot_parity": True,
            "stemmer": stem_meta["stemmer"],
            "non_standard_stemmer": stem_meta["non_standard_stemmer"],
        }
        if baseline_report_sha256 is not None:
            provenance["baseline_report_sha256"] = baseline_report_sha256
            provenance["regression_pp"] = round(float(args.regression_pp), 4)

        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "benchmark": "LoCoMo-10 (Snap Research public long-term conversational memory benchmark)",
            "source_url": LOCOMO_URL,
            "mode": run_mode,
            "provenance": provenance,
            "hardware": _hardware_info(),
            "dataset_stats": {
                "conversations": len(selected_convs),
                "conversation_indices": [i for i, _ in selected_convs],
                "total_sessions": total_sessions,
                "total_turns": total_turns,
                "turns_with_blip_caption": total_caption_turns,
                "credential_guarded_turns": total_cred_guarded_turns,
                "turn_next_edges": total_turn_next_edges,
                "total_qa_raw": total_qa_raw,
                "total_answerable_qa_cat1_to_4": total_answerable_all,
                "evaluated_answerable_qa_cat1_to_4": len(accumulators[modes[0][0]]["hit1"]),
                "evaluated_adversarial_qa_cat5": adv_accumulators[modes[0][0]]["total"],
                "skipped_missing_or_malformed_evidence": skipped_no_evidence,
                "indexing_total_seconds": round(embed_total_s, 1),
            },
            "metric_definitions": {
                "recall_at_1": "Fraction of evidence-linked QA items where at least one gold evidence dia_id appears at rank 1 (Hit@1).",
                "recall_at_3": "Fraction of evidence-linked QA items where at least one gold evidence dia_id appears in top 3 (Hit@3).",
                "recall_at_6": "Fraction of evidence-linked QA items where at least one gold evidence dia_id appears in top 6 (Hit@6).",
                "recall_at_8": "Fraction of evidence-linked QA items where at least one gold evidence dia_id appears in top 8 (Hit@8; matches active top_k=8).",
                "evidence_recall_at_3": "Mean fraction of all gold evidence dia_ids recovered in top 3 (important for Multi-Hop QA).",
                "evidence_recall_at_5": "Mean fraction of all gold evidence dia_ids recovered in top 5.",
                "evidence_recall_at_8": "Mean fraction of all gold evidence dia_ids recovered in top 8 (captures active multi-hop expansion up to 8 slots).",
                "mrr": "Mean Reciprocal Rank of the highest-ranked gold evidence dia_id.",
                "strict_slot_parity": "Each returned retrieval slot credits at most 1 primary_dia_id from prov_map (never multi-crediting source_dia_ids or shifting later slots up on duplicate primary_dia_id).",
                "denominator_parity_note": "Retrieval Recall@K uses n=1,535 evidence-linked Cat 1-4 QAs; end-to-end --qa-eval scores all n=1,540 Cat 1-4 QAs and keeps n=446 Cat 5 Adversarial strictly isolated in cat5_adversarial.",
                "credential_guard_note": "Turns matching security.contains_credential() are kept unedited and excluded by the real runtime guard, never sanitized.",
                "category_5_note": "LoCoMo Category 5 (Adversarial) questions are unanswerable premise-swapped queries; evaluated separately under purpose='auto' to measure backend abstention vs distractor-turn retrieval.",
            },
            "results_cat1_to_4": results_cat1_to_4,
            "results_cat5_adversarial_auto": {name: _summarize_adversarial(adv_accumulators[name]) for name, _ in modes},
        }

        if qa_runner is not None and qa_client is not None:
            report["qa_eval"] = {
                "reader_model": args.reader_model,
                "judge_model": args.judge_model,
                "judge_runs": args.judge_runs,
                "seed": args.seed,
                "stemmer": stem_meta["stemmer"],
                "non_standard_stemmer": stem_meta["non_standard_stemmer"],
                "prompt_sha256": qa_eval.PROMPT_SHA256,
                "reader_prompt_sha256": qa_eval.READER_PROMPT_SHA256,
                "judge_answerable_prompt_sha256": qa_eval.JUDGE_ANSWERABLE_PROMPT_SHA256,
                "judge_adversarial_prompt_sha256": qa_eval.JUDGE_ADVERSARIAL_PROMPT_SHA256,
                "usage": qa_client.usage_summary(),
                "results_cat1_to_4": {
                    name: qa_eval.summarize_qa_answerable(qa_answerable_records[name], CATEGORY_NAMES)
                    for name, _ in modes
                    if name in qa_target_modes
                },
                "cat5_adversarial": {
                    name: qa_eval.summarize_qa_adversarial(qa_adversarial_records[name])
                    for name, _ in modes
                    if name in qa_target_modes
                },
            }

        qa_eval.assert_no_secrets(report, secret_values=secret_values)

        if args.save_preds is not None and pred_rows:
            qa_eval.assert_no_secrets(pred_rows, secret_values=secret_values)
            args.save_preds.parent.mkdir(parents=True, exist_ok=True)
            with args.save_preds.open("w", encoding="utf-8") as fh:
                for row in pred_rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Saved {len(pred_rows)} QA prediction records to {args.save_preds}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nLoCoMo benchmark report saved to {args.output}")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    sys.exit(main())
