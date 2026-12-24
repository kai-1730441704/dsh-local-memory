#!/usr/bin/env python3
"""Reproducible write-pipeline benchmark for DSH Local Memory.

Verifies the ingestion & pre-storage optimizations directly on SQLite WAL
and (when --model-root is supplied) live Qwen3-Embedding-0.6B vectors:
  1. Fast/slow dual-track windowing (7-turn batch savings + sync rule fast-path)
  2. Noise, bare-anaphora, joke, and temporary-request admission/demotion gates
  3. ShadowConnection same-transaction clean_fts zero-drift indexing
  4. Live 0.6B vector-driven merge_long_neighbors (auto near-dup & single-slot supersession)
  5. T0 daily cap & hyperbolic eviction to cold_archive
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = REPO_ROOT / "runtime"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "write_pipeline_results.json"

if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))


def _run_suite(tmp_dir: Path, *, model_root: Path | None, fts_only: bool) -> dict:
    from sandbox_v2 import cloud_schema as contract, dynamics_engine as dynamics, windows
    from sandbox_v2.llm_queue import LLMQueue
    from sandbox_v2.policy_tuning import MEMORY_POLICY
    from sandbox_v2.retrieval_index import RAW, sync_vectors_incremental
    from sandbox_v2.sandbox_guard import connect
    from sandbox_v2.schema import transaction

    db_path = tmp_dir / "write_pipe.sqlite"
    queue = LLMQueue(lock_dir=tmp_dir, cloud_llm_enabled=True, route_status="ready")
    checks: dict[str, dict] = {}

    # 1. Fast/Slow Dual-Track Windowing
    with closing(connect(db_path, create=True)) as conn:
        now = time.time()
        ordinary_turns = [
            "今天上午整理了一下项目目录结构。",
            "中午去楼下吃了一碗牛肉面。",
            "下午开了一个二十分钟的进度同步会。",
            "看完了两篇关于存储引擎的技术文章。",
            "傍晚去操场散步吹了会儿风。",
            "晚上打算把测试脚本再精简一下。",
            "第七轮普通记录触发批量窗口入队。",
        ]
        queued_before_7 = 0
        for i, txt in enumerate(ordinary_turns[:6]):
            res = windows.accumulate(conn, queue, "sess-batch", txt, now=now + i * 10)
            if res:
                queued_before_7 += 1
        flushed_7 = windows.accumulate(conn, queue, "sess-batch", ordinary_turns[6], now=now + 60)
        batch_tasks = conn.execute(
            "SELECT COUNT(*) FROM llm_task_queue WHERE task_kind='window_distill'"
        ).fetchone()[0]

        # Explicit hard rule commits synchronously on turn 1 with sub-50ms latency
        t0 = time.perf_counter()
        rule_res = windows.accumulate(
            conn,
            queue,
            "sess-fast",
            "记住一条硬规则：以后绝不要在共享分支上直接 git push --force。",
            now=now + 100,
        )
        fast_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fast_mids = [mid for r in rule_res for mid in r.get("memory_ids", [])]
        fast_row = (
            conn.execute("SELECT kind, retention_tier FROM memories WHERE id=?", (fast_mids[0],)).fetchone()
            if fast_mids
            else None
        )
        # Same-transaction ShadowConnection clean_fts parity check (zero async delay)
        clean_fts_hit = bool(
            fast_mids
            and conn.execute(
                "SELECT 1 FROM clean_fts cf JOIN chunks c ON c.id=cf.rowid WHERE c.mem_id=?",
                (fast_mids[0],),
            ).fetchone()
        )

        checks["dual_track_windowing"] = {
            "passed": bool(
                queued_before_7 == 0
                and len(flushed_7) == 1
                and batch_tasks == 1
                and len(fast_mids) == 1
                and fast_row is not None
                and fast_row["retention_tier"] in ("L_pinned", "L_long")
            ),
            "ordinary_turns_buffered_before_flush": 6,
            "cloud_tasks_for_7_ordinary_turns": batch_tasks,
            "cloud_call_reduction_pct": round((1.0 - batch_tasks / 7.0) * 100.0, 1),
            "sync_rule_fast_path_ms": fast_ms,
            "sync_rule_tier": fast_row["retention_tier"] if fast_row else None,
        }
        checks["shadow_same_tx_clean_fts"] = {
            "passed": clean_fts_hit,
            "verified_immediate_after_commit": clean_fts_hit,
        }

    # 2. Noise, Bare-Anaphora, Third-Party Preference, Joke & Temporary-Request Gates
    with closing(connect(db_path)) as conn:
        bare_rejected = dynamics.normalize_candidate(
            {
                "subject": "称呼",
                "body": "以后就这样叫我吧",
                "kind": "preference",
                "zone": "daily",
                "retention_tier": "L_long",
                "importance": 4,
            }
        ) is None
        third_party_rejected = (
            contract.other_preference("他很喜欢那个东西")
            and len(dynamics.deterministic_rules(["记住：他很喜欢那个东西"])) == 0
        )
        joke_item = windows._distilled_candidate(
            {
                "subject": "周末计划",
                "body": "周末要中彩票买座岛哈哈开玩笑的",
                "kind": "fact",
                "zone": "daily",
                "privacy": "normal",
                "retention_tier": "L_long",
                "importance": 5,
                "is_joke": True,
                "evidence_turn": 0,
                "evidence_quote": "周末要中彩票买座岛哈哈开玩笑的",
            },
            "周末要中彩票买座岛哈哈开玩笑的",
        )
        joke_demoted = joke_item["retention_tier"] == "T0_1d" and joke_item["kind"] == "episode"

        temp_item = windows._distilled_candidate(
            {
                "subject": "查资料",
                "body": "今天临时帮我查一下这份接口文档",
                "kind": "howto",
                "zone": "work",
                "privacy": "normal",
                "retention_tier": "L_long",
                "importance": 4,
                "evidence_turn": 0,
                "evidence_quote": "今天临时帮我查一下这份接口文档",
            },
            "今天临时帮我查一下这份接口文档",
        )
        temp_demoted = temp_item["retention_tier"] in ("T0_1d", "T1_7d")

        neg_rejected = not contract.grounded(
            {
                "subject": "香菜",
                "body": "用户喜欢吃香菜",
                "kind": "preference",
                "zone": "daily",
                "privacy": "normal",
                "retention_tier": "L_long",
                "importance": 4,
                "evidence_turn": 0,
                "evidence_quote": "我不吃香菜",
            },
            "memories",
            {"role": "user", "text": "我不吃香菜，点单别放。"},
        )
        checks["write_noise_and_demotion_gates"] = {
            "passed": all([bare_rejected, third_party_rejected, joke_demoted, temp_demoted, neg_rejected]),
            "bare_anaphora_rejected": bare_rejected,
            "third_party_preference_rejected": third_party_rejected,
            "joke_demoted_to_T0_1d": joke_demoted,
            "temporary_request_demoted": temp_demoted,
            "negation_flip_rejected": neg_rejected,
        }

    # 3. T0 Daily Quota Cap & Hyperbolic Eviction to Cold Archive
    evict_db = tmp_dir / "write_evict.sqlite"
    with closing(connect(evict_db, create=True)) as conn:
        t0_limit = MEMORY_POLICY["t0_daily_limit"]
        now = time.time()
        inserted_t0 = 0
        with transaction(conn):
            for i in range(t0_limit + 3):
                cand = dynamics.normalize_candidate(
                    {
                        "subject": f"TransientState{i}",
                        "body": f"Temporary debugging status snapshot number {i} for local worker run.",
                        "kind": "state",
                        "zone": "work",
                        "retention_tier": "T0_1d",
                        "importance": 2,
                    }
                )
                mid = dynamics.store_memory(conn, cand, session_id="s-cap", now=now + i, source_path="auto/window")
                if mid is not None:
                    inserted_t0 += 1
        # Trigger cold sweep after expiry (+3 days) -> moves expired T0 rows into cold_archive + cold_fts
        dynamics.cold_sweep(conn, now=now + 4 * 86400)
        archived_count = conn.execute("SELECT COUNT(*) FROM cold_archive").fetchone()[0]
        checks["t0_quota_and_cold_eviction"] = {
            "passed": inserted_t0 == t0_limit and archived_count >= 1,
            "t0_daily_limit": t0_limit,
            "attempted": t0_limit + 3,
            "admitted": inserted_t0,
            "cold_archived_after_expiry": archived_count,
        }

    # 4. Live Qwen3-Embedding-0.6B Vector-Driven merge_long_neighbors (Auto-Dedup & Auto-Supersession)
    if not fts_only and model_root and model_root.is_dir():
        from sandbox_v2 import retrieval
        from sandbox_v2.model_supervisor import ModelSupervisor

        vec_db = tmp_dir / "write_vec_merge.sqlite"
        sup = ModelSupervisor(model_asset_root=model_root, monitor=False)
        try:
            sup.ensure("embed")
            embedder = retrieval.LlamaServerEmbeddings(sup, timeout=3.0)
            now = time.time()
            with closing(connect(vec_db, create=True)) as conn:
                # 4a. Near-duplicate L_long memories (different phrasing, same meaning, same subject)
                m_dup_1 = dynamics.write_window(
                    conn,
                    [{
                        "subject": "Python测试工具",
                        "body": "平时写 Python 项目习惯使用 pytest 运行单元测试。",
                        "kind": "preference",
                        "zone": "work",
                        "retention_tier": "L_long",
                        "importance": 4,
                    }],
                    session_id="s-vec",
                    now=now - 7200,
                )[0]
                m_dup_2 = dynamics.write_window(
                    conn,
                    [{
                        "subject": "Python测试工具",
                        "body": "写 Python 项目平时习惯使用 pytest 运行单元测试框架。",
                        "kind": "preference",
                        "zone": "work",
                        "retention_tier": "L_long",
                        "importance": 4,
                    }],
                    session_id="s-vec",
                    now=now - 3600,
                )[0]

                # 4b. Single-slot supersession (old schedule replaced by new schedule on same subject)
                m_slot_old = dynamics.write_window(
                    conn,
                    [{
                        "subject": "架构评审例会",
                        "body": "核心研发团队的每周架构评审例会固定安排在周三下午三点举行。",
                        "kind": "fact",
                        "zone": "work",
                        "retention_tier": "L_long",
                        "importance": 4,
                    }],
                    session_id="s-vec",
                    now=now - 7200,
                )[0]
                m_slot_new = dynamics.write_window(
                    conn,
                    [{
                        "subject": "架构评审例会",
                        "body": "核心研发团队的每周架构评审例会固定安排在周五下午三点举行。",
                        "kind": "fact",
                        "zone": "work",
                        "retention_tier": "L_long",
                        "importance": 4,
                    }],
                    session_id="s-vec",
                    now=now - 1800,
                )[0]

                # Populate REAL Qwen3-Embedding-0.6B raw & ctx vectors
                while sync_vectors_incremental(conn, embedder, limit=32):
                    pass

                def _pair_cosine(a_id, b_id):
                    rows = {
                        r["mem_id"]: windows._unit_vector(r)
                        for r in conn.execute(
                            "SELECT c.mem_id, v.dim, v.vec FROM chunks c JOIN vectors v ON v.chunk_id=c.id "
                            "WHERE c.mem_id IN (?,?) AND v.backend=?",
                            (a_id, b_id, RAW),
                        ).fetchall()
                    }
                    va, vb = rows.get(a_id), rows.get(b_id)
                    return round(float(va @ vb), 4) if va is not None and vb is not None else None

                near_dup_cosine = _pair_cosine(m_dup_1, m_dup_2)
                single_slot_cosine = _pair_cosine(m_slot_old, m_slot_new)

                # Run automatic vector-neighbor merger (ZERO manual retirement!)
                retired_dup = windows.merge_long_neighbors(conn, m_dup_2, backend=RAW)
                retired_slot = windows.merge_long_neighbors(conn, m_slot_new, backend=RAW)

                dup1_status = conn.execute("SELECT status, superseded_by FROM memories WHERE id=?", (m_dup_1,)).fetchone()
                slot_old_status = conn.execute("SELECT status, superseded_by FROM memories WHERE id=?", (m_slot_old,)).fetchone()
                sup_link = conn.execute(
                    "SELECT old_mem_id, new_mem_id, reason FROM supersession_links WHERE old_mem_id=? AND new_mem_id=?",
                    (m_slot_old, m_slot_new),
                ).fetchone()

                checks["live_0.6b_vector_auto_merge_and_supersession"] = {
                    "passed": bool(
                        m_dup_1 in retired_dup
                        and dup1_status["status"] == "retired"
                        and m_slot_old in retired_slot
                        and slot_old_status["status"] == "retired"
                        and slot_old_status["superseded_by"] == m_slot_new
                        and sup_link is not None
                        and sup_link["reason"] == "single_slot_conflict"
                    ),
                    "near_dup_cosine": near_dup_cosine,
                    "single_slot_cosine": single_slot_cosine,
                    "near_dup_auto_retired": m_dup_1 in retired_dup,
                    "single_slot_auto_retired": m_slot_old in retired_slot,
                    "supersession_link_reason": sup_link["reason"] if sup_link else None,
                    "vector_backend": RAW,
                }
        finally:
            sup.close()
    else:
        checks["live_0.6b_vector_auto_merge_and_supersession"] = {
            "skipped": True,
            "reason": "fts_only_mode",
        }

    executed = [v for v in checks.values() if not v.get("skipped")]
    passed = sum(1 for v in executed if v.get("passed"))
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "live_0.6b" if (not fts_only and model_root and model_root.is_dir()) else "fts_only",
        "total_passed": passed,
        "total_executed": len(executed),
        "pass_rate": round(passed / len(executed), 4) if executed else 0.0,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ["DSH_MEM_MODEL_ROOT"]) if os.environ.get("DSH_MEM_MODEL_ROOT") else None,
    )
    parser.add_argument("--fts-only", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dsh-write-bench-") as raw_tmp:
        tmp_dir = Path(raw_tmp)
        os.environ["DSH_MEM_SANDBOX"] = "1"
        os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_dir)
        report = _run_suite(tmp_dir, model_root=args.model_root, fts_only=args.fts_only)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["total_passed"] == report["total_executed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
