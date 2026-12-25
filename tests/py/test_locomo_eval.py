"""Offline unit tests for benchmarks/run_locomo.py and benchmarks/locomo_qa_eval.py."""

from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
from contextlib import closing
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = REPO_ROOT / "runtime"
BENCH_ROOT = REPO_ROOT / "benchmarks"
for _p in (str(REPO_ROOT), str(RUNTIME_ROOT), str(BENCH_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks import locomo_qa_eval as qa_eval
from benchmarks import run_locomo


def _make_sample_conversation(conv_num: int = 0) -> dict:
    return {
        "conversation": {
            "speaker_a": "Caroline",
            "speaker_b": "Melanie",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {
                    "speaker": "Caroline",
                    "dia_id": "D1:1",
                    "text": "I went to the LGBTQ support group yesterday and loved painting there.",
                },
                {
                    "speaker": "Melanie",
                    "dia_id": "D1:2",
                    "text": "That sounds wonderful! I also enjoy hiking on weekends.",
                    "blip_caption": "a trail in the mountains",
                },
                {
                    "speaker": "Caroline",
                    "dia_id": "D1:3",
                    "text": "I have been researching adoption agencies lately.",
                },
            ],
            "session_2_date_time": "10:37 am on 27 June, 2023",
            "session_2": [
                {
                    "speaker": "Caroline",
                    "dia_id": "D2:1",
                    "text": "The charity race raised awareness for mental health.",
                },
                {
                    "speaker": "Melanie",
                    "dia_id": "D2:2",
                    "text": "Congrats on finishing the race in 2023!",
                },
            ],
        },
        "qa": [
            {
                "question": "What did Caroline research?",
                "answer": "Adoption agencies",
                "evidence": ["D1:3"],
                "category": 4,
            },
            {
                "question": "What hobbies were mentioned across sessions?",
                "answer": "painting, hiking",
                "evidence": [],  # Missing evidence: excluded from retrieval, included in Cat 1-4 QA!
                "category": 1,
            },
            {
                "question": "What did Melanie research about astronomy?",
                "adversarial_answer": "black holes",
                "evidence": ["D1:3"],
                "category": 5,
            },
        ],
    }


def test_parse_session_date_real_locomo_and_iso():
    assert run_locomo.parse_session_date("1:56 pm on 8 May, 2023") == "2023-05-08T13:56:00+00:00"
    assert run_locomo.parse_session_date("10:37 am on 27 June, 2023") == "2023-06-27T10:37:00+00:00"
    assert run_locomo.parse_session_date("12:00 am on 1 January, 2023") == "2023-01-01T00:00:00+00:00"
    assert run_locomo.parse_session_date("12:15 pm on 15 October, 2023") == "2023-10-15T12:15:00+00:00"
    assert run_locomo.parse_session_date("2023-05-08T13:56:00Z") == "2023-05-08T13:56:00+00:00"
    assert run_locomo.parse_session_date("2023-05-08T13:56:00+00:00") == "2023-05-08T13:56:00+00:00"
    assert run_locomo.parse_session_date("2023-05-08") == "2023-05-08T00:00:00+00:00"
    assert run_locomo.parse_session_date("") is None
    assert run_locomo.parse_session_date("not a date at all") is None


def test_monotonic_intra_session_timestamps_and_db_observed_at(tmp_path: Path):
    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    from sandbox_v2.sandbox_guard import connect

    sample = _make_sample_conversation(0)
    db_path, rev_map, stats = run_locomo._build_conversation_db(
        tmp_path, 0, sample, embedder=None, pipeline="raw"
    )
    assert stats["turns"] == 5
    assert stats["turn_next_edges"] == 0
    assert len(rev_map) == 5

    with closing(connect(db_path, read_only=True)) as conn:
        rows = conn.execute(
            "SELECT m.id, m.observed_at, m.created_at, c.mtime "
            "FROM memories m JOIN chunks c ON c.mem_id = m.id ORDER BY m.id"
        ).fetchall()
        assert len(rows) == 5
        obs = [r["observed_at"] for r in rows]
        # Session 1 turns on 2023-05-08 13:56:01..03, Session 2 turns on 2023-06-27 10:37:01..02
        assert all(t.startswith("2023-05-08T13:56:") for t in obs[:3])
        assert all(t.startswith("2023-06-27T10:37:") for t in obs[3:])
        # Strictly monotonically increasing within sessions and across sessions.
        assert obs[0] < obs[1] < obs[2] < obs[3] < obs[4]
        for r in rows:
            assert r["observed_at"] == r["created_at"] == r["mtime"]
        edge_count = conn.execute("SELECT count(*) FROM edges WHERE type='turn_next'").fetchone()[0]
        assert edge_count == 0


def test_enriched_pipeline_wires_chunks_id_turn_next_and_depend(tmp_path: Path):
    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    from sandbox_v2.sandbox_guard import connect

    sample = _make_sample_conversation(0)
    db_path, _rev_map, stats = run_locomo._build_conversation_db(
        tmp_path, 1, sample, embedder=None, pipeline="enriched"
    )
    # Session 1 has 3 turns -> 2 intra-session edges; Session 2 has 2 turns -> 1 edge; total = 3.
    assert stats["turn_next_edges"] == 3

    with closing(connect(db_path, read_only=True)) as conn:
        chunk_rows = conn.execute("SELECT id, source FROM chunks ORDER BY id").fetchall()
        chunk_ids = [r["id"] for r in chunk_rows]
        assert len(chunk_ids) == 5

        edges = conn.execute(
            "SELECT src_id, dst_id, type, weight FROM edges WHERE type='turn_next' ORDER BY src_id, dst_id"
        ).fetchall()
        got_edges = [(r["src_id"], r["dst_id"], r["weight"]) for r in edges]
        expected_edges = [
            (chunk_ids[0], chunk_ids[1], 1.0),
            (chunk_ids[1], chunk_ids[2], 1.0),
            (chunk_ids[3], chunk_ids[4], 1.0),
        ]
        assert got_edges == expected_edges

        deps = conn.execute(
            "SELECT source_kind, source_id, target_kind, target_id FROM retrieval_dependencies "
            "WHERE source_kind='turn_lead' AND target_kind='ctx_lead'"
        ).fetchall()
        got_deps = {(r["source_id"], r["target_id"]) for r in deps}
        expected_deps = {
            (str(chunk_ids[0]), str(chunk_ids[1])),
            (str(chunk_ids[1]), str(chunk_ids[2])),
            (str(chunk_ids[3]), str(chunk_ids[4])),
        }
        assert expected_deps <= got_deps
        chunk_deps = conn.execute(
            "SELECT count(*) FROM retrieval_dependencies WHERE source_kind='chunk' AND target_kind='chunk'"
        ).fetchone()[0]
        assert chunk_deps == 0


def test_score_token_f1_em_single_normalization_and_cat1_multihop():
    # Single answer exact & article/punctuation/NFKC normalization
    res_exact = qa_eval.score_token_f1_em("The Adoption Agencies!", "an adoption agency", category=4)
    assert res_exact["f1"] == 1.0
    assert res_exact["em"] == 0.0  # singular vs plural normalized string differs before stemming

    res_nfkc = qa_eval.score_token_f1_em("Ａ ｍｅｎｔａｌ, and health.", "mental health", category=4)
    assert res_nfkc["f1"] == 1.0
    assert res_nfkc["em"] == 1.0

    # Integer gold answer parity (real locomo10.json has integer answers like 2022)
    res_int = qa_eval.score_token_f1_em("2022.", 2022, category=2)
    assert res_int["f1"] == 1.0
    assert res_int["em"] == 1.0

    # Cat 2 date with comma is NOT comma-split
    res_date = qa_eval.score_token_f1_em("7 May, 2023", "7 May 2023", category=2)
    assert res_date["f1"] == 1.0
    assert res_date["em"] == 1.0

    # Cat 1 comma-split multi-answer max-match (order-invariant)
    res_cat1_full = qa_eval.score_token_f1_em("hiking, painting", "painting, hiking", category=1)
    assert res_cat1_full["f1"] == 1.0
    assert res_cat1_full["em"] == 1.0

    # Cat 1 partial recovery (1 of 2 gold items matched) -> mean F1 = 0.5, EM = 0.0
    res_cat1_half = qa_eval.score_token_f1_em("painting", "painting, hiking", category=1)
    assert res_cat1_half["f1"] == pytest.approx(0.5, abs=1e-6)
    assert res_cat1_half["em"] == 0.0

    # Cat 1 duplicate spamming does not earn EM
    res_cat1_dup = qa_eval.score_token_f1_em("painting, hiking, painting", "painting, hiking", category=1)
    assert res_cat1_dup["em"] == 0.0


def test_wilson_ci95_bounds_and_validation():
    assert qa_eval.wilson_ci95(0, 0) == (0.0, 0.0)

    lo0, hi0 = qa_eval.wilson_ci95(0, 100)
    assert lo0 == 0.0
    assert 0.03 < hi0 < 0.04

    lo1, hi1 = qa_eval.wilson_ci95(100, 100)
    assert 0.96 < lo1 < 0.97
    assert hi1 == 1.0

    lo50, hi50 = qa_eval.wilson_ci95(50, 100)
    assert lo50 == pytest.approx(0.4038, abs=1e-3)
    assert hi50 == pytest.approx(0.5962, abs=1e-3)
    assert (lo50 + hi50) / 2.0 == pytest.approx(0.5, abs=1e-6)

    with pytest.raises(ValueError):
        qa_eval.wilson_ci95(-1, 10)
    with pytest.raises(ValueError):
        qa_eval.wilson_ci95(11, 10)


def test_dev2_test8_split_disjointness():
    synthetic = [{"id": i} for i in range(10)]
    dev2 = run_locomo.select_split_conversations(synthetic, split="dev2")
    test8 = run_locomo.select_split_conversations(synthetic, split="test8")
    all10 = run_locomo.select_split_conversations(synthetic, split="all")

    dev2_ids = {i for i, _ in dev2}
    test8_ids = {i for i, _ in test8}
    all_ids = {i for i, _ in all10}

    assert dev2_ids == {0, 1}
    assert test8_ids == {2, 3, 4, 5, 6, 7, 8, 9}
    assert dev2_ids.isdisjoint(test8_ids)
    assert (dev2_ids | test8_ids) == all_ids == set(range(10))


def test_dry_run_cost_zero_network_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(i) for i in range(4)]), encoding="utf-8")
    cache_file = tmp_path / "qa_cache.jsonl"

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Network call must never happen during --dry-run-cost")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    rc = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--split",
            "dev2",
            "--pipeline",
            "enriched",
            "--qa-eval",
            "--dry-run-cost",
            "--qa-cache",
            str(cache_file),
            "--reader-model",
            "gpt-4o-mini",
            "--judge-model",
            "gpt-4o-mini",
            "--judge-runs",
            "3",
            "--max-cost-usd",
            "2.5",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run_cost"] is True
    assert out["network_calls"] == 0
    assert out["split"] == "dev2"
    assert out["conversations"] == 2
    assert out["conversation_indices"] == [0, 1]
    assert out["n_cat1_to_4"] == 4
    assert out["n_cat5"] == 2
    assert out["estimated_calls"]["reader"] == 6
    assert out["estimated_calls"]["judge"] == 18
    assert out["estimated_cost_usd"]["total"] > 0
    assert out["within_budget"] is True
    assert out["prompt_sha256"] == qa_eval.PROMPT_SHA256


def test_tracked_path_refusal_for_save_preds_and_qa_cache(tmp_path: Path):
    tracked_preds = REPO_ROOT / "benchmarks" / "leaked_preds.jsonl"
    tracked_cache = REPO_ROOT / "qa_cache.jsonl"
    dataset = tmp_path / "mini.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0)]), encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing --save-preds inside git repository root"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--dry-run-cost",
                "--save-preds",
                str(tracked_preds),
                "--qa-cache",
                str(tmp_path / "ok_cache.jsonl"),
            ]
        )

    with pytest.raises(ValueError, match="Refusing --qa-cache inside git repository root"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--qa-eval",
                "--dry-run-cost",
                "--qa-cache",
                str(tracked_cache),
            ]
        )

    # External paths pass cleanly
    ext = qa_eval.validate_external_path(tmp_path / "preds.jsonl", REPO_ROOT, flag_name="--save-preds")
    assert ext == (tmp_path / "preds.jsonl").resolve()


def test_api_key_redaction_and_secret_leak_guard():
    fake_sk = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    fake_custom = "my-custom-runtime-secret-token-999"

    # Clean payload passes
    qa_eval.assert_no_secrets(
        {"schema_version": 2, "provenance": {"prompt_sha256": qa_eval.PROMPT_SHA256}},
        secret_values=(fake_custom,),
    )

    # Pattern match triggers SecretLeakError
    with pytest.raises(qa_eval.SecretLeakError):
        qa_eval.assert_no_secrets({"nested": [{"note": f"key={fake_sk}"}]})

    # Exact runtime secret triggers SecretLeakError
    with pytest.raises(qa_eval.SecretLeakError):
        qa_eval.assert_no_secrets({"err": f"header leaked {fake_custom}"}, secret_values=(fake_custom,))

    redacted = qa_eval.redact_secrets(
        f"Authorization: Bearer {fake_sk} and {fake_custom}", secret_values=(fake_custom,)
    )
    assert fake_sk not in redacted
    assert fake_custom not in redacted
    assert "[REDACTED]" in redacted


def test_offline_mocked_qa_eval_denominator_parity_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0)]), encoding="utf-8")
    out_json = tmp_path / "report.json"
    cache_path = tmp_path / "qa_cache.jsonl"
    preds_path = tmp_path / "preds.jsonl"

    monkeypatch.setenv("TEST_LOCOMO_API_KEY", "test-secret-value-not-logged-12345")

    call_log: list[dict] = []

    class _FakeResp:
        def __init__(self, payload: dict):
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _fake_urlopen(req, timeout=60):
        body = json.loads(req.data.decode("utf-8"))
        call_log.append(body)
        sys_msg = body["messages"][0]["content"]
        user_msg = body["messages"][1]["content"]
        if "benchmark grader" in sys_msg:
            if "adversarial" in sys_msg.lower():
                content = '{"verdict": 1}'
            else:
                # Simulate 2-1 majority vote disagreement on seed 1
                verdict = 0 if body.get("seed") == 1 else 1
                content = json.dumps({"verdict": verdict})
        else:
            if "astronomy" in user_msg.lower():
                content = "Not mentioned in the conversation."
            elif "hobbies" in user_msg.lower():
                content = "painting, hiking"
            else:
                content = "Adoption agencies"
        return _FakeResp(
            {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    rc = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--fts-only",
            "--pipeline",
            "enriched",
            "--split",
            "all",
            "--qa-eval",
            "--api-key-env",
            "TEST_LOCOMO_API_KEY",
            "--judge-runs",
            "3",
            "--seed",
            "0",
            "--qa-cache",
            str(cache_path),
            "--save-preds",
            str(preds_path),
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))

    # Schema & provenance metadata
    assert report["schema_version"] == 2
    prov = report["provenance"]
    assert prov["pipeline"] == "enriched"
    assert prov["split"] == "all"
    assert prov["top_k"] == {"active": 8, "auto": 6}
    assert prov["budget"] == {"active": 2400, "auto": 1200}
    assert prov["allow_private"] == {"active": True, "auto": False}
    assert prov["prompt_sha256"] == qa_eval.PROMPT_SHA256
    assert len(prov["dataset_sha256"]) == 64

    # Denominator parity: 1 evidence-linked retrieval QA vs 2 total Cat 1-4 QA vs 1 isolated Cat 5 QA
    ret = report["results_cat1_to_4"]["L3_fts5_only"]
    assert ret["evaluated_qa"] == 1
    assert "recall_at_8" in ret
    assert "evidence_recall_at_8" in ret

    qa_cat14 = report["qa_eval"]["results_cat1_to_4"]["L3_fts5_only"]
    assert qa_cat14["evaluated_qa"] == 2
    assert qa_cat14["j_score"] == 1.0  # majority of [1, 0, 1] is 1
    assert qa_cat14["judge_disagreement_rate"] == 1.0
    assert len(qa_cat14["j_score_ci95"]) == 2

    qa_cat5 = report["qa_eval"]["cat5_adversarial"]["L3_fts5_only"]
    assert qa_cat5["evaluated_qa"] == 1
    assert qa_cat5["abstention_j_score"] == 1.0
    assert qa_cat5["judge_disagreement_rate"] == 0.0

    # Predictions JSONL saved outside repo and secret-free
    pred_lines = preds_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(pred_lines) == 3
    assert "test-secret-value-not-logged-12345" not in out_json.read_text(encoding="utf-8")
    assert "test-secret-value-not-logged-12345" not in cache_path.read_text(encoding="utf-8")

    # Second run hits deterministic on-disk cache with ZERO additional HTTP calls
    calls_before = len(call_log)
    rc2 = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--fts-only",
            "--pipeline",
            "enriched",
            "--split",
            "all",
            "--qa-eval",
            "--api-key-env",
            "TEST_LOCOMO_API_KEY",
            "--judge-runs",
            "3",
            "--seed",
            "0",
            "--qa-cache",
            str(cache_path),
            "--output",
            str(out_json),
        ]
    )
    assert rc2 == 0
    assert len(call_log) == calls_before
    report2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert report2["qa_eval"]["usage"]["api_calls"] == 0
    assert report2["qa_eval"]["usage"]["cache_hits"] == 12


def test_budget_hard_cap_blocks_before_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TEST_BUDGET_KEY", "test-budget-key-value-99999")

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Budget cap must abort BEFORE making a network call")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    client = qa_eval.OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        api_key_env="TEST_BUDGET_KEY",
        cache_path=tmp_path / "budget_cache.jsonl",
        repo_root=REPO_ROOT,
        max_cost_usd=0.0,
    )
    with pytest.raises(qa_eval.BudgetExceededError):
        client.chat_completion(
            cache_key_obj={"k": "test"},
            model="gpt-4o-mini",
            system_prompt="sys",
            user_prompt="user",
            seed=0,
        )


def test_bitemporal_delegation_when_module_present(monkeypatch: pytest.MonkeyPatch):
    import types

    fake_bt = types.SimpleNamespace(
        parse_session_date=lambda raw: "2023-05-08T13:56:00+00:00" if raw == "custom" else None,
        anchor_view=lambda text, ref_ts_or_iso, tz=None: f"{text} [anchored:{ref_ts_or_iso}]",
    )
    monkeypatch.setattr(run_locomo, "_get_bitemporal_module", lambda: fake_bt)

    assert run_locomo.parse_session_date("custom") == "2023-05-08T13:56:00+00:00"
    assert run_locomo.anchor_view("went yesterday", "2023-05-08") == "went yesterday [anchored:2023-05-08]"
    ctx = qa_eval.format_reader_context(
        [
            {"text": "later", "observed_at": "2023-06-27T10:37:00+00:00"},
            {"text": "earlier", "observed_at": "2023-05-08T13:56:00+00:00"},
        ],
        anchor_fn=run_locomo.anchor_view,
    )
    lines = ctx.splitlines()
    assert lines[0] == "- earlier [anchored:2023-05-08T13:56:00+00:00]"
    assert lines[1] == "- later [anchored:2023-06-27T10:37:00+00:00]"


def test_reader_context_utc_anchor_and_sibling_order():
    from datetime import datetime

    # 7:55 pm on 9 June, 2023 UTC is 2023-06-10 03:55 +08:00; LoCoMo reader MUST anchor in UTC -> 2023-06-08!
    iso = run_locomo.parse_session_date("7:55 pm on 9 June, 2023")
    assert iso == "2023-06-09T19:55:00+00:00"
    obs_epoch = datetime.fromisoformat(iso).timestamp()
    ctx = qa_eval.format_reader_context(
        [
            {
                "text": "Caroline: I went to the museum yesterday.",
                "observed_at": obs_epoch,
                "sibling_context": [
                    {"role": "next", "text": "Melanie: Which exhibit was your favorite?"},
                    {"role": "prev", "text": "Melanie: How was your week?"},
                ],
            }
        ],
        anchor_fn=run_locomo.anchor_view,
    )
    lines = ctx.splitlines()
    assert lines == [
        "  [prev] Melanie: How was your week?",
        "- Caroline: I went to the museum yesterday (=2023-06-08).",
        "  [next] Melanie: Which exhibit was your favorite?",
    ]

