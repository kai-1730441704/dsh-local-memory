"""Offline unit tests for benchmarks/run_locomo.py and benchmarks/locomo_qa_eval.py."""

from __future__ import annotations

import builtins
import email.utils
import json
import os
import sys
import types
import urllib.request
from contextlib import closing
from datetime import datetime, timezone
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


def _block_imports(monkeypatch: pytest.MonkeyPatch, blocked_prefixes: tuple[str, ...]) -> None:
    real_import = builtins.__import__

    for mod_name in list(sys.modules):
        if any(mod_name == p or mod_name.startswith(p + ".") for p in blocked_prefixes):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if any(name == p or name.startswith(p + ".") for p in blocked_prefixes):
            raise ModuleNotFoundError(f"Blocked import of {name!r} for zero-dep test", name=name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)


def test_anti_nih_removed_duplicated_helpers():
    assert not hasattr(run_locomo, "_fallback_parse_session_date")
    assert not hasattr(run_locomo, "_MONTHS")
    assert not hasattr(run_locomo, "_LOCOMO_DATE_RE")
    assert not hasattr(run_locomo, "_DAY_MONTH_YEAR_RE")
    assert not hasattr(run_locomo, "_MONTH_DAY_YEAR_RE")
    assert not hasattr(run_locomo, "_batch_sync_vectors")
    assert not hasattr(qa_eval, "_SECRET_PATTERNS")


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

    # qa_eval._parse_epoch delegates to sandbox_v2.bitemporal.parse_session_date
    expected_epoch = datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc).timestamp()
    assert qa_eval._parse_epoch("1:56 pm on 8 May, 2023") == pytest.approx(expected_epoch)
    assert qa_eval._parse_epoch("2023-05-08T13:56:00Z") == pytest.approx(expected_epoch)
    assert qa_eval._parse_epoch(str(expected_epoch)) == pytest.approx(expected_epoch)


def test_monotonic_intra_session_timestamps_and_prov_map(tmp_path: Path):
    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    from sandbox_v2.sandbox_guard import connect

    sample = _make_sample_conversation(0)
    db_path, prov_map, stats = run_locomo._build_conversation_db(
        tmp_path, 0, sample, embedder=None, pipeline="raw"
    )
    assert stats["turns"] == 5
    assert stats["turn_next_edges"] == 0
    assert len(prov_map) == 5
    assert prov_map[1] == {"kind": "turn", "primary_dia_id": "D1:1", "source_dia_ids": ["D1:1"]}
    assert prov_map[3] == {"kind": "turn", "primary_dia_id": "D1:3", "source_dia_ids": ["D1:3"]}

    with closing(connect(db_path, read_only=True)) as conn:
        rows = conn.execute(
            "SELECT m.id, m.observed_at, m.created_at, c.mtime "
            "FROM memories m JOIN chunks c ON c.mem_id = m.id ORDER BY m.id"
        ).fetchall()
        assert len(rows) == 5
        obs = [r["observed_at"] for r in rows]
        assert all(t.startswith("2023-05-08T13:56:") for t in obs[:3])
        assert all(t.startswith("2023-06-27T10:37:") for t in obs[3:])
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
    db_path, _prov_map, stats = run_locomo._build_conversation_db(
        tmp_path, 1, sample, embedder=None, pipeline="enriched"
    )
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


def test_build_conversation_db_delegates_batch_sync_vectors(tmp_path: Path):
    os.environ["DSH_MEM_SANDBOX"] = "1"
    os.environ["DSH_MEM_SANDBOX_TEST_ROOT"] = str(tmp_path)
    from sandbox_v2 import retrieval_index

    class _FakeBatchEmbedder:
        name = retrieval_index.CTX

        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def embed(self, texts, **_kwargs):
            self.batch_sizes.append(len(texts))
            return [[0.1] + [0.0] * 1023 for _ in texts]

    sample = {
        "conversation": {
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Caroline", "dia_id": f"D1:{i}", "text": f"Turn {i} discussing mountain hiking."}
                for i in range(1, 10)
            ],
        },
        "qa": [],
    }
    embedder = _FakeBatchEmbedder()
    _, _, stats = run_locomo._build_conversation_db(
        tmp_path, 0, sample, embedder=embedder, pipeline="enriched"
    )
    # 9 turns * 2 shadow backends (RAW + CTX) = 18 vectors synced in batches of 16 + 2.
    assert stats["vectors_written"] == 18
    assert embedder.batch_sizes == [16, 2]


def test_nltk_porter_stemmer_parity_and_missing_nltk_fail_fast(monkeypatch: pytest.MonkeyPatch):
    # Official Snap Research PorterStemmer parity
    assert qa_eval.stem_token("caring") == "care"
    assert qa_eval.stem_token("organization") == "organ"
    res = qa_eval.score_token_f1_em("caring organization", "care organ", category=4)
    assert res["f1"] == 1.0
    assert res["stemmer"] == "nltk_porter"
    assert "non_standard_stemmer" not in res

    # Fail fast when nltk is unavailable unless --allow-stdlib-stem is explicitly set
    _block_imports(monkeypatch, ("nltk",))
    with pytest.raises(RuntimeError, match=r"requirements-eval\.txt.*--allow-stdlib-stem"):
        qa_eval.score_token_f1_em("painting", "painting", category=4)

    with pytest.raises(RuntimeError, match=r"requirements-eval\.txt.*--allow-stdlib-stem"):
        qa_eval.get_stemmer_metadata(allow_stdlib_stem=False, require=True)

    # Explicit opt-in uses approximate fallback and stamps provenance metadata
    approx = qa_eval.score_token_f1_em("Adoption Agencies", "adoption agency", category=4, allow_stdlib_stem=True)
    assert approx["f1"] == 1.0
    assert approx["stemmer"] == "stdlib_suffix_normalizer_v1_approx"
    assert approx["non_standard_stemmer"] is True

    meta = qa_eval.get_stemmer_metadata(allow_stdlib_stem=True, require=True)
    assert meta == {"stemmer": "stdlib_suffix_normalizer_v1_approx", "non_standard_stemmer": True}


def test_score_token_f1_em_single_normalization_and_cat1_multihop():
    res_exact = qa_eval.score_token_f1_em("The Adoption Agencies!", "an adoption agency", category=4)
    assert res_exact["f1"] == 1.0
    assert res_exact["em"] == 0.0

    res_nfkc = qa_eval.score_token_f1_em("Ａ ｍｅｎｔａｌ, and health.", "mental health", category=4)
    assert res_nfkc["f1"] == 1.0
    assert res_nfkc["em"] == 1.0

    res_int = qa_eval.score_token_f1_em("2022.", 2022, category=2)
    assert res_int["f1"] == 1.0
    assert res_int["em"] == 1.0

    res_date = qa_eval.score_token_f1_em("7 May, 2023", "7 May 2023", category=2)
    assert res_date["f1"] == 1.0
    assert res_date["em"] == 1.0

    res_cat1_full = qa_eval.score_token_f1_em("hiking, painting", "painting, hiking", category=1)
    assert res_cat1_full["f1"] == 1.0
    assert res_cat1_full["em"] == 1.0

    res_cat1_half = qa_eval.score_token_f1_em("painting", "painting, hiking", category=1)
    assert res_cat1_half["f1"] == pytest.approx(0.5, abs=1e-6)
    assert res_cat1_half["em"] == 0.0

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
    assert run_locomo.SPLIT_ROLES == {"dev2": "dev2_tune", "test8": "test8_locked", "all": "all"}


def test_dry_run_cost_zero_dep_blocks_httpx_and_nltk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(i) for i in range(4)]), encoding="utf-8")
    cache_file = tmp_path / "qa_cache.jsonl"

    _block_imports(monkeypatch, ("httpx", "nltk"))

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
    assert out["schema_version"] == 3
    assert out["dry_run_cost"] is True
    assert out["network_calls"] == 0
    assert out["split"] == "dev2"
    assert out["split_role"] == "dev2_tune"
    assert out["conversations"] == 2
    assert out["conversation_indices"] == [0, 1]
    assert out["n_cat1_to_4"] == 4
    assert out["n_cat5"] == 2
    assert out["estimated_calls"]["reader"] == 6
    assert out["estimated_calls"]["judge"] == 18
    assert out["estimated_cost_usd"]["total"] > 0
    assert out["within_budget"] is True
    assert out["prompt_sha256"] == qa_eval.PROMPT_SHA256


def test_external_path_guards_refuse_repo_paths(tmp_path: Path):
    dataset = tmp_path / "mini.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0)]), encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing --dataset inside git repository root"):
        run_locomo.main(["--dataset", str(REPO_ROOT / "benchmarks" / "locomo10.json"), "--dry-run-cost"])

    with pytest.raises(ValueError, match="Refusing --snapshot-save inside git repository root"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--dry-run-cost",
                "--snapshot-save",
                str(REPO_ROOT / "benchmarks" / "snap_leak"),
            ]
        )

    with pytest.raises(ValueError, match="Refusing --fork-from inside git repository root"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--dry-run-cost",
                "--fork-from",
                str(REPO_ROOT / "benchmarks" / "snap_leak"),
            ]
        )

    with pytest.raises(ValueError, match="Refusing --save-preds inside git repository root"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--dry-run-cost",
                "--save-preds",
                str(REPO_ROOT / "benchmarks" / "leaked_preds.jsonl"),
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
                str(REPO_ROOT / "qa_cache.jsonl"),
            ]
        )

    ext = qa_eval.validate_external_path(tmp_path / "preds.jsonl", REPO_ROOT, flag_name="--save-preds")
    assert ext == (tmp_path / "preds.jsonl").resolve()


def test_api_key_redaction_aiza_and_clean_benchmark_json():
    fake_sk = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    fake_google = "AIza" + "SyDummyKeyForUnitTest1234567890"
    fake_custom = "my-custom-runtime-secret-token-999"

    # Clean v3 benchmark JSON has zero false positives
    qa_eval.assert_no_secrets(
        {
            "schema_version": 3,
            "provenance": {
                "prompt_sha256": qa_eval.PROMPT_SHA256,
                "split_role": "dev2_tune",
                "stemmer": "nltk_porter",
                "strict_slot_parity": True,
            },
            "dataset_stats": {"credential_guarded_turns": 0},
            "metric_definitions": {
                "credential_guard_note": "Turns matching security.contains_credential() are excluded.",
            },
            "qa_eval": {
                "usage": {"prompt_tokens": 1200, "completion_tokens": 45},
                "results_cat1_to_4": {"L3_fts5_only": {"token_f1": 0.75}},
            },
        },
        secret_values=(fake_custom,),
    )

    with pytest.raises(qa_eval.SecretLeakError):
        qa_eval.assert_no_secrets({"nested": [{"note": f"key={fake_sk}"}]})

    with pytest.raises(qa_eval.SecretLeakError):
        qa_eval.assert_no_secrets({"nested": [{"note": f"google {fake_google}"}]})

    with pytest.raises(qa_eval.SecretLeakError):
        qa_eval.assert_no_secrets({"err": f"header leaked {fake_custom}"}, secret_values=(fake_custom,))

    redacted = qa_eval.redact_secrets(
        f"Authorization: Bearer {fake_sk} google={fake_google} custom={fake_custom}",
        secret_values=(fake_custom,),
    )
    assert fake_sk not in redacted
    assert fake_google not in redacted
    assert fake_custom not in redacted
    assert "[REDACTED]" in redacted

    # Pure pattern-based AIza redaction without passing secret_values
    redacted_aiza_only = qa_eval.redact_secrets(f"failed request key={fake_google}")
    assert fake_google not in redacted_aiza_only
    assert "[REDACTED]" in redacted_aiza_only


def test_httpx_mock_transport_retry_after_and_jitter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import httpx

    monkeypatch.setenv("TEST_RETRY_KEY", "test-retry-secret-value-12345")

    # Unit check Retry-After parsing: numeric, HTTP-date, clamping [0.5, 60.0]
    assert qa_eval.parse_retry_after("3") == 3.0
    assert qa_eval.parse_retry_after("0.1") == 0.5
    assert qa_eval.parse_retry_after("120") == 60.0
    now = 1_700_000_000.0
    http_date_12s = email.utils.formatdate(now + 12.0, usegmt=True)
    assert qa_eval.parse_retry_after(http_date_12s, now=now) == pytest.approx(12.0, abs=1.0)
    http_date_past = email.utils.formatdate(now - 30.0, usegmt=True)
    assert qa_eval.parse_retry_after(http_date_past, now=now) == 0.5
    assert qa_eval.parse_retry_after("not-a-date") is None

    # MockTransport: 1st call 429 w/ Retry-After: 4 -> 2nd call 503 w/o header (jitter) -> 3rd call 200
    attempts = 0
    sleep_calls: list[float] = []
    jitter_args: list[tuple[float, float]] = []

    def _fake_sleep(secs: float) -> None:
        sleep_calls.append(secs)

    def _fake_uniform(a: float, b: float) -> float:
        jitter_args.append((a, b))
        return (a + b) / 2.0

    monkeypatch.setattr(qa_eval.time, "sleep", _fake_sleep)
    monkeypatch.setattr(qa_eval.random, "uniform", _fake_uniform)

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "4"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Adoption agencies"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(_handler)
    with qa_eval.OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        api_key_env="TEST_RETRY_KEY",
        cache_path=tmp_path / "retry_cache.jsonl",
        repo_root=REPO_ROOT,
        max_retries=4,
        transport=transport,
    ) as client:
        out = client.chat_completion(
            cache_key_obj={"k": "retry-test"},
            model="gpt-4o-mini",
            system_prompt="sys",
            user_prompt="user",
            seed=0,
        )
        assert out == "Adoption agencies"
        assert attempts == 3
        assert sleep_calls[0] == 4.0
        # Attempt index 1 -> cap = min(8.0, 1.5 * 2**1) = 3.0 -> midpoint 1.5
        assert jitter_args == [(0.0, 3.0)]
        assert sleep_calls[1] == pytest.approx(1.5)
        assert client._client is not None
    assert client._client is None


def test_offline_mocked_qa_eval_denominator_parity_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import httpx

    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0)]), encoding="utf-8")
    out_json = tmp_path / "report.json"
    cache_path = tmp_path / "qa_cache.jsonl"
    preds_path = tmp_path / "preds.jsonl"

    monkeypatch.setenv("TEST_LOCOMO_API_KEY", "test-secret-value-not-logged-12345")

    call_log: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        call_log.append(body)
        sys_msg = body["messages"][0]["content"]
        user_msg = body["messages"][1]["content"]
        if "benchmark grader" in sys_msg:
            if "adversarial" in sys_msg.lower():
                content = '{"verdict": 1}'
            else:
                verdict = 0 if body.get("seed") == 1 else 1
                content = json.dumps({"verdict": verdict})
        else:
            if "astronomy" in user_msg.lower():
                content = "Not mentioned in the conversation."
            elif "hobbies" in user_msg.lower():
                content = "painting, hiking"
            else:
                content = "Adoption agencies"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    transport = httpx.MockTransport(_handler)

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
        ],
        qa_transport=transport,
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))

    # Schema v3 & provenance metadata
    assert report["schema_version"] == 3
    prov = report["provenance"]
    assert prov["pipeline"] == "enriched"
    assert prov["split"] == "all"
    assert prov["split_role"] == "all"
    assert prov["baseline_snapshot_sha256"] is None
    assert prov["strict_slot_parity"] is True
    assert prov["stemmer"] == "nltk_porter"
    assert prov["non_standard_stemmer"] is False
    assert prov["top_k"] == {"active": 8, "auto": 6}
    assert prov["budget"] == {"active": 2400, "auto": 1200}
    assert prov["allow_private"] == {"active": True, "auto": False}
    assert prov["prompt_sha256"] == qa_eval.PROMPT_SHA256
    assert len(prov["dataset_sha256"]) == 64

    # Denominator parity + by_conversation + regressions + Cat 5 fp_breakdown
    ret = report["results_cat1_to_4"]["L3_fts5_only"]
    assert ret["evaluated_qa"] == 1
    assert "recall_at_8" in ret
    assert "evidence_recall_at_8" in ret
    assert "0" in ret["by_conversation"]
    assert ret["regressions"] == []

    adv_ret = report["results_cat5_adversarial_auto"]["L3_fts5_only"]
    bd = adv_ret["fp_breakdown"]
    assert (
        bd["actor_missing"]
        + bd["veto_bypass_high_rr"]
        + bd["low_margin_fp"]
        + bd["non_actor_premise_swap"]
        == bd["non_empty"]
    )
    assert bd["total"] == adv_ret["evaluated_qa"] == 1

    qa_cat14 = report["qa_eval"]["results_cat1_to_4"]["L3_fts5_only"]
    assert qa_cat14["evaluated_qa"] == 2
    assert qa_cat14["j_score"] == 1.0
    assert qa_cat14["judge_disagreement_rate"] == 1.0
    assert len(qa_cat14["j_score_ci95"]) == 2

    qa_cat5 = report["qa_eval"]["cat5_adversarial"]["L3_fts5_only"]
    assert qa_cat5["evaluated_qa"] == 1
    assert qa_cat5["abstention_j_score"] == 1.0
    assert qa_cat5["judge_disagreement_rate"] == 0.0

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
        ],
        qa_transport=transport,
    )
    assert rc2 == 0
    assert len(call_log) == calls_before
    report2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert report2["qa_eval"]["usage"]["api_calls"] == 0
    assert report2["qa_eval"]["usage"]["cache_hits"] == 12


def test_qa_eval_cli_missing_nltk_fail_fast_and_allow_stdlib_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import httpx

    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0)]), encoding="utf-8")
    out_json = tmp_path / "report_stdlib.json"
    cache_path = tmp_path / "qa_cache_stdlib.jsonl"
    monkeypatch.setenv("TEST_STDLIB_KEY", "test-stdlib-key-value-12345")

    _block_imports(monkeypatch, ("nltk",))

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        content = '{"verdict": 1}' if "benchmark grader" in sys_msg else "Adoption agencies"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(_handler)

    # Without --allow-stdlib-stem -> fails fast before network
    with pytest.raises(RuntimeError, match=r"requirements-eval\.txt.*--allow-stdlib-stem"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--fts-only",
                "--qa-eval",
                "--api-key-env",
                "TEST_STDLIB_KEY",
                "--judge-runs",
                "1",
                "--qa-cache",
                str(cache_path),
                "--output",
                str(out_json),
            ],
            qa_transport=transport,
        )

    # With --allow-stdlib-stem -> succeeds and marks non_standard_stemmer=True
    rc = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--fts-only",
            "--qa-eval",
            "--allow-stdlib-stem",
            "--api-key-env",
            "TEST_STDLIB_KEY",
            "--judge-runs",
            "1",
            "--qa-cache",
            str(cache_path),
            "--output",
            str(out_json),
        ],
        qa_transport=transport,
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["provenance"]["stemmer"] == "stdlib_suffix_normalizer_v1_approx"
    assert report["provenance"]["non_standard_stemmer"] is True
    assert report["qa_eval"]["stemmer"] == "stdlib_suffix_normalizer_v1_approx"
    assert report["qa_eval"]["non_standard_stemmer"] is True


def test_budget_hard_cap_blocks_before_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import httpx

    monkeypatch.setenv("TEST_BUDGET_KEY", "test-budget-key-value-99999")

    def _forbid_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Budget cap must abort BEFORE making a network call")

    client = qa_eval.OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        api_key_env="TEST_BUDGET_KEY",
        cache_path=tmp_path / "budget_cache.jsonl",
        repo_root=REPO_ROOT,
        max_cost_usd=0.0,
        transport=httpx.MockTransport(_forbid_request),
    )
    with pytest.raises(qa_eval.BudgetExceededError):
        client.chat_completion(
            cache_key_obj={"k": "test"},
            model="gpt-4o-mini",
            system_prompt="sys",
            user_prompt="user",
            seed=0,
        )
    assert client._client is None


def test_snapshot_save_fork_sha256_and_tamper_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0), _make_sample_conversation(1)]), encoding="utf-8")
    snap_dir = tmp_path / "frozen_snap"
    out_save = tmp_path / "save_report.json"
    out_fork = tmp_path / "fork_report.json"

    rc1 = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--fts-only",
            "--split",
            "dev2",
            "--pipeline",
            "enriched",
            "--snapshot-save",
            str(snap_dir),
            "--output",
            str(out_save),
        ]
    )
    assert rc1 == 0
    manifest_path = snap_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["pipeline"] == "enriched"
    assert set(manifest["conversations"].keys()) == {"0", "1"}
    assert (snap_dir / "locomo_conv_00.sqlite").is_file()
    assert (snap_dir / "locomo_conv_01.sqlite").is_file()
    orig_db0_bytes = (snap_dir / "locomo_conv_00.sqlite").read_bytes()

    save_report = json.loads(out_save.read_text(encoding="utf-8"))
    snap_sha = save_report["provenance"]["baseline_snapshot_sha256"]
    assert isinstance(snap_sha, str) and len(snap_sha) == 64
    assert save_report["provenance"]["split_role"] == "dev2_tune"

    # Forking must NOT rebuild conversation DBs and must preserve snapshot read-only
    def _forbid_build(*_args, **_kwargs):
        raise AssertionError("_build_conversation_db must not be called during --fork-from")

    monkeypatch.setattr(run_locomo, "_build_conversation_db", _forbid_build)

    rc2 = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--fts-only",
            "--split",
            "dev2",
            "--fork-from",
            str(snap_dir),
            "--output",
            str(out_fork),
        ]
    )
    assert rc2 == 0
    fork_report = json.loads(out_fork.read_text(encoding="utf-8"))
    assert fork_report["provenance"]["baseline_snapshot_sha256"] == snap_sha
    assert fork_report["provenance"]["pipeline"] == "enriched"
    assert (snap_dir / "locomo_conv_00.sqlite").read_bytes() == orig_db0_bytes
    assert (
        fork_report["results_cat1_to_4"]["L3_fts5_only"]["recall_at_8"]
        == save_report["results_cat1_to_4"]["L3_fts5_only"]["recall_at_8"]
    )

    # Tampering with a frozen DB triggers SHA-256 verification failure
    db0 = snap_dir / "locomo_conv_00.sqlite"
    db0.write_bytes(orig_db0_bytes + b"TAMPER")
    with pytest.raises(ValueError, match="Snapshot SHA-256 verification failed"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--fts-only",
                "--split",
                "dev2",
                "--fork-from",
                str(snap_dir),
                "--output",
                str(tmp_path / "tampered.json"),
            ]
        )


def test_prov_map_strict_slot_parity():
    # A multi-source facet slot credits ONLY its single primary_dia_id, never source_dia_ids.
    prov_map = {
        10: {"kind": "facet", "primary_dia_id": "D1:1", "source_dia_ids": ["D1:1", "D1:2", "D1:3"]},
        11: {"kind": "turn", "primary_dia_id": "D1:1", "source_dia_ids": ["D1:1"]},
        12: {"kind": "turn", "primary_dia_id": "D1:9", "source_dia_ids": ["D1:9"]},
        13: {"kind": "turn", "primary_dia_id": "D1:2", "source_dia_ids": ["D1:2"]},
    }

    # Case 1: Single facet slot cannot claim 2/2 evidence recall on {D1:1, D1:2}
    single_slot = run_locomo.rank_items_strict_slot_parity([{"mem_id": 10}], prov_map)
    assert single_slot == ["D1:1"]
    scored_single = run_locomo.score_ranked_slots(single_slot, {"D1:1", "D1:2"})
    assert scored_single["hit1"] == 1
    assert scored_single["ev_r3"] == pytest.approx(0.5)
    assert scored_single["ev_r8"] == pytest.approx(0.5)

    # Case 2: Duplicate primary_dia_id at slot 2 stays None so slot 4 (D1:2) does NOT shift into top 3!
    items = [{"mem_id": 10}, {"mem_id": 11}, {"mem_id": 12}, {"mem_id": 13}]
    slots = run_locomo.rank_items_strict_slot_parity(items, prov_map)
    assert slots == ["D1:1", None, "D1:9", "D1:2"]

    scored_d2 = run_locomo.score_ranked_slots(slots, {"D1:2"})
    assert scored_d2["hit3"] == 0
    assert scored_d2["hit6"] == 1
    assert scored_d2["mrr"] == pytest.approx(0.25)

    scored_both = run_locomo.score_ranked_slots(slots, {"D1:1", "D1:2"})
    assert scored_both["ev_r3"] == pytest.approx(0.5)
    assert scored_both["ev_r5"] == pytest.approx(1.0)


def test_baseline_report_per_conversation_deltas_and_regression_detection(tmp_path: Path):
    # Direct unit test of compute_baseline_regressions
    baseline_by_conv = {
        "0": {"n": 10, "recall_at_8": 0.90, "mrr": 0.70},
        "1": {"n": 10, "recall_at_8": 0.80, "mrr": 0.60},
        "2": {"n": 10, "recall_at_8": 0.75, "mrr": 0.50},
    }
    current_by_conv = {
        "0": {"n": 10, "recall_at_8": 0.88, "mrr": 0.70},  # exact 2.0pp drop -> NOT > 2.0
        "1": {"n": 10, "recall_at_8": 0.76, "mrr": 0.59},  # 4.0pp R@8 drop -> flagged
        "2": {"n": 10, "recall_at_8": 0.76, "mrr": 0.45},  # 5.0pp MRR drop -> flagged
    }
    annotated, regressions = run_locomo.compute_baseline_regressions(
        current_by_conv, baseline_by_conv, mode_name="L0_dual_0.6b_c1", regression_pp=2.0
    )
    assert annotated["0"]["delta_recall_at_8_pp"] == -2.0
    assert annotated["1"]["delta_recall_at_8_pp"] == -4.0
    assert annotated["2"]["delta_mrr_pp"] == -5.0
    assert len(regressions) == 2
    assert regressions[0]["conv_idx"] == 1
    assert regressions[0]["metrics"] == ["recall_at_8"]
    assert regressions[1]["conv_idx"] == 2
    assert regressions[1]["metrics"] == ["mrr"]

    # End-to-end CLI check with --baseline-report & --regression-pp
    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0), _make_sample_conversation(1)]), encoding="utf-8")
    base_json = tmp_path / "baseline_report.json"
    base_json.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "results_cat1_to_4": {
                    "L3_fts5_only": {
                        "by_conversation": {
                            "0": {"n": 1, "recall_at_8": 1.0, "mrr": 1.0},
                            "1": {"n": 1, "recall_at_8": 0.0, "mrr": 0.0},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    # Create a conv where conv 0 cannot be retrieved at rank 1 by sabotaging query in dataset copy
    degraded_convs = [_make_sample_conversation(0), _make_sample_conversation(1)]
    degraded_convs[0]["qa"][0]["question"] = "Unmatched xyzzy query with no lexical overlap?"
    degraded_dataset = tmp_path / "degraded_locomo.json"
    degraded_dataset.write_text(json.dumps(degraded_convs), encoding="utf-8")

    out_json = tmp_path / "cur_report.json"
    rc = run_locomo.main(
        [
            "--dataset",
            str(degraded_dataset),
            "--fts-only",
            "--split",
            "dev2",
            "--baseline-report",
            str(base_json),
            "--regression-pp",
            "2.0",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    l3 = rep["results_cat1_to_4"]["L3_fts5_only"]
    assert l3["by_conversation"]["0"]["delta_recall_at_8_pp"] == -100.0
    assert len(l3["regressions"]) == 1
    assert l3["regressions"][0]["conv_idx"] == 0
    assert set(l3["regressions"][0]["metrics"]) == {"recall_at_8", "mrr"}
    assert len(rep["provenance"]["baseline_report_sha256"]) == 64


def test_cat5_fp_4_bucket_classification_and_aggregation():
    # Empty -> abstention (None)
    assert qa_eval.classify_cat5_fp_bucket([], {"queried_actors": ["Melanie"]}) is None

    # 1. actor_missing: not queried_actors
    item_no_actor = [
        {"parts": {"rr": 0.85, "literal": False, "rr_evidence": {"queried_actors": [], "vetoed_count": 0}}}
    ]
    assert qa_eval.classify_cat5_fp_bucket(item_no_actor, {}) == "actor_missing"

    # 2. veto_bypass_high_rr: queried_actors & vetoed_count > 0 & best_rr >= 0.72
    item_veto_bypass = [
        {
            "parts": {
                "rr": 0.78,
                "literal": False,
                "rr_evidence": {"queried_actors": ["Melanie"], "vetoed_count": 2, "veto_gap": 0.4},
            }
        }
    ]
    assert qa_eval.classify_cat5_fp_bucket(item_veto_bypass, {}) == "veto_bypass_high_rr"

    # 3a. low_margin_fp via best_rr < 0.50
    item_low_rr = [
        {
            "parts": {
                "rr": 0.42,
                "literal": False,
                "rr_evidence": {"queried_actors": ["Melanie"], "vetoed_count": 0},
            }
        }
    ]
    assert qa_eval.classify_cat5_fp_bucket(item_low_rr, {}) == "low_margin_fp"

    # 3b. low_margin_fp via literal_track rescue
    item_literal_rescue = [
        {
            "parts": {
                "rr": 0.62,
                "literal": True,
                "rr_evidence": {"queried_actors": ["Melanie"], "vetoed_count": 0},
            }
        }
    ]
    assert qa_eval.classify_cat5_fp_bucket(item_literal_rescue, {}) == "low_margin_fp"

    # 3c. low_margin_fp via vetoed_count > 0 and veto_gap < 1.0 (with best_rr < 0.72)
    item_small_gap = [
        {
            "parts": {
                "rr": 0.65,
                "literal": False,
                "rr_evidence": {"queried_actors": ["Melanie"], "vetoed_count": 1, "veto_gap": 0.35},
            }
        }
    ]
    assert qa_eval.classify_cat5_fp_bucket(item_small_gap, {}) == "low_margin_fp"

    # 4. non_actor_premise_swap: queried_actors, vetoed_count == 0, best_rr >= 0.50, not literal_track
    item_premise_swap = [
        {
            "parts": {
                "rr": 0.68,
                "literal": False,
                "rr_evidence": {"queried_actors": ["Melanie"], "vetoed_count": 0},
            }
        }
    ]
    assert qa_eval.classify_cat5_fp_bucket(item_premise_swap, {}) == "non_actor_premise_swap"

    # Aggregation sums exactly to non_empty
    records = [
        {"items": [], "meta": {}},
        {"items": item_no_actor, "meta": {}},
        {"items": item_veto_bypass, "meta": {}},
        {"items": item_low_rr, "meta": {}},
        {"items": item_literal_rescue, "meta": {}},
        {"items": item_small_gap, "meta": {}},
        {"items": item_premise_swap, "meta": {}},
    ]
    bd = qa_eval.aggregate_cat5_fp_breakdown(records)
    assert bd["total"] == 7
    assert bd["non_empty"] == 6
    assert bd["actor_missing"] == 1
    assert bd["veto_bypass_high_rr"] == 1
    assert bd["low_margin_fp"] == 3
    assert bd["non_actor_premise_swap"] == 1
    assert (
        bd["actor_missing"]
        + bd["veto_bypass_high_rr"]
        + bd["low_margin_fp"]
        + bd["non_actor_premise_swap"]
        == bd["non_empty"]
    )


def test_bitemporal_delegation(monkeypatch: pytest.MonkeyPatch):
    fake_bt = types.SimpleNamespace(
        parse_session_date=lambda raw: "2023-05-08T13:56:00+00:00" if raw == "custom" else None,
        anchor_view=lambda text, ref_ts_or_iso, tz=None: f"{text} [anchored:{ref_ts_or_iso}]",
    )
    monkeypatch.setattr(run_locomo, "bitemporal", fake_bt)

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


def test_assert_no_secrets_allows_benign_english_prose_and_blocks_real_secrets():
    # Benign LoCoMo English prose containing "basic <word>" must NEVER raise SecretLeakError
    qa_eval.assert_no_secrets(
        {
            "prediction": "She took basic photography classes and learned basic necessities.",
            "extra": ["basic obedience training", "basic woodworking skills"],
        }
    )

    fake_sk = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    fake_google = "AIza" + "SyDummyKeyForUnitTest1234567890"
    fake_bearer = "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456"
    fake_pem = (
        "-----BEGIN "
        + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC\n-----END "
        + "PRIVATE KEY-----"
    )
    fake_basic_hdr = "Authorization: Basic " + "QWxhZGRpbjpvcGVuIHNlc2FtZQ=="

    for payload in (
        {"prediction": fake_google},
        {"prediction": fake_sk},
        {"prediction": fake_bearer},
        {"prediction": fake_pem},
        {"prediction": fake_basic_hdr},
    ):
        with pytest.raises(qa_eval.SecretLeakError):
            qa_eval.assert_no_secrets(payload)


def test_fork_from_refuses_fts_only_snapshot_in_full_dual_mode(tmp_path: Path):
    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0), _make_sample_conversation(1)]), encoding="utf-8")
    snap_dir = tmp_path / "fts_snap"
    fake_model_root = tmp_path / "fake_models"
    fake_model_root.mkdir()

    rc = run_locomo.main(
        [
            "--dataset",
            str(dataset),
            "--fts-only",
            "--split",
            "dev2",
            "--snapshot-save",
            str(snap_dir),
            "--output",
            str(tmp_path / "save.json"),
        ]
    )
    assert rc == 0

    with pytest.raises(
        ValueError,
        match=r"Cannot fork an fts_only snapshot into full_dual_0\.6b mode \(vectors missing\)\.",
    ):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--model-root",
                str(fake_model_root),
                "--split",
                "dev2",
                "--fork-from",
                str(snap_dir),
                "--output",
                str(tmp_path / "fork_full.json"),
            ]
        )


def test_supervisor_closed_when_ensure_rerank_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sandbox_v2 import model_supervisor

    dataset = tmp_path / "mini_locomo.json"
    dataset.write_text(json.dumps([_make_sample_conversation(0)]), encoding="utf-8")
    fake_model_root = tmp_path / "fake_models"
    fake_model_root.mkdir()

    events: dict[str, object] = {"ensured": [], "closed": 0}

    class _FakeSupervisor:
        def __init__(self, *, model_asset_root, monitor=False):
            self.model_asset_root = model_asset_root
            self.monitor = monitor

        def ensure(self, kind: str) -> None:
            events["ensured"].append(kind)
            if kind == "rerank":
                raise RuntimeError("simulated rerank startup failure")

        def close(self) -> None:
            events["closed"] = int(events["closed"]) + 1

    monkeypatch.setattr(model_supervisor, "ModelSupervisor", _FakeSupervisor)

    with pytest.raises(RuntimeError, match="simulated rerank startup failure"):
        run_locomo.main(
            [
                "--dataset",
                str(dataset),
                "--model-root",
                str(fake_model_root),
                "--split",
                "dev2",
                "--limit-convs",
                "1",
                "--output",
                str(tmp_path / "failed_gpu.json"),
            ]
        )

    assert events["ensured"] == ["embed", "rerank"]
    assert events["closed"] == 1


def test_wave0_r2_assert_no_secrets_serialized_dict_and_bearer_prose():
    # Benign English bearer prose passes
    qa_eval.assert_no_secrets(
        {
            "prediction": "He is the bearer of bad news about bearer bonds.",
            "Authorization": "Bearer [REDACTED]",
        }
    )
    # Dict-level api_key with unprefixed secret is caught on serialized check
    with pytest.raises(qa_eval.SecretLeakError):
        qa_eval.assert_no_secrets({"api_key": "unprefixed_live_secret_value"})


def test_qa_eval_secret_leak_no_cache_poisoning_pre_truncation_and_containers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert qa_eval.redact_secrets(None) == ""
    red_container = qa_eval.redact_secrets({"passwords": ["hunter2"]})
    assert "hunter2" not in red_container and "[REDACTED]" in red_container

    # Bytes payloads and bytes dict keys/values are caught by assert_no_secrets
    for b_payload in (
        b"sk_" + b"live_1234567890abcdef",
        {"token": b"my_live_secret_token_999"},
        {b"password": b"my_live_pass_999"},
    ):
        with pytest.raises(qa_eval.SecretLeakError):
            qa_eval.assert_no_secrets(b_payload)

    # Cyclic dicts, tuple keys, frozensets, and depth-1200 dicts never RecursionError/TypeError
    qa_eval.assert_no_secrets({("a", "b"): "clean", "tags": frozenset({"ok"})})
    cyc: dict = {}
    cyc["self"] = cyc
    qa_eval.assert_no_secrets(cyc)
    deep: dict = {"x": "clean"}
    for _ in range(1200):
        deep = {"a": deep}
    qa_eval.assert_no_secrets(deep)

    class _FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json = json_data or {}
            self.headers: dict[str, str] = {}

        def json(self):
            return self._json

    class _FakeClient:
        def __init__(self, resp):
            self._resp = resp

        def post(self, *args, **kwargs):
            return self._resp

    secret_key = "custom-provider-live-key-9876543210abcdef"
    monkeypatch.setenv("DSH_TEST_QA_LEAK_KEY", secret_key)
    cli = qa_eval.OpenAICompatClient(
        base_url="https://api.example.test/v1",
        api_key_env="DSH_TEST_QA_LEAK_KEY",
        cache_path=tmp_path / "leak_cache.jsonl",
        repo_root=REPO_ROOT,
        max_cost_usd=1.0,
        max_retries=1,
    )
    # P0-8: Leaked content must NOT poison self._cache across repeated calls
    cli._client = _FakeClient(
        _FakeResp(200, json_data={"choices": [{"message": {"content": f"leaked {secret_key}"}}]})
    )
    for _ in range(2):
        with pytest.raises(qa_eval.SecretLeakError):
            cli.chat_completion(cache_key_obj={"k": 1}, model="gpt-4o-mini", system_prompt="s", user_prompt="u")

    # P1-3: Secret straddling byte 300 in HTTP error body must be redacted BEFORE slicing
    cli._client = _FakeClient(_FakeResp(500, text=("X" * 285) + secret_key + " tail"))
    with pytest.raises(RuntimeError) as exc_info:
        cli.chat_completion(cache_key_obj={"k": 2}, model="gpt-4o-mini", system_prompt="s", user_prompt="u")
    assert "custom-provider" not in str(exc_info.value) and "[REDACTED]" in str(exc_info.value)


