# dsh-local-memory

**Local-first personal long-term memory & context-continuity suite for [DeepSeek Harness (DSH)](https://github.com/deepseek-ai)** — built to serve **both daily conversational companionship and engineering/work workflows** on a single local machine.

It combines three decoupled Cordis plugins (`dsh-memory-panel`, `dsh-auto-recall`, `dsh-continuity`) with a standalone SQLite WAL + FTS5 + **dual-0.6B** Python retrieval worker (`Qwen3-Embedding-0.6B` + pruned-head packed-SDPA `Qwen3-Reranker-0.6B`), bringing evidence-grounded compaction, KV-cache-aware tool pruning, stream-aware memory adoption, write-path deduplication/supersession, and directed-cascade permanent erasure into one auditable local runtime.

> **中文简介**：面向 DeepSeek Harness (DSH) 的本地优先个人长期记忆与上下文连续性插件套件，**兼顾日常对话陪伴与工程/工作流场景**。包含三个可独立或协同运行的 Cordis 插件（`dsh-memory-panel` 记忆治理面板与 Worker 托管、`dsh-auto-recall` 意图/证据门控自动召回与主动检索工具、`dsh-continuity` 证据锚定式上下文压缩与 KV-Cache 感知裁剪）以及独立 Python SQLite/双 0.6B 神经检索 Worker（`runtime/sandbox_v2/worker_v2.py`）。支持零 GPU 纯 SQLite FTS5 降级模式（`L3`）与本机双 0.6B 完整模式（`L0`，实测显存增量合计约 **2.47 GiB**）。

---

## Positioning & Core Capabilities

Most agent memory prototypes stop at vector similarity and prompt insertion, leaving daily noise pollution, false-recall drift, compaction hallucination, KV-cache thrashing, and incomplete deletion unresolved. `dsh-local-memory` targets the full local lifecycle across **daily dialogue** and **technical work**:

1. **Dual-Mode Recall + Context Continuity (`dsh-auto-recall` + `dsh-continuity`)**:
   - **Daily & work separation**: `dsh-continuity` isolates transient coding context (`cwd`, active file paths, open todos) inside a 4-hour TTL **work fold (`【工作折页】`)** so work progress survives compaction without leaking stale paths into casual conversation.
   - **Evidence-grounded structured compaction (`compaction.js`, `journal.js`, `evidence.js`)**: Intercepts DSH compaction streams and enforces structured summaries (`【此刻】/【延续】/【近事】`) backed by atomic `§ops:` (`add`/`upd`/`drop`) edits verified via HMAC against real user turns, with 7-day carry freshness, max 2 carry generations (`↻0→↻2`), relative-date anchoring, credential stripping, token-budget trimming, and mid-stream fail-closed revocation.
   - **KV-cache-aware idle tool pruning (`pruner.js`, `cache-audit.js`)**: Evaluates oversized `tool/result` residue (>8 KiB) against one-time prefix KV-cache refill cost vs discounted future read savings (`worthPruning`) before pruning during idle maintenance.
2. **Low-FPR Host + Neural Retrieval (`dsh-auto-recall` + `sandbox_v2/c1.py` + `bitemporal.py`)**:
   - Combines normalized FTS5 (`clean_fts`), official asymmetric `Qwen3-Embedding-0.6B` query/document encoding, zero-DDL bi-temporal relative-date anchoring (`bitemporal.py`), short-reply `turn_next` adjacency leads + `active` `±1` `sibling_context` (with fail-closed privacy checks), `[Photo: ...]` tail salience preservation, stateless single-GEMM algebraic PRF/orthogonal-residual/1-hop-diffusion on the resident Float32 vector matrix, fragment stitching, `dense_span` windowing, task-routed `Qwen3-Reranker-0.6B` cross-encoding (`strict_attr` on `auto`, `partial_fact` on multi-hop `active`, `clue` on general/temporal `active`), submodular aspect-coverage + Float32 cosine MMR selection (adaptive `3 -> 8` `active` multi-hop expansion with Slot-1 R@1 lock), raw logit-space margin calibration, zero-dictionary cross-lingual neural alignment, counterfactual speaker-veto dominance + chronological rendering that preserves warm natural Chinese phrasing in daily `auto` chat, host-side intent planning (`planRecallQuery`), and Qwen3-BPE-budgeted evidence grading (`evidence.js`) — cutting hard-negative false-recall rate from **95.0% (`L3`) to 1.67% (`1/60`)** while achieving **100.0% (`60/60`) `auto` Recall@3** (R@1 `98.33%`).
   - **Stream-aware adoption (`adoption.js`)**: Recalled items carry signed `confirmation_id` + `binding` (`forgetEpoch`, `authVersion`, `contentHash`). Aborted or errored streams never trigger `recall.confirm`, so failed turns never reinforce memory half-life. Invalidated `dsh_memory_search` tool outputs are scrubbed to `[memory result expired]`.
3. **Write-Path Pre-Storage Governance (`windows.py`, `cloud_schema.py`, `dynamics_engine.py`)**:
   - **Dual-track windowing**: Buffers ordinary dialogue into 7-turn distillation batches (**85.7% fewer cloud calls**) while committing explicit hard rules synchronously into `L_pinned` in **~83 ms**.
   - **Anti-hallucination verbatim grounding**: Rejects negation flips, third-party preferences/reported speech, bare anaphora, fiction/roleplay framing, and credentials before anything enters SQLite; automatically demotes jokes (`T0_1d`) and one-off requests (`T1_7d`).
   - **Automatic 0.6B vector dedup & single-slot supersession (`merge_long_neighbors`)**: Retires near-duplicate `L_long` memories and outdated single-slot values automatically once local embeddings arrive, recording `supersession_links` so queries for obsolete terms retrieve the **live successor** without resurrecting retired text.
   - **Same-transaction `ShadowConnection` indexing**: Flushes `clean_fts` inside the committing SQLite transaction for zero asynchronous index drift.
4. **Directed-Cascade Permanent Erasure (`forgetting.py`, `dsh-memory-panel/lib/governance.js`, `dsh-continuity/src/continuity/privacy.js`)**:
   - `memory.forget` cascades across live memories, chunks, both FTS5 tables (`optimize`), vectors, edges, cold archive, prospective loops, and pending tasks, writes **SHA-256-only tombstones** (zero plaintext on disk), increments `forgetEpoch`, blocks re-ingestion (`permanently_forgotten`), and automatically propagates `forgetEpoch` to `dsh-auto-recall` (tool scrubbing) and `dsh-continuity` (stale compacted summary masking).
5. **Hot-Layer CAS, Correction Invariant & Rollback (`hot.py`, `core/governance.py`)**:
   - Pinned hot files (`USER.md` 8 KiB / `MEMORY.md` 17 KiB) enforce SHA-256 optimistic concurrency (`hot.propose` -> `hot.apply`), double-confirmation before removing any `correction` rule, crash recovery intents (`hot_write_intents`), and exact byte-level `oplog.rollback`.
6. **Pruned-Head Packed-SDPA Dual-0.6B Supervisor (`reranker_service.py`, `model_supervisor.py`)**:
   - Prunes 151,934 unused vocabulary rows from `Qwen3-Reranker-0.6B`'s `lm_head` (keeping `[no, yes]`), packs variable-length documents into block-diagonal causal SDPA batches (`<= 512` tokens), accelerates cold boot via parallel `embed`+`rerank` prewarm + scoped 512 MiB `CUDA_CACHE_PATH` + `CUDA_MODULE_LOADING=LAZY` + `2x128` micro-warmup (**2.23 s** embed / **7.49 s** reranker cold startup), isolates child lifetimes with Win64 Job Objects / POSIX process groups, and steps gracefully along `L0 -> L1 -> L2 -> L3`.

---

## Reproducible Benchmarks

All benchmarks below were executed on the same local machine and saved verbatim in [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/locomo_results.json`](benchmarks/locomo_results.json), and [`benchmarks/write_pipeline_results.json`](benchmarks/write_pipeline_results.json).

**Measured Environment**: Windows 11 · 24-core CPU · **NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB)** · Python 3.13.15 · PyTorch `2.11.0+cu130` · CUDA `13.0` · `Qwen3-Embedding-0.6B.gguf` (Q8_0 via `llama-server`) + `Qwen3-Reranker-0.6B` (`bfloat16`).

### 1. Dual-0.6B VRAM & Startup Footprint (NVML)

| Stage | NVML Free VRAM | Incremental Delta | Cold Startup |
| :--- | ---: | ---: | ---: |
| Idle GPU baseline | 10,607.0 MiB | — | — |
| + `Qwen3-Embedding-0.6B` (`llama-server` Q8_0) | 9,655.1 MiB | **+951.9 MiB** | **2.23 s** |
| + `Qwen3-Reranker-0.6B` (`reranker_service.py` bf16) | 8,081.6 MiB | **+1,573.5 MiB** | **7.49 s** |
| **Combined Dual-0.6B Footprint** | 8,081.6 MiB | **2,525.4 MiB (~2.47 GiB)** | — |

> **Cold-start engineering**: Combining scoped 512 MiB `CUDA_CACHE_PATH` (POSIX `0o700` per-UID / symlink-checked) + `CUDA_MODULE_LOADING=LAZY` + `2x128` micro-warmup + parallel `embed`/`rerank` prewarm reduced RTX 5080 (`sm_120`) cold boot from `5.86 s / 23.40 s` down to **`2.23 s / 7.49 s`** (3.12× faster reranker startup) with zero custom model backbone.

### 2. Reranker Engine A/B (Same GPU, Same Weights, 10 Short Docs / Batch, `max_length=384`, 30 Timed Runs)

| Implementation | P50 Latency | P95 Latency | Peak Allocated VRAM | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Vanilla HF `transformers` (`AutoModelForCausalLM`, full 151,936-row `lm_head`, padded batch) | 47.78 ms | 50.73 ms | 1,502.9 MiB | Standard SDPA baseline |
| **`reranker_service.py`** (2-row pruned `lm_head` + block-diagonal packed SDPA + TF32) | **43.87 ms** | **45.64 ms** | **1,175.2 MiB** | **1.09× faster P50**, **-327.7 MiB (-21.8%) steady-state peak** |

> **Measurement notes**: `reranker_service.py` loads the checkpoint once during cold startup before pruning `lm_head` down to 2 rows; the `-327.7 MiB` reduction reflects **steady-state inference peak VRAM** (not cold-load peak). With `bfloat16` + CUDA TF32 packed SDPA, the max absolute `yes - no` margin delta vs vanilla `transformers` across the 10 benchmark pairs was `0.25`.

### 3. End-to-End `auto` Recall Latency Across Corpus Scale (30 Queries Each, `budget=1200`)

| Corpus Scale | `L3` (FTS5 Only) P50 / P95 | `L2` (+ Embed-0.6B) P50 / P95 | `L0` (Dual-0.6B + C1) P50 / P95 / P99 |
| :--- | ---: | ---: | ---: |
| **1,000 memories** | 18.19 ms / 18.77 ms | 27.66 ms / 29.65 ms | **70.71 ms** / 78.66 ms / 93.82 ms |
| **5,000 memories** | 18.95 ms / 19.79 ms | 30.70 ms / 34.06 ms | **75.77 ms** / 83.17 ms / 83.23 ms |

### 4. Bilingual Retrieval & Full-Stack Anti-False-Recall Ablation ([`benchmarks/datasets/retrieval_eval.json`](benchmarks/datasets/retrieval_eval.json): 200 Synthetic Memories, 60 Pos + 60 Hard-Neg Queries)

| Configuration | 60-Pos `active` R@1 / R@3 / MRR | 60-Neg `auto` False-Positive Rate (FPR) | Forbidden Resurrections | P50 Latency |
| :--- | :--- | :--- | ---: | ---: |
| `L3` · FTS5 only (backend) | 60.0% / 66.7% / 0.6422 | 95.0% (57/60) | 0 | 65.66 ms (`active`) |
| `L2` · FTS5 + Embed-0.6B (backend) | 78.3% / 81.7% / 0.8000 | 25.0% (15/60) | 0 | 37.43 ms (`active`) |
| `L0` · Dual-0.6B + C1 (backend only) | **100.0% / 100.0% / 1.0000** | **13.33% (8/60)** | 0 | 127.08 ms (`active`) |
| **`L0` · Dual-0.6B + real JS `dsh-auto-recall` (full stack)** | **`auto` R@1 98.33% / R@3 100.0% (60/60)** | **1.67% (1/60)** *(chitchat 0%, entity-mismatch 0%, fiction 0%, lexical-trap 5.0%)* | **0** | 81.43 ms (backend `auto` P50; JS gate untimed) |

> **Methodology note**: Synthetic v2 (`200` bilingual daily + engineering memories, `60` positive queries across 6 failure modes, `60` hard-negative traps) evaluates clean distilled memories plus the real JS `planRecallQuery` + `gradeRecallItems` host gate (`benchmarks/eval_host_fpr.mjs`). In Table 4, `L3` ran under `retrieval_profile="v2_safe"` while `L2`/`L0` ran under `"c1_live"` — which explains why `L3` `active` P50 (`65.66 ms`) exceeds `L2` (`37.43 ms`) and `L3` backend FPR is `95.0%`. Using raw logit margins (`margin_over_other_source >= 1.2`), `strict_attr` reranking, counterfactual actor-veto dominance, and zero-dictionary cross-lingual neural corroboration (`rr >= 0.85, cos >= 0.60, raw_cos >= 0.60`), the full stack recovers **60/60 positives (`missed_count: 0`)** while rejecting **59/60 hard negatives** (only `N18` under `lexical_overlap_trap` passes).

### 5. Public Benchmark: Official LoCoMo-10 ([`benchmarks/run_locomo.py`](benchmarks/run_locomo.py) · [`benchmarks/locomo_results.json`](benchmarks/locomo_results.json))

Evaluated against Snap Research's public [`locomo10.json`](https://github.com/snap-research/locomo) (**10 long conversations, 272 sessions, 5,882 raw English turns, 5,610 `turn_next` adjacency edges, 1,535 evidence-linked Cat 1–4 QAs + 446 Cat 5 adversarial QAs**, `pipeline: "enriched"`, **zero cloud LLM calls**). Turns are ingested verbatim with parsed real `session_date` timestamps, zero-DDL bi-temporal anchoring, and short-reply adjacency leads — **without** LLM distillation, hyperbolic reinforcement, or multi-turn host planning — keeping this an honest **zero-cloud local-0.6B benchmark**:

| Configuration | Recall@1 | Recall@3 | Recall@6 | Recall@8 | Ev-Recall@3 | Ev-Recall@5 | Ev-Recall@8 | MRR | P50 / P95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L3` · FTS5 only | 27.30% | 48.21% | 58.18% | 61.50% | 0.4357 | 0.5050 | 0.5522 | 0.3909 | 113.98 / 187.53 ms |
| `L2` · Embed-0.6B hybrid | 40.13% | 58.83% | 66.97% | 69.45% | 0.5278 | 0.5871 | 0.6248 | 0.5052 | 136.72 / 212.86 ms |
| **`L0` · Dual-0.6B + C1 (adaptive 3→8 `active`)** | **56.55%** (+29.25pp) | **72.96%** (+24.75pp) | **74.66%** (+16.48pp) | **75.24%*** (+13.74pp) | **0.6489** | **0.6627** | **0.6706** | **0.6422** | **167.13 / 213.31 ms** |

**Per-category `L0` breakdown (`R@1 / R@3 / R@6 / R@8 / MRR`)**:
- **Temporal (320 QAs)**: `70.94% / 80.63% / 81.87% / 81.87% / 0.7561` *(all-evidence `Ev-R@8 = 78.15%`, boosted by real `session_date` UTC parsing + zero-DDL `bitemporal.anchor_view()`)*
- **Single-Hop (841 QAs)**: `56.60% / 73.48% / 74.08% / 74.67% / 0.6424` *(all-evidence `Ev-R@8 = 72.89%`, with `[Photo: ...]` tail protection and Slot-1 lock)*
- **Multi-Hop (282 QAs)**: `48.58% / 70.92% / 75.89% / 76.95% / 0.5972` *(all-evidence `Ev-R@3 = 40.20%` -> `Ev-R@5 = 44.63%` -> **`Ev-R@8 = 46.70%`** via single-GEMM algebraic PRF/orthogonal-residual/1-hop-diffusion, `partial_fact` rerank routing, and adaptive 3→8 `active` multi-hop expansion)*
- **Open-Domain (92 QAs)**: `30.43% / 47.83% / 51.09% / 52.17% / 0.3823` *(all-evidence `Ev-R@8 = 37.69%`, with official `Qwen3-Embedding` `kind="query"` asymmetric encoding and interrogative contrastive probes)*

**Category 5 Adversarial Attribution (`446` speaker-swapped unanswerable QAs, `purpose="auto"`)**:

| Configuration | Distractor Evidence Hit@3 | Auto Abstention Rate | Avg Items Returned | P50 Latency |
| :--- | ---: | ---: | ---: | ---: |
| `L3` · FTS5 only | 11.88% | 0.00% | 5.91 | 120.60 ms |
| `L2` · Embed-0.6B hybrid | 37.44% | 0.00% | 5.93 | 144.34 ms |
| **`L0` · Dual-0.6B + C1 (`strict_attr` + counterfactual actor-veto)** | **21.08%** *(-33.18 pp vs unattributed baseline)* | **24.44%** *(4.7× vs Phase 1)* | **1.70** | **115.01 ms** |

*\*Note: `c1_live` caps `auto` at 3 items and `active` at 3 items by default, expanding `active` up to `min(8, top_k)` only on multi-hop/open-domain cues or `>= 4` distinct high-confidence source/day groups while keeping reranking strictly within one `pool=16` call and locking `Slot 1` to the top reranked item. Two raw turns out of 5,882 (`"basic exercises"`, `"basic supplies"`) triggered the unedited HTTP Basic Auth credential guard (`credential_guarded_turns: 2`). For apples-to-apples end-to-end LoCoMo QA comparison (Snap Research Token-F1/EM + pinned binary LLM-Judge `J-score` with 95% Wilson CI over all `n=1,540` Cat 1–4 QAs and isolated `n=446` Cat 5), `benchmarks/run_locomo.py` ships `--qa-eval`, `--split {all,dev2,test8}`, `--pipeline {raw,enriched}`, `--dry-run-cost`, and `--max-cost-usd` via [`benchmarks/locomo_qa_eval.py`](benchmarks/locomo_qa_eval.py).*

### 6. Write-Pipeline Pre-Storage Verification ([`benchmarks/run_write_pipeline.py`](benchmarks/run_write_pipeline.py) · [`benchmarks/write_pipeline_results.json`](benchmarks/write_pipeline_results.json))

| Check | Live 0.6B Result | Measured Detail |
| :--- | :---: | :--- |
| Fast/slow dual-track windowing | **PASS** | 7 ordinary turns -> 1 batch task (**85.7% cloud call reduction**); explicit hard rule committed sync to `L_pinned` in **82.92 ms** |
| Same-transaction `ShadowConnection` `clean_fts` | **PASS** | Immediate FTS parity on commit, zero async index drift |
| Write noise & demotion gates (5 sub-checks) | **PASS** | Bare anaphora rejected, third-party preference rejected, joke -> `T0_1d`, temporary request -> `T1_7d`, negation flip rejected |
| `T0` daily quota & hyperbolic cold eviction | **PASS** | `28` attempted -> `25` admitted (`t0_daily_limit`); `5` expired entries swept into `cold_archive` |
| Live `Qwen3-Embedding-0.6B` auto-merge & supersession | **PASS** | Near-duplicate (`cosine 0.9625`) & single-slot update (`cosine 0.9925`) auto-retired with `single_slot_conflict` link |
| **Total** | **5 / 5 (100%)** | Reproducible offline via `--fts-only` (4/4) or live with `--model-root` (5/5) |

### 7. Governance Matrix & Real-Process Integration Verification

- **Adversarial Governance & Anti-Hallucination Matrix** (`benchmarks/run_benchmarks.py`): **30 / 30 (100%)** across supersession non-resurrection, anti-hallucination distillation, permanent erasure, stream-abort confirmation safety, hot-layer CAS + correction invariant rollback, and 24h quarantine/cold archive.
- **Real-Process Full-Stack E2E (`tests/e2e/full_stack.test.mjs`)**: **3 / 3 PASS** mounting the real plugins over a real loopback HTTP/SSE server and real `worker_v2.py` subprocess — Test 1 (`dsh-memory-panel` + `dsh-auto-recall`) is verified in both CPU `L3` mode and live Dual-0.6B GPU `L0` mode (**~10.8 s** end-to-end with PID-level verification of zero orphan `llama-server` and `reranker_service.py` child processes after teardown), while Test 2 (reverse load order) and Test 3 (all 3 plugins including `dsh-continuity`) run in CPU `L3` mode.

---

## Repository Layout

```text
dsh-local-memory/
├── plugins/
│   ├── dsh-auto-recall/         # Cordis pre-step recall, dsh_memory_search tool, stream adoption
│   ├── dsh-continuity/          # Evidence-grounded compaction Loom, KV-cache idle pruner, recovery capsule & work fold
│   └── dsh-memory-panel/        # Worker supervisor, HTTP/SSE bridge, reverse-RPC LLM bridge, 3-tab React UI (client.js)
├── runtime/
│   ├── reranker_service.py      # Standalone loopback Qwen3-Reranker-0.6B service (2-row head + packed SDPA)
│   ├── file_lock.py             # Cross-platform advisory lock (msvcrt / fcntl)
│   ├── quantities.py            # Normalized ZH/EN quantity parser for grounding & conflict checks
│   ├── recall_window.py         # Codepoint-exact focus window & Markdown table excerpting
│   └── sandbox_v2/              # Core SQLite WAL + C1 retrieval + forgetting + governance + continuity RPCs + worker_v2.py
├── scripts/
│   ├── build-panel.mjs          # esbuild single-file client.js bundler + node:vm verification
│   ├── setup-models.py          # Dual-0.6B model asset downloader & SHA-256 manifest verifier
│   └── audit-privacy.mjs        # Static leak & hygiene scanner
├── benchmarks/
│   ├── datasets/retrieval_eval.json
│   ├── eval_host_fpr.mjs        # Real JS dsh-auto-recall FPR & recall harness
│   ├── locomo_qa_eval.py        # End-to-end LoCoMo QA Reader + Token-F1/EM + pinned binary LLM-Judge module
│   ├── run_benchmarks.py        # Hardware A/B, 5k latency, 200-mem retrieval/FPR, 30-case governance
│   ├── run_locomo.py            # Official Snap Research LoCoMo-10 retrieval + --qa-eval harness (temp cache)
│   ├── run_write_pipeline.py    # Write-path windowing, gates, quota, and live 0.6B auto-merge benchmark
│   ├── results.json
│   ├── locomo_results.json
│   └── write_pipeline_results.json
├── tests/
│   ├── py/test_memory_engine.py # pytest regression + live stdio JSON-RPC suite
│   ├── py/test_locomo_eval.py   # LoCoMo harness, UTC bitemporal anchoring & QA evaluator unit tests
│   ├── js/plugins.test.mjs      # Unit tests for panel + auto-recall + VM client.js check
│   └── e2e/full_stack.test.mjs  # 3-plugin real-process HTTP/SSE + worker_v2 E2E suite (CPU L3 & optional GPU L0)
├── examples/                    # Example USER.md, MEMORY.md, aliases.json, cordis.patch.yml, .env
└── docs/
    ├── ARCHITECTURE.md
    └── MODELS.md
```

---

## Quick Start

### Prerequisites
- **Node.js 22.16+** (tested on Node 24)
- **Python 3.11+** (tested on Python 3.13)
- *(Optional, for full `L0` dual-0.6B GPU mode)*: NVIDIA GPU (4+ GiB free VRAM), PyTorch with CUDA, `Qwen3-Embedding-0.6B.gguf` (Q8_0) + `llama-server`, and `Qwen3-Reranker-0.6B`.

### 1. Install Dependencies

```bash
# Core Python runtime (CPU / SQLite FTS5 L3 mode + tests)
pip install -r requirements.txt

# Optional: GPU Reranker service dependencies (for full dual-0.6B L0 mode)
pip install -r requirements-reranker.txt
```

### 2. Verify Locally (Zero GPU Required)

```bash
# Python runtime & stdio JSON-RPC tests
python -m pytest tests/py -v

# All Node plugin test suites (dsh-memory-panel + dsh-auto-recall + dsh-continuity)
npm run test:js

# 3-plugin real-process E2E suite (CPU / L3 mode; set DSH_E2E_MODEL_ROOT for live L0 GPU E2E)
npm run test:e2e

# Static privacy & hygiene audit
npm run audit:privacy

# CPU-only benchmarks (write to temp files so checked-in GPU snapshots stay intact)
python benchmarks/run_benchmarks.py --fts-only --output /tmp/fts-results.json
python benchmarks/run_write_pipeline.py --fts-only --output /tmp/fts-write.json
```

### 3. Enable Full Dual-0.6B Mode (Optional)

See [`docs/MODELS.md`](docs/MODELS.md) for full asset layout and SHA-256 manifest setup:

```bash
python scripts/setup-models.py --model-root /abs/path/to/models --download-reranker
# Place Qwen3-Embedding-0.6B.gguf (Q8_0) & llama-server under /abs/path/to/models, then:
python scripts/setup-models.py --model-root /abs/path/to/models --generate-manifest
python scripts/setup-models.py --model-root /abs/path/to/models --verify

# Run full GPU dual-0.6B benchmarks & live L0 E2E
python benchmarks/run_benchmarks.py --model-root /abs/path/to/models
python benchmarks/run_write_pipeline.py --model-root /abs/path/to/models
python benchmarks/run_locomo.py --model-root /abs/path/to/models --pipeline enriched
# Optional: estimate or run apples-to-apples end-to-end LoCoMo QA Reader + Judge (requires your own API key)
python benchmarks/run_locomo.py --split dev2 --pipeline enriched --qa-eval --dry-run-cost
DSH_E2E_MODEL_ROOT=/abs/path/to/models npm run test:e2e
```

### 4. Wire into DeepSeek Harness (DSH)

Copy and adapt [`examples/cordis.patch.example.yml`](examples/cordis.patch.example.yml) and [`examples/.env.example`](examples/.env.example) into your DSH profile. All three plugins (`dsh-memory-panel`, `dsh-auto-recall`, `dsh-continuity`) can be mounted together or incrementally (`dsh-continuity` is optional and discovers `dshMemoryWorker` automatically when mounted).

To rebuild `plugins/dsh-memory-panel/client.js` after editing TSX files under `src-client/`:

```bash
npm install --no-save esbuild
npm run build:panel
```

---

## Scope, Design Focus & Roadmap

- **Purpose-built for single-user DSH workspaces (1k–50k memories)**: Optimized for local SQLite WAL reliability, low VRAM (~2.47 GiB), and zero external database servers rather than multi-tenant cloud RAG clusters.
- **Platform focus**: Child-process lifetime isolation supports both Win64 Job Objects (Windows) and POSIX process groups (Linux/macOS). Automated CUDA `llama-server` supervision is validated on Windows + CUDA 12/13; Linux/macOS run CPU `L3` out of the box and can point `modelAssetRoot` at a local POSIX `llama-server` binary.
- **Language profile**: Deterministic grounding, negation, bi-temporal date anchoring, speaker attribution, and compaction Loom heuristics support Chinese and bilingual ZH/EN technical/daily conversations, with neural 0.6B embeddings and cross-encoding bridging cross-lingual and English retrieval while preserving warm, natural Chinese phrasing in daily `auto` chat.
- **Optional Future Enhancements (Phase 2B Roadmap)**:
  - **Grounded facet cards (`window_distill` v2)**: Optional write-time facet extraction (`facet_card`) paired with `derived_from` dual-index fusion (verified verbatim against source turns) for implicit Open-Domain / Multi-Hop reasoning without altering raw verbatim storage.
  - **Minimalist paginated `dsh_memory_search`**: Optional `{actor, offset}` parameters on the active tool (zero extra RPC methods) when users want deterministic pagination over deep topic archives.

---

## Acknowledgments & Upstream References

- Built for the [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) plugin ecosystem and informed by DSH community memory patterns (`dsh-remembers`, `dsh-conversation-memory`, `RestRegular/dsh-memory`, `dsh-plain-memory`).
- Uses the Apache-2.0 [`Qwen3`](https://huggingface.co/Qwen) tokenizer (`plugins/dsh-auto-recall/lib/assets/tokenizer.json`) and supports local `Qwen3-Embedding-0.6B` / `Qwen3-Reranker-0.6B` weights via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) and PyTorch.
- Public retrieval evaluation uses the Snap Research [`LoCoMo`](https://github.com/snap-research/locomo) dataset (fetched on demand into a temp cache and never redistributed in this repository).

## License

[MIT](LICENSE)
