# dsh-local-memory

**Local-first, governable long-term memory suite for [DeepSeek Harness (DSH)](https://github.com/deepseek-ai)** — combining a single-file SQLite WAL + FTS5 store, a managed local **dual-0.6B** neural retrieval pipeline (`Qwen3-Embedding-0.6B` + pruned-head packed-SDPA `Qwen3-Reranker-0.6B`), stream-aware adoption, and directed-cascade permanent erasure.

> **中文简介**：专为 DeepSeek Harness (DSH) 设计的本地优先、可治理长期记忆插件套件。包含自动召回插件（`dsh-auto-recall`）、三栏 React 记忆治理面板（`dsh-memory-panel`）以及独立 Python SQLite/双 0.6B 神经检索 Worker（`runtime/sandbox_v2/worker_v2.py`）。支持零 GPU 的纯 SQLite FTS5 降级模式（`L3`）与本机双 0.6B 完整模式（`L0`，实测合计仅约 **2.44 GiB** 显存）。

---

## Why This Exists (and What Is Actually Different)

Most agent memory prototypes focus on vector similarity and prompt insertion, leaving real failure modes unaddressed in daily local use:

1. **Stream-Aware Adoption & Stale Tool Scrubbing (`dsh-auto-recall/lib/adoption.js`)**: Recalled memories carry a signed `confirmation_id` and `binding` (`forgetEpoch`, `authVersion`, `contentHash`). If the LLM stream aborts, errors, or emits no visible output, `recall.confirm` is never sent — preventing failed turns from reinforcing memory half-life. Prior `dsh_memory_search` tool outputs invalidated by a privacy switch or erasure epoch are scrubbed to `[memory result expired]`.
2. **Directed-Cascade Permanent Erasure (`runtime/sandbox_v2/forgetting.py`)**: `memory.forget` purges the target across live memories, chunks, both FTS5 tables (`optimize`), vectors, graph edges, cold archive, prospective loops, and pending cloud tasks, writes **SHA-256-only tombstones** (zero plaintext retained on disk), increments `forgetEpoch`, and blocks re-ingestion of the erased content.
3. **Rule Supersession Without Resurrection (`c1.py`, `supersession_links`)**: When a newer rule supersedes an older one, querying the obsolete identifier retrieves the **live successor** rather than resurrecting retired text.
4. **Anti-Hallucination Verbatim Grounding (`cloud_schema.py`)**: Asynchronous window distillation requires strict Pydantic contracts *and* deterministic verbatim checks — rejecting negation flips, third-party reported speech, fiction/roleplay framing, hallucinated subject labels, and credentials before anything touches SQLite.
5. **Hot-Layer CAS, Correction Invariant & Rollback (`hot.py`, `core/governance.py`)**: Pinned hot files (`USER.md` 8 KiB / `MEMORY.md` 17 KiB) require SHA-256 optimistic concurrency (`hot.propose` -> `hot.apply`) and explicit double-confirmation before removing any `correction` rule, with crash recovery (`hot_write_intents`) and exact byte-level `oplog.rollback`.
6. **Pruned-Head Packed-SDPA Dual-0.6B Supervisor (`reranker_service.py`, `model_supervisor.py`)**: Drops 151,934 unused vocabulary rows from `Qwen3-Reranker-0.6B`'s `lm_head` (keeping only `[no, yes]`), packs variable-length documents into block-diagonal causal SDPA rows (`<= 512` tokens), isolates child lifetimes with Win64 Job Objects / POSIX process groups, and applies NVML VRAM pressure hysteresis (`L0 -> L1 -> L2 -> L3`).

---

## Reproducible Benchmarks

All benchmarks below were executed by [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) on 100% synthetic data and saved verbatim in [`benchmarks/results.json`](benchmarks/results.json).

**Measured Environment**: Windows 11 · 24-core CPU · **NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB)** · Python 3.13.15 · PyTorch `2.11.0+cu130` · CUDA `13.0` · `Qwen3-Embedding-0.6B.gguf` (Q8_0 via `llama-server`) + `Qwen3-Reranker-0.6B` (`bfloat16`).

### 1. Dual-0.6B VRAM & Startup Footprint (NVML)

| Stage | NVML Free VRAM | Incremental Delta | Cold Startup |
| :--- | ---: | ---: | ---: |
| Idle GPU baseline | 13,811.0 MiB | — | — |
| + `Qwen3-Embedding-0.6B` (`llama-server` Q8_0) | 12,840.7 MiB | **+970.3 MiB** | 5.29 s |
| + `Qwen3-Reranker-0.6B` (`reranker_service.py` bf16) | 11,311.3 MiB | **+1,529.4 MiB** | 22.91 s |
| **Combined Dual-0.6B Footprint** | 11,311.3 MiB | **2,499.7 MiB (~2.44 GiB)** | — |

### 2. Reranker Engine A/B (Same GPU, Same Weights, 10 Short Docs / Batch, `max_length=384`, 30 Timed Runs)

| Implementation | P50 Latency | P95 Latency | Peak Allocated VRAM | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Vanilla HF `transformers` (`AutoModelForCausalLM`, full 151,936-row `lm_head`, padded batch) | 48.06 ms | 49.86 ms | 1,502.9 MiB | Standard SDPA baseline (load + inference peak) |
| **`reranker_service.py`** (2-row pruned `lm_head` + block-diagonal packed SDPA + TF32) | **36.96 ms** | **38.25 ms** | **1,175.2 MiB** | **1.30x faster P50**, **-327.7 MiB (-21.8%) steady-state peak** |

> **Measurement caveats**: `reranker_service.py` loads the full checkpoint briefly at startup before pruning `lm_head` down to 2 rows; the `-327.7 MiB` reduction reflects **steady-state inference peak VRAM** (not cold-load peak). `QwenModel` also enables CUDA TF32 (`allow_tf32=True`), and across the 10 short benchmark documents (~15–25 words each), the maximum absolute `yes - no` margin delta vs vanilla `transformers` was **`0.25`** due to `bfloat16` / TF32 packed-SDPA accumulation.

### 3. End-to-End Recall Latency Across Synthetic Corpus Scale (30 `auto` Queries Each, `budget=1200`)

| Corpus Scale | `L3` (FTS5 Only) P50 / P95 | `L2` (+ Embed-0.6B) P50 / P95 | `L0` (Dual-0.6B + C1) P50 / P95 / P99 |
| :--- | ---: | ---: | ---: |
| **1,000 memories** | 14.89 ms / 15.74 ms | 23.04 ms / 26.68 ms | **59.98 ms** / 67.75 ms / 68.30 ms |
| **5,000 memories** | 15.52 ms / 16.20 ms | 24.68 ms / 27.04 ms | **61.49 ms** / 68.71 ms / 83.34 ms |

> **Note**: Scale benchmarks use `purpose="auto"` (`budget=1200`, 10-doc rerank cap, Gaussian-perturbed topic anchor embeddings for synthetic scale), whereas Table 4 uses `purpose="active"` (`budget=2400`, up to 16-doc rerank pool), which is why active-mode L0 P50 (`100.81 ms`) is higher than auto-mode 5,000-memory P50 (`61.49 ms`).

### 4. Bilingual Retrieval Ablation ([`benchmarks/datasets/retrieval_eval.json`](benchmarks/datasets/retrieval_eval.json): 40 Synthetic Memories, 24 ZH/EN `active` Queries)

| Configuration | Recall@1 | Recall@3 | MRR | NDCG@5 | Cross-Lingual MRR | Hard-Distractor MRR | Forbidden Resurrections (Top-3) | P50 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L3` · FTS5 only (`v2_safe`) | 70.8% | 79.2% | 0.7431 | 0.7555 | 0.0833 | 0.1667 | 0 | 21.45 ms |
| `L2` · FTS5 + `Qwen3-Embedding-0.6B` (`c1_live`) | 83.3% | 83.3% | 0.8333 | 0.8333 | 1.0000 | 0.6667 | 0 | 15.97 ms |
| **`L0` · Dual-0.6B + C1 (`c1_live`)** | **100.0%** | **100.0%** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0** | 100.81 ms |

> **Honest caveat**: All 24 queries in this controlled synthetic ablation are phrased in Chinese with English technical terms (including 4 ZH→EN cross-lingual targets). A 40-memory synthetic suite isolates specific retrieval failure modes (cross-lingual queries, sibling distractors like two Redis clusters, long-note needles, and supersession links) — it is **not** a claim of 100% accuracy on arbitrary real-world corpora. Notice also that `L2` (`c1_live` without reranker) scores `0.7273` on `semantic_paraphrase` vs `1.0000` in `L3` (`v2_safe`) because `c1_live` intentionally enforces strict `degraded_admit` filtering when the cross-encoder reranker is offline to avoid injecting low-precision matches.

### 5. Adversarial Governance & Anti-Hallucination Matrix (30 Deterministic Cases)

| Governance Category | Passed / Total | What Is Verified |
| :--- | ---: | :--- |
| Supersession non-resurrection | **5 / 5** | Obsolete identifier queries return live successor, never retired rule |
| Anti-hallucination distillation | **5 / 5** | Rejects negation flips, reported speech, fiction framing, credential leaks, ungrounded claims |
| Permanent erasure | **5 / 5** | Zero FTS/search hits, SHA-256-only tombstones, re-ingestion blocked (`permanently_forgotten`) |
| Stream-abort confirmation safety | **5 / 5** | Aborted/errored/tampered confirmations rejected; completed delivery confirmed once & deduplicated |
| Hot-layer CAS & correction invariant | **5 / 5** | Stale SHA rejected, unconfirmed correction deletion blocked, confirmed apply + exact `oplog.rollback` |
| Quarantine & cold archive | **5 / 5** | Denial quarantines auto memory & hides from recall; corrections immune; restore & cold FTS search verified |
| **Total** | **30 / 30 (100%)** | Reproducible offline via `python benchmarks/run_benchmarks.py --fts-only` |

---

## Repository Layout

```text
dsh-local-memory/
├── plugins/
│   ├── dsh-auto-recall/         # Cordis pre-step recall, dsh_memory_search tool, stream adoption
│   └── dsh-memory-panel/        # Cordis worker supervisor, HTTP/SSE bridge, React TSX + bundled client.js
├── runtime/
│   ├── reranker_service.py      # Standalone loopback Qwen3-Reranker-0.6B service (2-row head + packed SDPA)
│   ├── file_lock.py             # Cross-platform advisory lock (msvcrt / fcntl)
│   ├── quantities.py            # Normalized ZH/EN quantity parser for grounding & conflict checks
│   ├── recall_window.py         # Codepoint-exact focus window & Markdown table excerpting
│   └── sandbox_v2/              # Core SQLite WAL + C1 retrieval + forgetting + governance + worker_v2.py
├── scripts/
│   ├── build-panel.mjs          # esbuild single-file client.js bundler + node:vm verification
│   ├── setup-models.py          # Dual-0.6B model asset downloader & SHA-256 manifest verifier
│   └── audit-privacy.mjs        # Static leak & hygiene scanner
├── benchmarks/
│   ├── datasets/retrieval_eval.json
│   ├── run_benchmarks.py
│   └── results.json
├── tests/
│   ├── py/test_memory_engine.py # pytest regression + live stdio JSON-RPC E2E suite
│   └── js/plugins.test.mjs      # Node test suite for both plugins + VM client.js check
├── examples/                    # Example USER.md, MEMORY.md, aliases.json, cordis.patch.yml, .env
└── docs/
    ├── ARCHITECTURE.md
    └── MODELS.md
```

---

## Quick Start

### Prerequisites
- **Node.js 22+** (tested on Node 24)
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
# Python runtime & stdio JSON-RPC E2E tests
python -m pytest tests/py -v

# Both DSH plugins + bundled client.js VM verification
node --test tests/js/plugins.test.mjs

# Static privacy & hygiene audit
node scripts/audit-privacy.mjs

# CPU-only benchmark & 30-case governance matrix (write to a separate file so results.json stays intact)
python benchmarks/run_benchmarks.py --fts-only --output /tmp/fts-results.json
```

### 3. Enable Full Dual-0.6B Mode (Optional)

See [`docs/MODELS.md`](docs/MODELS.md) for full asset layout and SHA-256 manifest setup:

```bash
python scripts/setup-models.py --model-root /abs/path/to/models --download-reranker
# Place Qwen3-Embedding-0.6B.gguf (Q8_0) & llama-server under /abs/path/to/models, then:
python scripts/setup-models.py --model-root /abs/path/to/models --generate-manifest
python scripts/setup-models.py --model-root /abs/path/to/models --verify

# Run full GPU dual-0.6B benchmark suite
python benchmarks/run_benchmarks.py --model-root /abs/path/to/models
```

### 4. Wire into DeepSeek Harness (DSH)

Copy and adapt [`examples/cordis.patch.example.yml`](examples/cordis.patch.example.yml) and [`examples/.env.example`](examples/.env.example) into your DSH profile, pointing `workerScript` to `runtime/sandbox_v2/worker_v2.py` (or leaving it blank when both plugins and `runtime/` sit inside the same checkout — `dsh-memory-panel` resolves `../../runtime/sandbox_v2/worker_v2.py` automatically).

To rebuild `plugins/dsh-memory-panel/client.js` after editing TSX files under `src-client/`:

```bash
npm install --no-save esbuild
node scripts/build-panel.mjs
```

---

## Honest Limitations & Non-Goals

- **Primary GPU support is Windows + NVIDIA CUDA**: `ModelSupervisor` isolates child processes via Win64 Job Objects on Windows and process groups on POSIX, and `llama-server` auto-launch is tested on Windows + CUDA 12/13. Linux/macOS users run CPU-only `L3` mode out of the box or can supply a local POSIX `llama-server` binary.
- **Not a drop-in generic RAG server**: Unlike `Mem0`, `Qdrant`, or HuggingFace `TEI`, this repository is purpose-built for **DeepSeek Harness (DSH)** Cordis hosts and single-user local workspaces (1k–50k memories) rather than multi-tenant cloud deployments.
- **Bilingual heuristic skew**: Deterministic negation, denial, date anchoring, and reported-speech guards are tuned primarily for Chinese and mixed ZH/EN technical conversations. Pure English/non-Chinese edge cases depend more heavily on the neural models and LLM distillation prompt.
- **Cold-start reranker latency**: Initial loading of PyTorch + `Qwen3-Reranker-0.6B` takes ~20–25 seconds once per worker boot (mitigated by asynchronous startup prewarm so chat turns fall back seamlessly to `L2`/`L3` while warming).

---

## Acknowledgments & Upstream References

- Built for the [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) plugin ecosystem and informed by DSH community memory patterns (`dsh-remembers`, `dsh-conversation-memory`, `RestRegular/dsh-memory`, `dsh-plain-memory`).
- Uses the Apache-2.0 [`Qwen3`](https://huggingface.co/Qwen) tokenizer (`plugins/dsh-auto-recall/lib/assets/tokenizer.json`) and supports local `Qwen3-Embedding-0.6B` / `Qwen3-Reranker-0.6B` weights via [`llama.cpp`](https://github.com/ggml-org/llama.cpp) and PyTorch.

## License

[MIT](LICENSE)
