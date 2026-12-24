# Architecture (`dsh-local-memory`)

`dsh-local-memory` is a local-first memory subsystem built for [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) hosts. It combines two lightweight Cordis plugins (`dsh-auto-recall` and `dsh-memory-panel`) with a standalone SQLite + dual-0.6B Python NDJSON JSON-RPC worker (`runtime/sandbox_v2/worker_v2.py`).

## 1. High-Level Topology

```
┌────────────────────────────────────────────────────────────────────┐
│ DSH Host (Node.js / Cordis)                                        │
│                                                                    │
│  ┌───────────────────────────┐   ┌──────────────────────────────┐  │
│  │ plugins/dsh-auto-recall   │   │ plugins/dsh-memory-panel     │  │
│  │ • agent/pre-step recall   │   │ • Worker lifecycle & IPC     │  │
│  │ • dsh_memory_search tool  │◄─►│ • HTTP JSON-RPC + SSE events │  │
│  │ • llm/stream adoption     │   │ • Host LLM reverse-RPC bridge│  │
│  │ • Auth gate & Qwen BPE    │   │ • React 3-tab UI (client.js) │  │
│  └───────────────────────────┘   └──────────────┬───────────────┘  │
└─────────────────────────────────────────────────┼──────────────────┘
                                                  │ NDJSON JSON-RPC 2.0 (stdio)
                                                  ▼
┌────────────────────────────────────────────────────────────────────┐
│ Python Worker (runtime/sandbox_v2/worker_v2.py)                    │
│                                                                    │
│  • SQLite WAL store (mem_v2.sqlite, application_id = 0x44534D00)   │
│  • Dual FTS5 (chunks_fts + clean_fts) + Float32 Vector Cache       │
│  • Hot Markdown Layer (USER.md 8 KiB / MEMORY.md 17 KiB) + CAS     │
│  • C1 Two-Route Retrieval + Supersession Links + Dense-Span Focus  │
│  • Hyperbolic Decay + Cold Archive + 24h Contested Quarantine      │
│  • Directed-Cascade Permanent Erasure + SHA-256 Tombstones         │
│  • Anti-Hallucination Verbatim Grounding (cloud_schema.py)         │
│  • ModelSupervisor (Win64 Job Object / POSIX PG + NVML Hysteresis) │
└──────────────────┬───────────────────────────────┬─────────────────┘
                   │ Loopback HTTP + Bearer        │ Loopback HTTP + Bearer
                   ▼                               ▼
     ┌───────────────────────────┐   ┌───────────────────────────────┐
     │ llama-server (CUDA)       │   │ reranker_service.py (PyTorch) │
     │ Qwen3-Embedding-0.6B      │   │ Qwen3-Reranker-0.6B (bf16)    │
     │ Q8_0 GGUF · 1024-dim      │   │ 2-row lm_head + Packed SDPA   │
     └───────────────────────────┘   └───────────────────────────────┘
```

## 2. Core Subsystems

### 2.1 Storage & Schema (`schema.py`, `migrations/`)
- **Single-file SQLite WAL store** (`PRAGMA synchronous=FULL`, `PRAGMA foreign_keys=ON`, `PRAGMA application_id=0x44534D00`, `meta.schema_version='5'`).
- **Shadow commit hook (`ShadowConnection`)**: Dirty FTS5 markers (`cfts_dirty`) are flushed inside the same SQLite transaction before `commit()`, keeping `clean_fts` synchronized with live rows without asynchronous drift.
- **Hot Markdown Layer (`hot.py`, `core/governance.py`)**:
  - `USER.md` (8 KiB cap) and `MEMORY.md` (17 KiB cap) hold high-priority pinned context.
  - Edits go through `hot.propose` -> `hot.apply` with SHA-256 optimistic concurrency (CAS), unified diff preview, byte-limit overflow flags, crash-safe write intents (`hot_write_intents`), and reversible `oplog.rollback`.
  - **Correction Invariant**: Any edit or retirement that removes a `correction` rule or `〔教训·勿再犯〕` marker requires explicit `confirm_correction: true` confirmation; otherwise the transaction raises `correction_requires_confirm` and leaves files untouched.

### 2.2 C1 Two-Route Retrieval & Evidence Grading (`c1.py`, `retrieval.py`, `evidence.js`)
1. **Candidate generation**: Combines normalized FTS5 (`clean_fts`) and local dense vector cosine similarity (`local-0.6b-ctx-v1` / `local-0.6b-raw-v1`).
2. **Supersession projection (`supersession_links`)**: When a new memory supersedes an older one, querying an obsolete identifier (e.g., an old tool or stack name) retrieves the **live successor** instead of resurrecting retired text.
3. **Fragment stitching & `dense_span`**: Adjacent short chunks from the same section are stitched when a sentence or list was split, and `dense_span` sweeps query-term intervals to feed the highest-density window into the reranker.
4. **Cross-encoder reranking (`reranker_service.py`)**: Scores the top candidate pool with `Qwen3-Reranker-0.6B` and fuses `rr` with base rank and hyperbolic retention strength.
5. **Degradation ladder (`L0 -> L1 -> L2 -> L3`)**:
   - `L0`: Full dual-0.6B (`Embedding + Reranker`, 10-doc / 384-token auto budget).
   - `L1`: EWMA latency hysteresis (>220 ms -> narrows to 8-doc / 320-token).
   - `L2`: Reranker shed or unavailable (Embedding + FTS5 with strict degraded admission).
   - `L3`: Pure CPU / SQLite FTS5 mode (requires strict literal identifier hits under `c1_live`, or standard BM25/fusion under `v2_safe`).
6. **Host-side Evidence Grading (`dsh-auto-recall/evidence.js`)**: Grades surviving items into Tier A (direct injection), Tier B (supporting context), and Tier C (compact index pointers) within an exact Qwen3 BPE token budget.

### 2.3 Stream-Aware Adoption & Privacy TOCTOU Defense (`adoption.js`, `auth-gate.js`, `privacy_guard.py`)
- **Deferred confirmation**: `recall.query` returns a signed `confirmation_id` and `binding` (`session_id`, `turnId`, `requestId`, `authVersion`, `forgetEpoch`, `contentHash`).
- **Stream observation**: `dsh-auto-recall` wraps `llm/stream` in RAM only. If a turn is aborted, errors out, or produces no visible output, `recall.confirm` is never sent, preventing unrendered injections from artificially reinforcing memory half-life.
- **Stale tool output scrubbing**: Prior `dsh_memory_search` tool results whose `forgetEpoch` or privacy policy changed are scrubbed to `[memory result expired]` before the next prompt step.
- **Snapshot consistency during inference**: `worker/dispatch.py` releases the dispatch lock during GPU inference so reads do not block writes, then verifies `forgetEpoch`, `index_generation`, and `privacy` policy before returning; if any changed, it either retries once or returns `recall_state: "stale"`.

### 2.4 Memory Dynamics, Cold Archive & 24h Quarantine (`dynamics_engine.py`)
- **Retention tiers**: `T0_1d`, `T1_7d`, `T2_14d`, `L_long`, `L_pinned`.
- **Hyperbolic strength decay**: `1 / (1 + elapsed_days / half_life_days)`. Confirmed recalls and explicit references reinforce half-life (bounded by daily/session caps).
- **Cold archive (`cold_archive` + `cold_fts`)**: Expired or evicted entries move to a separate FTS5-indexed archive queried with a strict SQLite progress-handler deadline (`timeout_ms`). Confirmed hits enqueue async reactivation back into `T1_7d`.
- **24-hour contested quarantine**: When a user explicitly denies a recently recalled auto-memory, it enters `quarantine_state='contested'` immediately (hiding it from recall while preserving a 24-hour user restore window in the panel before automatic retirement). Protected `correction`/`boundary`/`L_pinned` entries are immune to automatic quarantine.

### 2.5 Directed-Cascade Permanent Erasure (`forgetting.py`)
- `memory.forget` executes a bounded directed cascade across `memories`, `chunks`, `chunks_fts`, `clean_fts`, `vectors`, `edges`, `cold_archive`, `cold_fts`, `prospective_loops`, `llm_task_queue`, and `retrieval_dependencies`.
- Every deleted identifier and normalized body is written to `forget_tombstones` **strictly as a SHA-256 digest** — zero plaintext survives on disk.
- `forgetEpoch` is incremented and broadcast via `memory.forgotten` to invalidate in-flight prewarm caches and host confirmations, and FTS5 indexes run `'optimize'` to purge deleted inverted-list segments.
- Subsequent ingestion attempts matching a tombstone digest are rejected (`permanently_forgotten`), preventing resurrection.

### 2.6 Anti-Hallucination Window Distillation (`windows.py`, `cloud_schema.py`, `llm_queue.py`)
- Conversation turns are buffered in `memory_windows` and distilled asynchronously via a reverse-RPC cloud LLM bridge (`host.llm_complete`) when enabled.
- Every proposed memory must pass strict Pydantic schema validation **and** deterministic verbatim grounding (`cloud_schema.grounded`):
  - `evidence_quote` must appear verbatim inside the referenced user turn.
  - Negation markers, quantifiers/numbers (`quantities.py`), dates/paths, speaker roles, and non-generic subject labels must stay consistent between quote and distilled body.
  - Third-party reported speech, fiction/roleplay frames, prompt-injection payloads, and credentials (`credentials.json`) are deterministically rejected before touching SQLite.

## 3. Known Limitations & Boundaries
- **Primary GPU platform**: Subprocess lifetime isolation uses Win64 Job Objects on Windows and process groups (`start_new_session=True`) on POSIX. The `llama-server` auto-launcher is verified on Windows + NVIDIA CUDA 12; Linux/macOS users can run CPU-only `L3` mode out of the box or supply a matching local `llama-server` binary.
- **Language heuristics**: Deterministic negation, denial, date anchoring, and reported-speech regexes are strongest on Chinese and mixed ZH/EN technical prose; pure English/other-language nuances rely more heavily on the neural models and LLM distillation prompt.
- **Single-node local scope**: Designed for single-user local workspaces (1k–50k memories) via SQLite WAL + in-memory Float32 vector matrix scan — not a distributed multi-tenant vector database.
