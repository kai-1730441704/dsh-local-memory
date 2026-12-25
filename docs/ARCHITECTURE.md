# Architecture (`dsh-local-memory`)

`dsh-local-memory` is a local-first personal memory and context-continuity subsystem built for [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) hosts, covering both daily conversational companionship and engineering/work workflows. It combines three decoupled Cordis plugins (`dsh-memory-panel`, `dsh-auto-recall`, `dsh-continuity`) with a standalone SQLite WAL + dual-0.6B Python NDJSON JSON-RPC worker (`runtime/sandbox_v2/worker_v2.py`).

## 1. High-Level Topology

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ DSH Host (Node.js / Cordis)                                                  │
│                                                                              │
│  ┌─────────────────────────┐  ┌──────────────────────────┐  ┌──────────────┐ │
│  │ plugins/dsh-auto-recall │  │ plugins/dsh-continuity   │  │ dsh-memory-  │ │
│  │ • pre-step intent/plan  │  │ • compaction Loom (§ops) │  │ panel        │ │
│  │ • dsh_memory_search tool│◄─┼─• KV-cache idle pruner   │◄─┼─• Worker IPC │ │
│  │ • llm/stream adoption   │  │ • recovery capsule/fold  │  │ • HTTP + SSE │ │
│  │ • Qwen3 BPE grading     │  │ • forget-epoch masking   │  │ • React UI   │ │
│  └─────────────────────────┘  └────────────┬─────────────┘  └──────┬───────┘ │
└────────────────────────────────────────────┼───────────────────────┼─────────┘
                                             │  NDJSON JSON-RPC 2.0 (stdio)
                                             ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Python Worker (runtime/sandbox_v2/worker_v2.py)                              │
│                                                                              │
│  • SQLite WAL store (mem_v2.sqlite, application_id = 0x44534D00)             │
│  • Same-tx ShadowConnection Dual FTS5 (chunks_fts + clean_fts) + Vec Cache   │
│  • Hot Markdown Layer (USER.md 8 KiB / MEMORY.md 17 KiB) + CAS + Rollback    │
│  • Write Pipeline: 7-turn dual-track batching + auto 0.6B merge/supersession │
│  • C1 Two-Route Retrieval + Supersession Links + Dense-Span Focus            │
│  • Continuity RPCs: pre_compact_flush, sync_snapshot, fetch_enrichment       │
│  • Hyperbolic Decay + Cold Archive + 24h Contested Quarantine                │
│  • Directed-Cascade Permanent Erasure + SHA-256 Tombstones                   │
│  • ModelSupervisor (Win64 Job Object / POSIX PG + NVML Hysteresis)           │
└──────────────────┬───────────────────────────────────────┬───────────────────┘
                   │ Loopback HTTP + Bearer                │ Loopback HTTP + Bearer
                   ▼                                       ▼
     ┌───────────────────────────┐           ┌────────────────────────────────┐
     │ llama-server (CUDA)       │           │ reranker_service.py (PyTorch)  │
     │ Qwen3-Embedding-0.6B      │           │ Qwen3-Reranker-0.6B (bf16)     │
     │ Q8_0 GGUF · 1024-dim      │           │ 2-row lm_head + Packed SDPA    │
     └───────────────────────────┘           └────────────────────────────────┘
```

## 2. Core Subsystems

### 2.1 Storage, Shadow FTS & Hot-Layer Governance (`schema.py`, `hot.py`, `core/governance.py`)
- **Single-file SQLite WAL store** (`PRAGMA synchronous=FULL`, `PRAGMA foreign_keys=ON`, `PRAGMA application_id=0x44534D00`, `meta.schema_version='5'`).
- **Shadow commit hook (`ShadowConnection`)**: Dirty FTS5 markers (`cfts_dirty`) flush inside the committing SQLite transaction before `commit()`, keeping `clean_fts` synchronized with live rows with zero async drift.
- **Hot Markdown Layer (`USER.md` 8 KiB / `MEMORY.md` 17 KiB)**: Edits flow through `hot.propose` -> `hot.apply` with SHA-256 optimistic concurrency (CAS), unified diff preview, crash-recovery intents (`hot_write_intents`), explicit double-confirmation before removing any `correction` rule (`correction_requires_confirm`), and exact byte-level `oplog.rollback`.

### 2.2 Write-Path Pre-Storage Optimizations (`windows.py`, `cloud_schema.py`, `dynamics_engine.py`)
1. **Dual-track windowing**: Ordinary conversational turns accumulate in `memory_windows` and flush in 7-turn batches (`window_distill`), reducing cloud LLM calls by **85.7%**. Explicit hard rules bypass batching and commit synchronously into `L_pinned` in ~50 ms.
2. **Deterministic admission & anti-hallucination grounding**: Every candidate passes Pydantic contract validation and `cloud_schema.grounded` — rejecting negation flips, third-party preferences/reported speech, bare anaphora, fiction/roleplay framing, prompt injection, and credentials (`credentials.json`). Jokes auto-demote to `T0_1d` episodes; temporary requests cap at `T1_7d`.
3. **Live 0.6B vector dedup & single-slot supersession (`merge_long_neighbors`)**: Outside the write RPC critical path, once local `Qwen3-Embedding-0.6B` vectors sync, high-cosine same-subject neighbors (`>= 0.86`) are evaluated for compatible near-duplication (`long_near_duplicate`) or structured single-slot replacement (`single_slot_conflict`), automatically retiring stale `L_long` rows and projecting `supersession_links`.
4. **Tier caps & cold archive**: `T0_1d` enforces a daily admission cap (`25/day`); expired entries sweep into `cold_archive` + `cold_fts` where deadline-bounded searches can reactivate them on confirmed hits.

### 2.3 C1 Two-Route Retrieval, Bi-Temporal Anchoring & Host Evidence Grading (`c1.py`, `retrieval.py`, `bitemporal.py`, `dsh-auto-recall/`)
1. **Candidate generation, asymmetric query encoding & algebraic PRF**: Combines normalized FTS5 (`clean_fts`) and official asymmetric `Qwen3-Embedding-0.6B` encoding (`kind="query"` with mode-isolated prewarm keys vs existing `local-0.6b-ctx-v1` / `local-0.6b-raw-v1` index compatibility), projecting `supersession_links` so queries for obsolete terms surface the **live successor**. Short elliptical replies (`< 90` chars) link via `edges(type='turn_next')` (`chunks.id`) for cross-turn context leads without cascading permanent erasure across sessions. On `active` lookups, a single-GEMM algebraic PRF + orthogonal-residual + 1-hop diffusion pass over the resident Float32 matrix (`ram_block(RAW)`) and interrogative `or`/`vs` contrastive probes expand recall without extra LLM calls, while keeping `choose()` strictly inside one `pool=16` rerank call (`<= 2` post-top-14 reserved slots for residual/diffusion hits). Candidate pooling and Slots `2..k` apply submodular query-aspect coverage + Float32 cosine MMR + memoized session diversity while locking Slot 1 to preserve Single-Hop R@1.
2. **Zero-DDL bi-temporal anchoring, fragment stitching & `[Photo: ...]` preservation**: `bitemporal.py` resolves closed-class EN/ZH relative temporal expressions (`last week`, `yesterday`, `the weekend before`, `上周`, etc.) against each memory's `observed_at` into rerank-view annotations (`(~YYYY)`/`(~YYYY-MM)`/`(=YYYY-MM-DD)`) with **zero SQLite DDL changes** (`meta.schema_version='5'`), paired with a light temporal-overlap boost (`+0.05`). Adjacent short chunks stitch cleanly, `dense_span` / `focus` extract the highest query-density window (with EN sentence boundaries and `[Photo: ...]` tail pinning), and pure-ASCII rerank views skip synthetic `Keywords:` prefixes to prevent lexical-bait bias.
3. **Task-routed pruned-head packed-SDPA reranking (`reranker_service.py`, `model_supervisor.py`)**: Drops 151,934 unused vocabulary rows from `lm_head` (retaining `[no, yes]`), packs variable-length docs into block-diagonal causal SDPA batches (`<= 512` tokens), returns uncalibrated `yes - no` raw logits (`margins`) alongside probabilities, and routes allowlisted task instructions (`strict_attr` for `auto`, `partial_fact` for multi-hop `active`, `clue` for general/temporal `active`). Cold startup runs parallel `embed`+`rerank` prewarm with scoped 512 MiB `CUDA_CACHE_PATH` (POSIX `0o700` + symlink rejection) + `CUDA_MODULE_LOADING=LAZY` + `2x128` micro-warmup (`2.23 s` embed / `7.49 s` reranker on RTX 5080).
4. **Adaptive `3→8` cap, `sibling_context` & counterfactual attribution guard**: `c1_live` caps `auto` at 3 items and `active` at 3 items by default, dynamically expanding `active` up to `min(8, top_k)` on multi-hop/open-domain cues or `>= 4` distinct high-confidence source/day groups while attaching fail-closed privacy-verified `±1` `sibling_context` turns (`lib/privacy.js`). Structured `memories.meta.actor` metadata powers pre-filter counterfactual veto capture (`vetoed_best_rr`, `veto_gap`, `veto_dominated`), slashing LoCoMo Cat 5 distractor retrieval to `21.08%` while raising backend abstention to `24.44%`. JS formatting renders surviving evidence chronologically after relevance-ordered `S1`/`S2` grading, while strictly protecting daily Chinese `auto` companion liveliness (strict English epistemic framing is opt-in `lang:'en'` only).
5. **Degradation ladder (`L0 -> L1 -> L2 -> L3`)**:
   - `L0`: Full dual-0.6B (`Embedding + Reranker`, 10-doc / 384-token auto budget; `pool=16` single-call active budget).
   - `L1`: EWMA latency hysteresis (`> 220 ms` narrows to 8-doc / 320-token).
   - `L2`: Reranker shed or unavailable (Embedding + FTS5 with strict `degraded_admit`).
   - `L3`: Pure CPU / SQLite FTS5 mode (`expand_graph` excludes `turn_next` so graph expansion remains clean).
6. **Host planning & grading (`conversation.js`, `evidence.js`)**: Filters casual chitchat/fiction turns before hitting the worker, then grades surviving candidates into Tier A/B/C within an exact Qwen3 BPE token budget using logit-space margins (`margin_over_other_source >= 1.2`), zero-dictionary cross-lingual neural corroboration (`rr >= 0.85, cos >= 0.60, raw_cos >= 0.60`), conformal `verifiedLiteral` gating (`margin >= -2.0`), and conflict-aware `actor_mismatch` / `veto_dominated` guards (scoped to `auto` so `active` lookups and zero-conflict paraphrases pass cleanly) — reducing 60-case hard-negative FPR from `95.0%` (`L3`) to `1.67%` (`1/60`) at `100.0%` (`60/60`) positive `auto` R@3.

### 2.4 Evidence-Grounded Compaction Continuity & KV-Cache Pruning (`plugins/dsh-continuity/`)
- **Independent local SQLite WAL store** (`application_id = 0x44534300`, schema migrations in `src/migrations/`) with deferred zero-write private/no-trace readers and atomic promotion backups.
- **Pre-compaction flush & recovery capsule (`checkpoint.js`, `capsule.js`, `worker_client.js`)**: Monitors routed context pressure thresholds (`soft`/`hard`/overflow), flushes rolling state (`focus`, `cwd`, `paths`, `todos`, `constraints`, `commitments`) to `worker_v2.py` (`continuity.pre_compact_flush` / `sync_snapshot` / `fetch_enrichment`), and renders a bounded recovery capsule (`<!-- dsh-memory:continuity-restore -->`) after compaction, restart, or fork.
- **Dual-mode Work Fold (`buildWorkFold`)**: Keeps `cwd`, active `paths`, and open `todos` inside a 4-hour TTL `【工作折页】` section projected only for work-relevant turns, preventing engineering paths from leaking into casual conversation.
- **Compaction Loom (`compaction.js`, `journal.js`, `evidence.js`)**: Intercepts DSH `llm/stream` compaction prompts and replaces verbose handoff templates with bounded structured summaries (`【此刻】/【延续】/【近事】`). Every carried item requires an atomic `§ops:` edit (`add`/`upd`/`drop`) grounded against HMAC-attested real user turns (`evidence_meta_json`), bounded to 7-day freshness and max 2 carry generations (`↻0→↻2`), with mid-stream fail-closed revocation (`BlockAssembler`).
- **KV-Cache-Aware Idle Tool Pruner (`pruner.js`, `cache-audit.js`)**: Measures reclaimable `tool/result` residue (>8 KiB) and compares prefix cache refill cost against discounted future read savings (`worthPruning`) before invoking `toolResultPruner.pruneSession` via `agent.runMaintenance`.

### 2.5 Cross-Plugin Stream Adoption & Forget-Epoch Privacy Cascade (`adoption.js`, `governance.js`, `forgetting.py`, `privacy.js`)
- **Stream-aware adoption**: `dsh-auto-recall` observes `llm/stream` in RAM and sends `recall.confirm` only when output completes visibly. Aborted or errored streams never reinforce memory half-life.
- **Directed-cascade permanent erasure**: `memory.forget` purges all SQLite/FTS/vector/archive/queue state, records **SHA-256-only tombstones**, optimizes FTS5 inverted lists, and increments `forgetEpoch`.
- **3-plugin revocation cascade**: `dsh-memory-panel/lib/governance.js` broadcasts `forgetEpoch` transitions automatically to both:
  - `dsh-auto-recall`: invalidates in-flight claims and scrubs stale `dsh_memory_search` tool outputs to `[memory result expired]`;
  - `dsh-continuity`: stages atomic `pendingForgets` + `forgetFloors`, invalidates pre-forget checkpoints, preserves `tool-call`/`tool-result` wire pairing (`repairToolPairing`), and masks stale compacted summaries with `[早期对话摘要已因遗忘操作隐藏，请以当前对话和最新记忆库为准]`.

## 3. Scope & Architectural Boundaries
- **Single-node local architecture**: Built for single-user DSH workspaces (1k–50k memories) with SQLite WAL and in-memory Float32 vector scan rather than distributed multi-tenant vector clusters.
- **GPU platform validation**: Process isolation covers Win64 Job Objects (Windows) and POSIX process groups (Linux/macOS); automated CUDA `llama-server` supervision is validated on Windows + CUDA 12/13, while Linux/macOS run CPU `L3` out of the box or with a user-supplied POSIX `llama-server`.
- **Bilingual heuristic profile**: Deterministic negation, denial, date anchoring, and compaction Loom guards are tuned primarily for Chinese and bilingual ZH/EN dialogue, complemented by neural 0.6B retrieval for cross-lingual and English queries.
