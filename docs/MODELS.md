# Local Dual-0.6B Models Setup (`Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`)

`dsh-local-memory` runs at full retrieval capability (**L0 mode**) with two local 0.6B models managed automatically by `runtime/sandbox_v2/model_supervisor.py`:

| Role | Model | Runtime | Precision / Format | Typical Footprint |
| :--- | :--- | :--- | :--- | :--- |
| **Dense Embeddings** | `Qwen3-Embedding-0.6B` | `llama-server` (CUDA) | `Q8_0` GGUF (`1024`-dim) | ~0.8–1.0 GiB VRAM |
| **Cross-Encoder Reranker** | `Qwen3-Reranker-0.6B` | `runtime/reranker_service.py` (PyTorch) | `bfloat16` + 2-row pruned `lm_head` + packed SDPA | ~1.4–1.6 GiB VRAM |

> **Zero-GPU / CPU-Only Fallback (`L3` mode):** If no NVIDIA GPU or model directory is configured, the worker automatically degrades to pure SQLite FTS5 (`L3`) with zero crashes and zero external model dependencies.

## 1. Directory Layout

Place local assets under a dedicated model directory (for example `D:\dsh-models` or `~/.dsh/models`) and point `DSH_MEM_MODEL_ROOT` (or plugin config `modelAssetRoot`) to it:

```text
<DSH_MEM_MODEL_ROOT>/
├── manifest.sha256.json
├── Qwen3-Embedding-0.6B.gguf     # Q8_0 GGUF placed at the model root
├── llama-server/
│   ├── llama-server.exe          # Windows (or `llama-server` on Linux)
│   └── cuda_v12/                 # Windows CUDA 12 runtime DLLs (ggml-cuda.dll, etc.)
└── Qwen3-Reranker-0.6B/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.json
    └── merges.txt
```

## 2. Downloading Assets & Generating the Integrity Manifest

Use the included helper script `scripts/setup-models.py`:

```bash
# 1. Install PyTorch (CUDA 12.x) + transformers for the reranker subprocess
pip install -r requirements.txt
pip install -r requirements-reranker.txt

# 2. Download Qwen3-Reranker-0.6B (HuggingFace) into your model directory
python scripts/setup-models.py --model-root /abs/path/to/models --download-reranker

# 3. Download Qwen3-Embedding-0.6B-Q8_0.gguf (save as Qwen3-Embedding-0.6B.gguf at the model root)
#    and the official llama.cpp CUDA server release:
#    - GGUF: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF
#    - llama-server: https://github.com/ggml-org/llama.cpp/releases

# 4. Generate and verify SHA-256 manifest before enabling L0 mode
python scripts/setup-models.py --model-root /abs/path/to/models --generate-manifest
python scripts/setup-models.py --model-root /abs/path/to/models --verify
```

`ModelSupervisor` verifies `manifest.sha256.json` before spawning either subprocess and refuses to launch untrusted or corrupted binaries/weights.

## 3. How `reranker_service.py` Saves VRAM & Latency

Standard HuggingFace `AutoModelForCausalLM` inference on `Qwen3-Reranker-0.6B` projects every sequence through the full `151,936 × 1,024` vocabulary `lm_head` and left-pads every item in a batch to the longest document. `runtime/reranker_service.py` applies three focused optimizations while preserving ranking parity (in our 10-doc `bfloat16` A/B run with TF32 enabled, `max_margin_abs_diff` vs vanilla un-packed `transformers` was `0.25` logit units due to `bfloat16`/TF32 packed-SDPA accumulation rounding):

1. **2-Row Pruned `lm_head`**: At startup, extracts only `lm_head.weight[[no_id, yes_id]]` and drops the remaining 151,934 rows (`del model`), eliminating ~300 MiB of weights + peak logit allocations.
2. **Block-Diagonal Packed SDPA (`pack_rows`)**: Bin-packs multiple short candidates into shared rows (`<= 512` tokens per packed row) with an explicit causal + block-diagonal attention mask `(pos[:, None] >= pos) & (blocks[:, :, None] == blocks[:, None, :])` so unrelated documents never attend to each other and padding waste drops sharply.
3. **BPE-Exact Focused Windows (`focused_inputs`)**: Uses fast tokenizer `offset_mapping` + `bisect_left` centered around C1 `dense_span` anchors so long documents never truncate away the relevant answer span.

## 4. Runtime Safety Controls

- **Loopback-only IPC + Ephemeral Auth**: Both `llama-server` and `reranker_service.py` bind strictly to `127.0.0.1` on ephemeral random ports (never probing or binding `11434` / `18771`) with per-launch 256-bit Bearer tokens passed via environment/CLI.
- **Process Lifetime Isolation**: On Windows, both children attach to a `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Win64 Job Object so no orphan GPU processes remain if the host crashes. On POSIX, children spawn in isolated process groups terminated on close.
- **VRAM Pressure Hysteresis (`Pressure`)**: When NVML detects free VRAM below `2560 MiB` for `20s`, the supervisor automatically unloads the reranker (`L0 -> L2`) to avoid starving other GPU workloads, and restores it only once free VRAM stays above `6144 MiB` for `60s`.
- **Golden Embedding Check (`embed_gold.json`)**: On startup, `llama-server` embeds a deterministic reference sentence and verifies cosine similarity `>= 0.999` against `runtime/sandbox_v2/embed_gold.json` to catch driver/quantization regressions early.
