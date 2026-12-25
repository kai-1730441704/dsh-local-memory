# 本地双 0.6B 模型部署指南 / Local Dual-0.6B Models Setup

`dsh-local-memory` 在完整神经检索模式（**`L0`**）下仅需两个轻量级 0.6B 本地模型，由 `runtime/sandbox_v2/model_supervisor.py` 统一托管进程生命周期与健康探测：

| 角色 | 模型 | 托管运行时 | 精度 / 格式 | 典型显存增量（RTX 5080 实测） |
| :--- | :--- | :--- | :--- | :--- |
| **稠密向量检索** | `Qwen3-Embedding-0.6B` | `llama-server` (CUDA) | `Q8_0` GGUF（`1024` 维） | `+1,049.2 MiB`（冷启动 `2.94 s`） |
| **交叉编码重排** | `Qwen3-Reranker-0.6B` | `runtime/reranker_service.py` (PyTorch) | `bfloat16` + 2 行裁剪 `lm_head` + 打包 SDPA | `+1,461.1 MiB`（冷启动 `11.19 s`） |

> **零 GPU / 纯 CPU 降级（`L3` 模式）**：若宿主机没有 NVIDIA 显卡，保持不配置 `modelAssetRoot` 并显式设置 `prewarmModels: false`（或环境变量 `DSH_MEM_NO_PREWARM=1`），Worker 会以纯 SQLite FTS5 (`L3`) 模式零崩溃运行，面板平静显示 `就绪 (L3)`，无需下载任何权重文件。

---

## 1. 目录结构 / Directory Layout

在磁盘上准备一个独立模型目录（如 `D:\dsh-models` 或 `~/.dsh/models`，**不要放在仓库目录内**），并将 `DSH_MEM_MODEL_ROOT` 或 `cordis.patch.yml` 中的 `modelAssetRoot` 指向其绝对路径：

```text
<DSH_MEM_MODEL_ROOT>/
├── manifest.sha256.json          # 全部受管资产的 SHA-256 完整性清单
├── Qwen3-Embedding-0.6B.gguf     # Q8_0 GGUF，直接置于模型根目录
├── llama-server/
│   ├── llama-server.exe          # Windows（Linux / macOS 为 `llama-server`，权限 0755）
│   ├── libllama.dll / ggml.dll   # Windows 共享运行库
│   └── cuda_v12/                 # Windows CUDA 12 运行时 DLL（ggml-cuda.dll、cudart*.dll 等）
└── Qwen3-Reranker-0.6B/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.json
    └── merges.txt
```

---

## 2. 依赖安装与一键拉取 / Installing Dependencies & Downloading Assets

仓库将模型下载助手独立拆至 [`requirements-setup.txt`](../requirements-setup.txt)（`huggingface_hub>=0.25,<2.0`），核心运行时零冗余。使用内置脚本 [`scripts/setup-models.py`](../scripts/setup-models.py) 完成全自动拉取、解压归位与 SHA-256 清单核验：

```bash
# 1. 安装核心运行时 + 下载助手 + 重排依赖（NVIDIA 显卡请安装匹配 CUDA 版本的 PyTorch）
pip install -r requirements.txt
pip install -r requirements-setup.txt -r requirements-reranker.txt

# 2. --dry-run 预演：零联网、零写盘打印精确下载 URL 与落盘路径
python scripts/setup-models.py --model-root /abs/path/to/models --download-all --dry-run

# 3. 一键全量准备（Reranker + Embedding GGUF + llama-server + 生成 manifest.sha256.json + 校验）
python scripts/setup-models.py --model-root /abs/path/to/models --download-all

# 国内网络建议加 --hf-mirror（仅接受无凭据的 https:// 镜像，自动注入 HF_ENDPOINT）
python scripts/setup-models.py --model-root /abs/path/to/models --download-all --hf-mirror https://hf-mirror.com

# 锁版本与分步下载示例（所有 v0.1.0 参数 100% 向后兼容）：
python scripts/setup-models.py --model-root /abs/path/to/models --download-reranker
python scripts/setup-models.py --model-root /abs/path/to/models --download-embed \
  --embed-repo Qwen/Qwen3-Embedding-0.6B-GGUF --embed-file Qwen3-Embedding-0.6B-Q8_0.gguf
python scripts/setup-models.py --model-root /abs/path/to/models --download-llama --llama-tag b5400
python scripts/setup-models.py --model-root /abs/path/to/models --generate-manifest
python scripts/setup-models.py --model-root /abs/path/to/models --verify
```

### 下载、解压安全与 `.cache/` 自动清理

- **严格 HTTPS 镜像校验**：`--hf-mirror` 仅允许纯净 `https://` 源，拒绝 HTTP、URL 内嵌账号密码、query 或 fragment。
- **零信任解压与暂存验证**：`--download-llama` 请求官方 `ggml-org/llama.cpp` GitHub Releases API（默认 `latest`，建议生产使用 `--llama-tag <tag>` 锁定版本），解压前校验全部 ZIP/TAR 条目（拒绝 `..` 路径穿越、绝对路径、盘符前缀、符号链接/硬链接/设备节点），在临时目录通过可执行文件与非空校验后再原子拷贝；Windows 端会自动将 `ggml-cuda*`、`cudart*`、`cublas*` 等 DLL 归位至 `llama-server/cuda_v12/`（严格匹配 `model_supervisor.py:_LLAMA_REQUIRED`）。
- **`.cache/` 自动清理**：`download_reranker` 完成后及 `generate_manifest` 执行前均会自动删除 `Qwen3-Reranker-0.6B/.cache/`，且清单收集主动跳过 `.cache` 目录，防止 HuggingFace 临时元数据污染 `manifest.sha256.json` 导致后续启动校验失败。
- **启动前强制完整性核验**：`ModelSupervisor` 在拉起子进程前必须校验 `manifest.sha256.json`，拒绝执行任何缺失或篡改的二进制与权重文件。

---

## 3. `L3 → L0` 最小升级步骤 / Minimal Upgrade Checklist (`L3 → L0`)

若你已经跑通了纯 CPU `L3` 模式，仅需 4 步平滑升级到双 0.6B `L0`：

1. **装依赖**：`pip install -r requirements-setup.txt -r requirements-reranker.txt`（确认 `python -c "import torch; print(torch.cuda.is_available())"` 为 `True`）。
2. **拉资产**：运行 `python scripts/setup-models.py --model-root /abs/path/to/models --download-all --hf-mirror https://hf-mirror.com`（确认输出 `ok: true`）。
3. **改配置**：在 DSH `cordis.patch.yml` 中：
   - `dsh-memory-panel` 下设置 `modelAssetRoot: /abs/path/to/models`、`prewarmModels: true`、`retrieval_profile: c1_live`；
   - `dsh-auto-recall` 下同步取消注释 `retrieval_profile: c1_live`。
4. **重启并自检**：重启 DSH 后，后台会增量补齐历史记忆的双路影子向量；执行只读自检验证 `L0_ready` 与数据库索引健康：
   ```bash
   python scripts/doctor.py --db /abs/path/to/mem_v2.sqlite --model-root /abs/path/to/models
   ```

---

## 4. 非 CUDA 与跨平台提示 / Non-CUDA & Cross-Platform Notes

- **无 NVIDIA 显卡（纯 CPU / AMD / Intel / 核显）**：直接留空 `modelAssetRoot`（并将 `prewarmModels: false`），系统默认以零依赖的 SQLite FTS5 **`L3`** 模式运行，所有治理、遗忘、热层 CAS 与压缩手帐功能完全可用，且不会弹出降级告警。
- **Linux / macOS**：开箱支持 CPU `L3`。若需启用本地模型，可运行 `--download-llama` 拉取对应平台预编译包或将本地编译的 POSIX `llama-server` 放至 `<model-root>/llama-server/llama-server`（权限 `0755`），再执行 `--generate-manifest`；请注意自动化 CUDA 12/13 双 0.6B 监督与 NVML 显存迟滞目前以 **Windows + NVIDIA CUDA 12/13** 为完整实测基线，macOS/Linux GPU 后端需视各自 PyTorch / `llama.cpp` 构建环境验证。
- **上游 `llama.cpp` Release 资产变动**：如 `--download-llama` 提示在 `latest` 中未匹配到 Windows CUDA 12 压缩包，请传入 `--llama-tag <release-tag>` 锁定已知提供 CUDA 12 构建的发行标签。

---

## 5. Embedding 模型签名漂移检测 / Embedding Model Signature Drift Detection

不同量化或不同版本的 Embedding 模型位于不兼容的向量空间。为杜绝静默检索劣化，`v0.2.0` 引入了确定性的 **Embedding 模型签名漂移检测**：

- **自动记录**：首次增量同步向量（`sync_vectors_incremental`）或全量重建索引（`rebuild_all_shadow_indexes`）时，系统读取 `<model-root>/manifest.sha256.json` 中 `Qwen3-Embedding-0.6B.gguf` 的 64 位 SHA-256 摘要，并持久化写入 SQLite `meta.embed_model_sig`（`runtime/sandbox_v2/retrieval_index.py`）。
- **实时与离线双检**：
  - 运行时：`worker_v2.py` 在 `health.status` 与 `effective_config` 中将数据库记录的 `storedModelSig` 与当前资产目录的 `expected_embed_model_sig` 比对；一旦不匹配，立即置位 `retrieval_health.model_sig_mismatch = true` 与 `reason = "model_sig_mismatch"`，面板顶部弹出降级告警横幅。
  - 离线体检：`python scripts/doctor.py --db <db> --model-root <models>` 会在只读模式下报告 `model_sig_mismatch` 并返回非零退出码。
- **处置建议**：升级或更换 GGUF 模型后，先做好 `scripts/backup-restore.py backup` 离线备份，再通过维护脚本调用 `rebuild_all_shadow_indexes` 清理旧向量并按新模型签名全量重算影子索引。

---

## 6. `reranker_service.py` 显存与延迟优化 / How `reranker_service.py` Saves VRAM & Latency

原生 HuggingFace `AutoModelForCausalLM` 在 `Qwen3-Reranker-0.6B` 推理时会对所有 token 投影完整 `151,936 × 1,024` 词表 `lm_head`，且按批次最长文档做左填充。`runtime/reranker_service.py` 在保持排序一致性的同时实施三项精简优化：

1. **2 行裁剪 `lm_head`**：启动加载后仅保留 `lm_head.weight[[no_id, yes_id]]`，释放其余 151,934 行（`del model`），直接消除约 300 MiB 常驻权重与峰值 logits 显存。
2. **块对角打包 SDPA（`pack_rows`）**：将多篇短候选文档装箱拼入共享行（每打包行 `<= 512` token），通过显式因果 + 块对角注意力掩码 `(pos[:, None] >= pos) & (blocks[:, :, None] == blocks[:, None, :])` 隔离文档间注意力，大幅削减 padding 算力浪费。
3. **BPE 精确聚焦窗口（`focused_inputs`）**：基于 fast tokenizer `offset_mapping` + `bisect_left`，以 C1 `dense_span` 锚点为中心裁剪长文档，防止关键答案片段被截断。

---

## 7. 运行时安全控制 / Runtime Safety Controls

- **仅环回 IPC + 临时认证**：`llama-server` 与 `reranker_service.py` 严格绑定 `127.0.0.1` 随机端口（绝不探测或占用 `11434` / `18771`），每次启动生成独立 256-bit Bearer Token。
- **进程生命周期隔离**：Windows 绑定 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Win64 Job Object，POSIX 使用独立进程组，宿主异常退出时确保零孤儿 GPU 进程残留。
- **CUDA 缓存安全加固**：为模型子进程配置独立 512 MiB `CUDA_CACHE_PATH`（POSIX `0o700` 按 UID 隔离、拒绝符号链接/Windows 重解析点）与 `CUDA_MODULE_LOADING=LAZY`，异常时安全回退禁用缓存。
- **NVML 显存压力迟滞**：空闲显存低于 `2,560 MiB` 持续 `20 s` 自动卸载重排模型（`L0 → L2`）为其他 GPU 任务让路；高于 `6,144 MiB` 持续 `60 s` 后自动恢复。
- **黄金向量自检（`embed_gold.json`）**：`llama-server` 启动后对固定基准句做编码并校验余弦相似度 `>= 0.999`，提前拦截驱动或量化异常。
