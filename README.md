# dsh-local-memory

**面向 [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) 的本地优先个人长期记忆与上下文连续性底座** — 单机部署、零外部数据库服务，**兼顾长期陪伴对话与工程工作记忆**。

> **English Summary**: `dsh-local-memory` is a local-first, pluggable long-term memory and context-continuity foundation for [DeepSeek Harness (DSH)](https://github.com/deepseek-ai), serving both daily conversational companionship and technical workflows on a single machine. It pairs three decoupled Cordis plugins (`dsh-memory-panel`, `dsh-auto-recall`, `dsh-continuity`) with a standalone SQLite WAL + FTS5 + dual-0.6B Python worker (`Qwen3-Embedding-0.6B` + pruned-head packed-SDPA `Qwen3-Reranker-0.6B`, ~2.45 GiB VRAM delta in `L0`, or zero-GPU CPU `L3` fallback). Beyond hybrid retrieval and low false-recall gating, it provides write-path noise filtering, automatic deduplication/supersession, evidence-grounded compaction with KV-cache-aware tool pruning, directed-cascade permanent erasure, and stdlib-only backup/restore ops CLIs.

---

## 定位与适用场景

大多数 Agent 记忆原型只停留在“向量相似度 + 拼进提示词”，长期使用很快会遇到日常噪点污染、误召回串台、跨日时间错位、长对话压缩幻觉、工具残留拖垮 KV-Cache 以及删不干净等问题。`dsh-local-memory` 将上述完整生命周期收口到一套可审计的本地运行时中：

- **场景一：即插即用替代标准 DSH 记忆插件**
  可直接替代单功能 DSH 记忆/检索插件，为任意标准 DSH `agent/pre-step` 与 `tools` 通道提供统一的长期记忆与上下文连续性（停用原有记忆插件、挂入本套件即可零代码切换）。自然覆盖日常陪伴（时间锚定、防串人抗污染、温和自然的中文回忆呈现）与工程工作（多跳检索、精确标识符定位、4 小时 TTL 工作折页隔离、`>8 KiB` 工具残留按 KV-Cache 收益裁剪）。
- **场景二：重度一体化框架的底层记忆底座（如 AuraBot V2 等多角色 / QQ 集成插件）**
  我们保持诚实边界：重度一体化框架往往包含私有的社交、好感或人设状态总线，本套件**不宣称**零代码替代这些私有情感总线；但此类项目完全可以通过本套件暴露的标准 Cordis 服务（`dshMemoryWorker` / `dshAutoRecall`）或 Worker stdio JSON-RPC，将底层 SQLite WAL 存储、混合检索与重排、写前去重提纯、定向级联遗忘与压缩治理剥离给本底座，上层专注玩法与人设逻辑。

### 套件组成（三插件解耦，可全量或按需挂载）

| 组件 | 职责 |
| :--- | :--- |
| `plugins/dsh-memory-panel` | Python Worker 生命周期托管、HTTP/SSE 桥接、反向 RPC 提纯通道、3 标签页侧边栏治理面板（热层 CAS 审批、争议隔离、操作回滚、显式降级横幅） |
| `plugins/dsh-auto-recall` | `agent/pre-step` 意图门控自动召回、主动检索工具 `dsh_memory_search`（支持 `source`/`section`/`actor`/`offset`）、流式采纳确认与 Qwen3 BPE 证据分级 |
| `plugins/dsh-continuity` *(可选)* | 证据锚定式压缩手帐 Loom（`【此刻】/【延续】/【近事】` + HMAC `§ops:` 核验）、4 小时工作折页、KV-Cache 感知空闲工具裁剪与遗忘摘要遮罩 |
| `runtime/sandbox_v2/worker_v2.py` | 独立 Python NDJSON JSON-RPC 2.0 后端：SQLite WAL、同事务 `ShadowConnection` FTS5、7 轮双轨写窗、双 0.6B 检索监督器（`L0→L3`）与级联永久遗忘 |

---

## 1. 3 分钟零显卡（CPU / `L3`）极速跑通

无需 GPU、无需下载任何大模型，纯 SQLite FTS5 (`L3`) 即可完整运行读写、治理、遗忘与压缩连续性。

```bash
# 1. 安装核心 Python 运行时（仅 3 个依赖：numpy / pydantic / markdown-it-py）
pip install -r requirements.txt

# 2. 一键只读环境与契约体检（Windows 通常用 python，Linux/macOS 常用 python3）
python scripts/doctor.py

# 3. 跑本地离线测试与隐私审计（全部零 GPU）
pip install pytest
python -m pytest tests/py --ignore=tests/py/test_locomo_eval.py -v
# 如需运行含 LoCoMo 评测用例的全量测试，请额外安装：pip install -r requirements-eval.txt
npm run test:js
npm run test:e2e
npm run audit:privacy
```

**挂入 DSH**：参考 [`examples/cordis.patch.example.yml`](examples/cordis.patch.example.yml) 与 [`examples/.env.example`](examples/.env.example)，将插件片段合并至你的 DSH profile 配置文件（例如 Windows 的 `%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml` 或 Linux/macOS 的 `~/.dsh/profiles/<profile>/cordis.patch.yml`）：

- **路径要求**：`dbPath`、`hotDir`、`workerScript`、`dataDir` 均需使用**绝对路径**（不要写 `~`）。
- **Windows / Linux `python` 差异**：留空 `pythonBin` 时会自动按平台探测（Windows 优先 `%LOCALAPPDATA%\Programs\Python\Python313/312/311\python.exe` 再回退 `python`，Linux/macOS 默认 `python3`）；若使用 Conda/venv，请显式设置 `pythonBin` 或环境变量 `DSH_PYTHON_BIN`。
- **纯 CPU `L3` 模式**：保持不配置 `modelAssetRoot`，并显式设置 `prewarmModels: false`（或环境变量 `DSH_MEM_NO_PREWARM=1`；否则默认会尝试预热本地模型），面板将平静显示 `就绪 (L3)`，无误报警。
- **修改面板前端 TSX 后重建单文件 `client.js`** *(仅开发者需要)*：`npm install --no-save esbuild && npm run build:panel`。

---

## 2. 一页 `L3 → L0` 双 0.6B 最小升级步骤

具备 NVIDIA GPU（建议空闲显存 `>= 4 GiB`，RTX 5080 实测双 0.6B 增量合计约 **2.45 GiB / 2,510.3 MiB**）时，按以下 3 步升级至全能力 `L0` 模式（详见 [`docs/MODELS.md`](docs/MODELS.md)）：

```bash
# 1. 安装模型下载助手与本地重排依赖（请确保 PyTorch 匹配本机 CUDA 版本）
pip install -r requirements-setup.txt -r requirements-reranker.txt

# 2. 预演并一键下载双 0.6B 权重 + llama-server + 生成 SHA-256 清单 + 自动校验
python scripts/setup-models.py --model-root /abs/path/to/models --download-all --dry-run
python scripts/setup-models.py --model-root /abs/path/to/models --download-all --hf-mirror https://hf-mirror.com
# 注：--llama-tag <tag> 可锁定 llama.cpp 版本；亦支持 --download-embed / --download-llama / --download-reranker 分步拉取
```

3. **在 `cordis.patch.yml` 中启用 `L0` 并自检**：
   - 在 `dsh-memory-panel` 中配置 `modelAssetRoot: /abs/path/to/models`、`prewarmModels: true`，并**同时**在 `dsh-memory-panel` 与 `dsh-auto-recall` 下取消注释 `retrieval_profile: c1_live`。
   - 重启 DSH 后执行只读体检，确认 `models` 为 `L0_ready`、`database` 索引就绪：
     ```bash
     python scripts/doctor.py --db /abs/path/to/mem_v2.sqlite --model-root /abs/path/to/models
     ```

---

## 3. 实测核验的 DSH 多版本兼容矩阵

| DSH 版本 / 运行组件 | 支持状态 | 实测核验细节与边界说明 |
| :--- | :--- | :--- |
| **DSH `0.3.0-rc.2` – `0.3.0-rc.5`** *(当前桌面推送版)* | **完全支持** | 已逐包源码核验：内置 `client.js` 单参 `factory(require)`、`'tool-calls'` 流式终态确认与 PTC 工具 schema 兼容；要求 Node `>= 22.16.0`（Desktop `0.3.0-rc.5` 内置 Node `24.22.3`） |
| **DSH `0.4.0-alpha.1`** *(上游最新版 `e018ed8b`)* | **核心运行时已适配** | 已适配：`agent/request-error` + `agent/request-finish` 双监听、`<recent-messages>` 顺序词法剥离与新版序言、`host: 'independent'` 远程 SSH/exec-host 支持、`connection:authentication` + `connection.authentication` 双键兼容（含 LIFO 释放）、相对路径 SSE（`dsh-mem/events`）。需 Node `^24.22.3 \|\| >=26.13.1`。**诚实边界**：Standard Schema `Config` 运行与同步均正常，仅 `dsh config schema` 诊断标为 `unsupported`；与实验性 `@deepseek-ai/dsh-tool-session-query` 零工具名冲突可共存 |
| **Python 运行时** | `>= 3.11` *(测试于 `3.13`)* | 核心仅 3 个依赖（`numpy`、`pydantic`、`markdown-it-py`）；`scripts/backup-restore.py` 100% 纯标准库 |
| **SQLite 存储** | `user_version=4` / `meta.schema_version='5'` | WAL 模式，零外部数据库服务；迁移前自动通过 `VACUUM main INTO` 生成 `.vN.bak` 一致性快照 |
| **可选 GPU 栈 (`L0`)** | Windows + NVIDIA CUDA 12/13 已实测 | `Qwen3-Embedding-0.6B` (Q8_0 `llama-server`) + `Qwen3-Reranker-0.6B` (`bfloat16` PyTorch)；Linux/macOS 开箱支持 CPU `L3` 并可指向本机 POSIX `llama-server` |

---

## 4. 本地运维 4 件套（零新增重框架）

1. **一键只读体检 [`scripts/doctor.py`](scripts/doctor.py)**
   检查 Python/Node 环境、8 组跨语言契约文件哈希（`credentials.json`、`owner-date.json`、`policy.json`、`markers.json`、`privacy-fields.json`、`qwen-single-han.b64`、`sqlite-stores.json`、`rerank-instructs.json`）、SQLite `?mode=ro` 完整性（WAL/FTS/向量/embedding 模型签名漂移/墓碑复活抽查）、热层字节上限与凭据检查、模型资产校验，以及结构化脱敏 trace 查看：
   ```bash
   python scripts/doctor.py --db /abs/path/to/mem_v2.sqlite --hot-dir /abs/path/to/runtime --model-root /abs/path/to/models
   python scripts/doctor.py --trace-log /abs/path/to/auto-recall.jsonl --request-id <requestId-or-turnId> --json
   ```
2. **在线 WAL 原子备份与安全恢复 [`scripts/backup-restore.py`](scripts/backup-restore.py)**（100% 纯标准库）
   使用 `sqlite3.Connection.backup()` 在线热备 + `PRAGMA quick_check` + SHA-256 清单（默认拒绝输出到仓库目录内）；`verify` 严防路径穿越/符号链接/未登记成员；`restore` 先验证再自动生成 `.pre-restore.<timestamp>.bak` 回滚点，内置 **`forgetEpoch` 防删后复活护栏**（拒绝用旧备份覆写更高 `forgetEpoch` 的目标库，除非显式 `--allow-forget-rollback`），恢复后自动清理陈旧 `-wal`/`-shm` 并执行 `governance_audit` 与索引核验。
   ```bash
   npm run backup -- backup --db /abs/path/to/mem_v2.sqlite --hot-dir /abs/path/to/runtime --continuity-dir /abs/path/to/continuity --out /abs/path/outside-repo/mem-backup.tar.gz
   npm run backup -- verify --archive /abs/path/outside-repo/mem-backup.tar.gz
   npm run backup -- restore --archive /abs/path/outside-repo/mem-backup.tar.gz --db /abs/path/to/mem_v2.sqlite --hot-dir /abs/path/to/runtime --continuity-dir /abs/path/to/continuity --force
   # 如需加密导出，可直接对备份归档接 age / gpg（例：age -p -o mem-backup.tar.gz.age mem-backup.tar.gz）
   ```
3. **显式 `L0–L3` 降级告警与跨层脱敏 Trace**
   `health.status` 输出索引感知的 `retrieval_health`（同时覆盖模型故障、索引脏/缺表、embedding 模型哈希漂移），面板顶部以琥珀色 `降级 L1/L2/L3` 胶囊 + 横幅提示，有意纯 CPU `L3` 则显示平静 `就绪 (L3)`。`requestId`/`turnId` 贯穿 `dsh-auto-recall` → `worker_v2.py` → `auto-recall.jsonl` → 面板 `InjectTab`；日志默认按 **`5 MiB` / `3` 份**自动轮转、POSIX `0o600` 权限，递归清理嵌套凭据，且 `noTrace` / `privateMode` 下严格零落盘。
4. **遗忘闭环与数据安全落盘**
   永久删除返回**仅含匿名计数的回执**、跨三插件广播 `forgetEpoch` 并遮罩历史压缩摘要，收尾即时执行 `PRAGMA wal_checkpoint(TRUNCATE)` 避免已删明文滞留 WAL；数据库结构升级前自动落盘 `.vN.bak` 快照。

---

## 5. 核心基准摘要（RTX 5080 实测，零篡改直出）

实测环境：Windows 11 · 24-core CPU · **NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB)** · Python 3.13.15 · PyTorch `2.11.0+cu130` · CUDA `13.0`。完整分项、消融、竞品口径说明与复现命令见 **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**（原始结果见 [`benchmarks/results.json`](benchmarks/results.json)、[`benchmarks/locomo_results.json`](benchmarks/locomo_results.json)、[`benchmarks/write_pipeline_results.json`](benchmarks/write_pipeline_results.json)）。

| 评测维度 | `L3` (纯 FTS5) | `L2` (+ Embed-0.6B) | `L0` (双 0.6B + C1) | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **显存增量 / 冷启动 (NVML)** | 0 MiB / — | +1,049.2 MiB / 2.94 s | **+2,510.3 MiB (~2.45 GiB)** / 11.19 s (重排) | 2 行裁剪 `lm_head` + 打包 SDPA：P50 **1.45×** 提速、常态峰值 **-327.7 MiB** |
| **5,000 条语料 `auto` 延迟 (P50 / P95)** | 25.60 / 26.54 ms | 42.57 / 45.93 ms | **87.17 / 109.79 ms** (P99 118.90 ms) | `budget=1200`，30 次查询实测 |
| **200 条双语合成检索 (60 正 / 60 难负)** | R@3 `66.67%` · FPR `95.0%` | R@3 `81.67%` · FPR `25.0%` | 后端 R@3 **`100.0%`** · FPR **`0.00%`**<br>全链路 `auto` R@3 **`100.0%`** (R@1 `98.33%`) · FPR **`0.00% (0/60)`** | 含真实 JS `dsh-auto-recall` 门控；被遗忘条目复活 `0` 次 |
| **官方 LoCoMo-10 v3 (Cat 1–4, 1,535 QA)** | R@3 `48.21%` · R@8 `61.50%` | R@3 `58.83%` · R@8 `69.45%` | **R@1 `57.13%` · R@3 `72.83%` · R@8 `75.83%` · EvR@8 `67.69%` · MRR `0.6459`** | 零云端 LLM 调用；严格 held-out `test8` R@8 **`76.53%`**，0 回归 > 2pp |
| **LoCoMo-10 v3 Cat 5 对抗归因 (446 QA)** | 弃权 `0.00%` | 弃权 `0.00%` | **弃权 `55.83%`** (`test8` `54.93%`) · 干扰命中@3 `12.56%` | `purpose="auto"`，平均返回 `0.650` 条 |
| **治理对抗矩阵 / 写链路验证** | 治理 30/30 · 写链路 4/4 | — | **治理 `30/30 (100%)` · 写链路 `5/5 (100%)`** | 7 轮批窗减省 **85.7%** 云端调用；硬规则 **126.4 ms** 同步落 `L_pinned` |

---

## 6. 高频故障排查与卸载清理

| 现象 | 常见原因 | 排查 / 解决方式 |
| :--- | :--- | :--- |
| 面板提示 `降级 L1/L2/L3` 或 `model_sig_mismatch` | 模型目录缺文件、哈希校验失败、显存不足触发迟滞卸重排，或替换了不同签名的 GGUF | 运行 `python scripts/doctor.py --db ... --model-root ...` 查看具体 `reason`；更换 GGUF 后需按 [`docs/MODELS.md`](docs/MODELS.md) 重建影子向量索引 |
| 启动报 `python` 找不到或 `ModuleNotFoundError` | Windows/Linux 默认解释器不同或未装到目标环境 | 在 `cordis.patch.yml` 显式配置 `pythonBin`（或 `DSH_PYTHON_BIN`），并在该解释器执行 `pip install -r requirements.txt` |
| `--download-llama` 找不到 Windows CUDA 12 包 | 上游 `llama.cpp` 最新 release 资产命名变动 | 传入 `--llama-tag <release-tag>` 锁定已知含 CUDA 12 构建的版本，或先用 `--dry-run` 预演 |
| `backup-restore.py restore` 报 `forgetEpoch` 拒绝 | 备份归档的 `forgetEpoch` 低于当前库，恢复会导致已永久遗忘记忆复活 | 优先使用更新的备份；仅在明确知情且确需回滚时传入 `--allow-forget-rollback` |
| DSH `0.4.0` 下 `dsh-continuity` 报 `instruction_mismatch` | 上游或内置压缩插件改写了默认压缩指令 | 检查 `dsh-compaction-basic` 配置（详见 [`examples/cordis.patch.example.yml`](examples/cordis.patch.example.yml)）；未匹配时将自动安全回退原生摘要 |

**卸载与清理**：
1. 从 DSH `cordis.patch.yml` 移除 `memory-panel`、`auto-recall`、`continuity` 节点并重启 DSH（进程退出时 Win64 Job Object / POSIX 进程组会自动回收全部子进程）。
2. 如需彻底删除本地数据，手动移除你配置的 `dbPath`（及同目录 `-wal`/`-shm`、`runtime/` 热层文件、`auto-recall.jsonl*`）、`continuity` 数据目录与 `modelAssetRoot` 模型目录（删除前建议先用 `backup-restore.py backup` 留存一份离线归档）。

---

## 文档导航与 Roadmap

- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — 完整 RTX 5080 评测表、合成 200 条与 LoCoMo-10 v3 全类分解、竞品口径说明及复现命令
- **[`docs/MODELS.md`](docs/MODELS.md)** — 双 0.6B 目录布局、`setup-models.py` 镜像/锁版本/缓存清理、模型签名漂移检测与非 CUDA 说明
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 系统拓扑、迁前快照、索引感知降级、跨层脱敏 trace、级联遗忘与 DSH `0.3.x / 0.4.0` 适配架构
- **[`CHANGELOG.md`](CHANGELOG.md)** — `v0.2.0` 与 `v0.1.0` 版本变更日志

**Roadmap（按需迭代，克制不画饼）**：
- **后台蓝绿影子向量重建 CLI**：在更换 embedding 模型或出现 `model_sig_mismatch` 时支持零停机双表重建与原子切换。
- **多 Profile 并发隔离压测**：覆盖多 DSH profile 共享宿主机时的锁竞争、独立模型缓存与配额边界验证。
- **写时 Grounded Facet 卡片（`window_distill` v2）**：面向隐式 Open-Domain / Multi-Hop 推理的可选写时事实卡片与原文双索引融合（严格原文逐字校对，不篡改原始记录）。

## 致谢与许可

- 为 [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) 插件生态构建，参考了社区记忆模式与实践经验。
- 内置 Apache-2.0 [`Qwen3`](https://huggingface.co/Qwen) 分词器（`plugins/dsh-auto-recall/lib/assets/tokenizer.json`），本地神经检索支持 `Qwen3-Embedding-0.6B` / `Qwen3-Reranker-0.6B`（基于 [`llama.cpp`](https://github.com/ggml-org/llama.cpp) 与 PyTorch）。
- 公开长对话评测使用 Snap Research [`LoCoMo`](https://github.com/snap-research/locomo) 数据集（按需拉取至临时缓存，本仓库不二次分发数据集）。

许可证：[MIT](LICENSE)
