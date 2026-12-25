# 基准评测报告 / Reproducible Benchmarks

本文档完整汇总 `dsh-local-memory` 在同一台本地机器上的全部可复现实测数据，所有原始 JSON 产物均已随仓库锁定：

- 硬件 A/B、5k 扩展延迟、200 条双语合成检索与抗误召回消融、30 例治理矩阵：[`benchmarks/results.json`](../benchmarks/results.json)
- 官方 Snap Research LoCoMo-10 v3 全量检索与 Cat 5 对抗归因评测：[`benchmarks/locomo_results.json`](../benchmarks/locomo_results.json)
- 写链路双轨窗口、门控与实时 0.6B 向量自动合并/取代验证：[`benchmarks/write_pipeline_results.json`](../benchmarks/write_pipeline_results.json)

---

## 0. 实测硬件与软件基线 / Measured Environment

| 项目 | 实测配置 |
| :--- | :--- |
| **操作系统 / CPU** | Windows 11 (`AMD64`) · 24-core CPU |
| **GPU** | **NVIDIA GeForce RTX 5080 Laptop GPU** (`16,275.4 MiB` / 16 GiB) |
| **Python / PyTorch / CUDA** | Python `3.13.15` · PyTorch `2.11.0+cu130` · CUDA `13.0` |
| **双 0.6B 本地模型** | `Qwen3-Embedding-0.6B.gguf` (`Q8_0`，由 `llama-server` 托管) + `Qwen3-Reranker-0.6B` (`bfloat16`，由 `runtime/reranker_service.py` 托管) |

---

## 1. 硬件显存、冷启动与重排引擎 A/B / Hardware Footprint & Reranker A/B

### 1.1 双 0.6B NVML 显存占用与冷启动时间

| 阶段 | NVML 空闲显存 | 显存增量 | 冷启动耗时 |
| :--- | ---: | ---: | ---: |
| 空闲 GPU 基线 | `9,388.2 MiB` | — | — |
| + `Qwen3-Embedding-0.6B` (`llama-server` Q8_0) | `8,339.0 MiB` | **`+1,049.2 MiB`** | **`2.94 s`** (`2,938.7 ms`) |
| + `Qwen3-Reranker-0.6B` (`reranker_service.py` bf16) | `6,877.9 MiB` | **`+1,461.1 MiB`** | **`11.19 s`** (`11,189.8 ms`) |
| **双 0.6B 合计增量** | `6,877.9 MiB` | **`2,510.3 MiB` (~2.45 GiB)** | — |

> **冷启动优化说明**：通过并行预热 `embed` + `rerank`、独立 512 MiB `CUDA_CACHE_PATH`（POSIX `0o700` 与符号链接/重解析点校验）、`CUDA_MODULE_LOADING=LAZY` 以及 `2×128` 微型预热，在不修改任何模型骨干的前提下，RTX 5080 (`sm_120`) 上实现 `2.94 s` embedding 与 `11.19 s` reranker 冷启动。

### 1.2 重排引擎同机同权重 A/B（10 篇短文档/批，`max_length=384`，30 轮计时）

| 实现方式 | P50 延迟 | P95 延迟 | 常态峰值已分配显存 | 对比结论 |
| :--- | ---: | ---: | ---: | :--- |
| 原生 HF `transformers`（`AutoModelForCausalLM`，完整 151,936 行 `lm_head`，padding 批） | `59.58 ms` | `61.63 ms` | `1,502.9 MiB` | 标准 SDPA 基线 |
| **`runtime/reranker_service.py`**（2 行裁剪 `lm_head` + 块对角打包 SDPA + TF32） | **`41.06 ms`** | **`52.81 ms`** | **`1,175.2 MiB`** | **P50 提速 1.45×**，**常态峰值降低 327.7 MiB (-21.8%)** |

> **口径透明说明**：`reranker_service.py` 冷启动加载权重时会先读取一次完整检查点，随后立即将 `lm_head` 裁剪至 `[no, yes]` 2 行并释放其余 151,934 行；上表 `-327.7 MiB` 反映的是**常态推理峰值显存**（非冷加载瞬间峰值）。在 `bfloat16` + CUDA TF32 打包 SDPA 下，10 对评测样本的 `yes - no` margin 与原生 `transformers` 最大绝对偏差为 `0.25` logit 单位。

### 1.3 不同语料规模下的端到端 `auto` 召回延迟（各 30 次查询，`budget=1200`）

| 语料规模 | `L3` (纯 FTS5) P50 / P95 / P99 | `L2` (+ Embed-0.6B) P50 / P95 / P99 | `L0` (双 0.6B + C1) P50 / P95 / P99 |
| :--- | ---: | ---: | ---: |
| **1,000 条记忆** | `25.88 / 28.39 / 29.70 ms` | `35.87 / 39.86 / 43.06 ms` | **`83.14 / 95.89 / 103.44 ms`** |
| **5,000 条记忆** | `25.60 / 26.54 / 28.57 ms` | `42.57 / 45.93 / 46.44 ms` | **`87.17 / 109.79 / 118.90 ms`** |

---

## 2. 双语 200 条合成记忆检索消融与全链路抗误召回 / Synthetic 200-Memory Retrieval & Full-Stack FPR

数据集：[`benchmarks/datasets/retrieval_eval.json`](../benchmarks/datasets/retrieval_eval.json)（`dsh-local-memory-synthetic-retrieval-v2`：**200 条**中英双语日常陪伴 + 工程工作合成记忆，**60 条**跨 6 种失效模式的正例查询 + **60 条**跨 4 种陷阱的困难负例查询），全链路验证调用真实 JS 宿主门控（[`benchmarks/eval_host_fpr.mjs`](../benchmarks/eval_host_fpr.mjs) 中的 `planRecallQuery` + `gradeRecallItems`）。

### 2.1 总体消融结果

| 配置 | 60 正例 `active` R@1 / R@3 / R@6 / MRR / nDCG@5 | 60 难负例 `auto` 误召回率 (FPR) | 被遗忘条目复活 | P50 / P95 延迟 |
| :--- | :--- | :--- | ---: | :--- |
| `L3` · 纯 FTS5 后端 (`v2_safe`) | `60.00% / 66.67% / 71.67% / 0.6414 / 0.6600` | `95.00%` (`57/60`，均返 `4.533` 条) | `0` | `74.83 / 107.23 ms` (`active`)<br>`69.55 / 112.84 ms` (`auto` 负例) |
| `L2` · FTS5 + Embed-0.6B 后端 (`c1_live`) | `78.33% / 81.67% / 81.67% / 0.8000 / 0.8044` | `25.00%` (`15/60`，均返 `0.383` 条) | `0` | `46.21 / 56.52 ms` (`active`)<br>`34.33 / 40.78 ms` (`auto` 负例) |
| `L0` · 双 0.6B + C1 后端 (`c1_live`) | **`100.00% / 100.00% / 100.00% / 1.0000 / 1.0000`** | **`0.00%`** (`0/60`，均返 `0` 条) | `0` | `145.05 / 259.51 ms` (`active`)<br>`91.76 / 118.27 ms` (`auto` 负例) |
| **`L0` · 双 0.6B + 真实 JS `dsh-auto-recall` 全链路** | **`auto` 准入 `60/60 (100.0%)`，R@1 `98.33%` / R@3 `100.00%`** (`missed: 0`) | **`0.00%` (`0/60`)**<br>*(宿主规划拦截 `21/60` + 后端保形门控拒 `39/39`)* | **`0`** | `91.76 ms` *(后端 `auto` 负例 P50；JS 门控未单独计时)* |

> **方法说明**：上表中 `L3` 使用 `retrieval_profile="v2_safe"`，而 `L2`/`L0` 使用 `"c1_live"`，因此 `L3` 的 `active` P50 (`74.83 ms`) 高于 `L2` (`46.21 ms`) 且 `L3` 后端 FPR 为 `95.0%`；同时 `c1_live` 设计上限为 `min(3, top_k)`，因此合成正例中 `L2`/`L0` 的 `R@6` 等于 `R@3`。

### 2.2 60 条正例分项明细（6 种失效模式）

| 类别 (样本数) | `L3` R@1 / R@3 / MRR | `L2` R@1 / R@3 / MRR | `L0` 后端 R@1 / R@3 / MRR | `L0` 全链路 `auto` 准入 / R@1 / R@3 |
| :--- | :--- | :--- | :--- | :--- |
| 跨语种 `cross_lingual` (`12`) | `8.33% / 16.67% / 0.1458` | `66.67% / 75.00% / 0.7083` | `100.0% / 100.0% / 1.0000` | `100.0% / 91.67% / 100.0%` |
| 精确标识符 `exact_identifier` (`6`) | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 100.0%` |
| 强干扰项 `hard_distractor` (`12`) | `33.33% / 33.33% / 0.3333` | `58.33% / 58.33% / 0.5833` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 100.0%` |
| 长文捞针 `long_note_needle` (`6`) | `50.00% / 66.67% / 0.6222` | `83.33% / 100.0% / 0.9167` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 100.0%` |
| 语义改写 `semantic_paraphrase` (`16`) | `87.50% / 100.0% / 0.9375` | `81.25% / 81.25% / 0.8125` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 100.0%` |
| 取代更新 `supersession` (`8`) | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 1.0000` | `100.0% / 100.0% / 100.0%` |

### 2.3 60 条困难负例误召回明细（4 种陷阱）

| 负例类别 (样本数) | `L3` 后端 FPR | `L2` 后端 FPR | `L0` 后端 FPR | `L0` 全链路 FPR (宿主规划拦截数) |
| :--- | ---: | ---: | ---: | :--- |
| 日常闲聊 `casual_chitchat` (`15`) | `80.0%` (`12/15`) | `0.0%` (`0/15`) | `0.0%` (`0/15`) | **`0.0%` (`0/15`)** · 宿主拦截 `15` |
| 词面重叠陷阱 `lexical_overlap_trap` (`20`) | `100.0%` (`20/20`) | `50.0%` (`10/20`) | `0.0%` (`0/20`) | **`0.0%` (`0/20`)** · 宿主拦截 `0`，后端全拒 |
| 实体错配 `entity_mismatch` (`15`) | `100.0%` (`15/15`) | `20.0%` (`3/15`) | `0.0%` (`0/15`) | **`0.0%` (`0/15`)** · 宿主拦截 `0`，后端全拒 |
| 虚构/假设语境 `hypothetical_or_fiction` (`10`) | `100.0%` (`10/10`) | `20.0%` (`2/10`) | `0.0%` (`0/10`) | **`0.0%` (`0/10`)** · 宿主拦截 `6`，余下后端全拒 |

---

## 3. 公开数据集评测：官方 LoCoMo-10 v3 全类分解与竞品口径对比 / Official LoCoMo-10 v3

使用 Snap Research 公开长对话记忆基准 [`locomo10.json`](https://github.com/snap-research/locomo) 实测（[`benchmarks/run_locomo.py`](../benchmarks/run_locomo.py)）：

- **严格口径声明**：`SCHEMA_VERSION = 3`、`strict_slot_parity = true`（每个返回槽位至多计分 1 个 `primary_dia_id`，绝不重复或前移凑分）、`nltk_porter`、`pipeline = "enriched"`、单对话回归门禁 `0` 处 `> 2.0pp`。
- **数据集统计**：10 段长对话、272 个会话、5,882 条原始英文对话（含 1,226 条 BLIP 图片描述；其中 2 条原话 `"basic exercises"` / `"basic supplies"` 未作篡改，真实触发 HTTP Basic Auth 凭据守卫）、5,610 条 `turn_next` 邻接边；1,535 条带合法证据链的 Cat 1–4 问答（5 条原始数据缺/畸形证据）+ 446 条 Cat 5 对抗归因问答。
- **零云端原则**：原始对话按真实 `session_date` 解析 UTC 时间戳并启用零 DDL 双时态锚定与短回复邻接引导，**全程零云端 LLM 提纯、零云端图谱抽取、零多轮宿主规划**，代表纯本地双 0.6B 检索底座的真实能力。

### 3.1 Cat 1–4 总体消融（`n = 1,535`，`purpose="active"`，`top_k=8`，`budget=2400`）

| 配置 | R@1 | R@3 | R@6 | R@8 | EvR@3 | EvR@5 | EvR@8 | MRR | P50 / P95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L3` · 纯 FTS5 | `27.30%` | `48.21%` | `58.18%` | `61.50%` | `43.57%` | `50.50%` | `55.22%` | `0.3909` | `126.62 / 213.94 ms` |
| `L2` · Embed-0.6B 混合 | `40.07%` | `58.83%` | `66.78%` | `69.45%` | `52.75%` | `58.67%` | `62.41%` | `0.5046` | `157.29 / 239.40 ms` |
| **`L0` · 双 0.6B + C1** | **`57.13%`** | **`72.83%`** | **`75.11%`** | **`75.83%`** | **`65.06%`** | **`66.84%`** | **`67.69%`** | **`0.6459`** | **`206.21 / 369.27 ms`** |
| *`L0` 相对 `L3` 增益* | *`+29.83pp`* | *`+24.62pp`* | *`+16.93pp`* | *`+14.33pp`* | *`+21.49pp`* | *`+16.34pp`* | *`+12.47pp`* | *`+0.2550`* | — |

### 3.2 Cat 1–4 四大类别全量分解

| 类别 (样本数) | 配置 | R@1 | R@3 | R@6 | R@8 | EvR@3 | EvR@5 | EvR@8 | MRR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Multi-Hop** (`282`) | `L3` | `17.73%` | `31.91%` | `42.91%` | `50.35%` | `14.80%` | `20.18%` | `26.27%` | `0.2742` |
| | `L2` | `30.14%` | `47.16%` | `59.93%` | `65.25%` | `25.09%` | `30.75%` | `36.72%` | `0.4090` |
| | **`L0`** | **`50.71%`** | **`70.57%`** | **`76.95%`** | **`78.72%`** | **`41.10%`** | **`46.53%`** | **`48.89%`** | **`0.6109`** |
| **Temporal** (`320`) | `L3` | `29.69%` | `55.63%` | `65.94%` | `68.44%` | `52.89%` | `59.40%` | `65.49%` | `0.4379` |
| | `L2` | `50.94%` | `68.13%` | `74.38%` | `77.19%` | `64.82%` | `71.22%` | `74.66%` | `0.6046` |
| | **`L0`** | **`71.56%`** | **`80.63%`** | **`82.50%`** | **`82.50%`** | **`77.06%`** | **`78.26%`** | **`78.36%`** | **`0.7600`** |
| **Open-Domain** (`92`) | `L3` | `11.96%` | `25.00%` | `35.87%` | `41.30%` | `19.54%` | `24.86%` | `29.97%` | `0.2153` |
| | `L2` | `25.00%` | `41.30%` | `44.57%` | `46.74%` | `29.59%` | `32.26%` | `36.31%` | `0.3297` |
| | **`L0`** | **`30.43%`** | **`45.65%`** | **`51.09%`** | **`53.26%`** | **`34.42%`** | **`37.84%`** | **`39.05%`** | **`0.3810`** |
| **Single-Hop** (`841`) | `L3` | `31.27%` | `53.39%` | `62.78%` | `64.80%` | `52.30%` | `60.09%` | `63.77%` | `0.4313` |
| | `L2` | `40.90%` | `61.12%` | `68.61%` | `70.39%` | `59.97%` | `66.15%` | `69.22%` | `0.5176` |
| | **`L0`** | **`56.72%`** | **`73.60%`** | **`74.32%`** | **`74.79%`** | **`71.88%`** | **`72.47%`** | **`73.07%`** | **`0.6433`** |

> **严格留出集 `test8` 透明度**（对话 `2–9`，`n = 1,304` Cat 1–4 + `n = 375` Cat 5，核验于 commit `ec52e73`，单对话回归 `0` 处 `> 2.0pp`）：
> `L0_dual_0.6b_c1` 取得 **`R@1 = 57.13%`**、**`R@3 = 73.54%`**、**`R@6 = 75.92%`**、**`R@8 = 76.53%`**、**`EvR@8 = 67.85%`**、**`MRR = 0.6489`**（其中 Multi-Hop `R@8 = 80.75%` / `EvR@8 = 49.64%`，Open-Domain `R@8 = 54.32%` / `EvR@8 = 40.03%`）；Cat 5 对抗归因 **`auto_recall_abstention_rate = 54.93%`**（`distractor_evidence_hit_at_3 = 13.60%`，`avg_items_returned = 0.667`）。

### 3.3 Cat 5 对抗归因评测（`n = 446`，`purpose="auto"`，零类别作弊）

Cat 5 为刻意调换说话人或前提的不可回答问题，用于衡量后端在自动召回模式下主动弃权（不注入错误旧事）的能力：

| 配置 | 自动弃权率 | 干扰证据 Hit@3 | 平均返回条数 | P50 延迟 | FP 4 桶诊断 (`non_empty`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `L3` · 纯 FTS5 | `0.00%` | `11.88%` | `5.913` | `130.94 ms` | `446` (`actor_missing: 53`, `low_margin_fp: 393`) |
| `L2` · Embed-0.6B 混合 | `0.00%` | `37.22%` | `5.928` | `171.52 ms` | `446` (`actor_missing: 53`, `low_margin_fp: 393`) |
| **`L0` · 双 0.6B + C1** | **`55.83%`** *(留出 `test8` `54.93%`)* | **`12.56%`** | **`0.650`** | **`134.70 ms`** | `197` (`actor_missing: 40`, `veto_bypass_high_rr: 119`, `low_margin_fp: 18`, `non_actor_premise_swap: 20`) |

### 3.4 与外部记忆/RAG 方案的架构与评测口径对比

为坚持诚实与零虚标，下表**不拼凑未经同机复测的第三方榜单分数**，而是明确列出本套件与两类常见外部方案在架构部署与评测口径上的核心差异，并提供同口径端到端 QA 复测方式：

| 对比维度 | 传统单功能 DSH 记忆插件（纯 FTS / 向量注入） | 云端多跳记忆框架（如 Mem0 / Zep / Letta 类云端管线） | **`dsh-local-memory`（本套件）** |
| :--- | :--- | :--- | :--- |
| **部署形态与隐私边界** | 本地简单文件/SQLite，通常缺乏墓碑防复活与隐私切片 | 常依赖外部向量/图数据库或写时频繁调用云端大模型抽取实体图谱 | **单机单文件 SQLite WAL + 本地双 0.6B**（~2.45 GiB VRAM 或零 GPU `L3`），私密内容不出本机 |
| **检索与误召回治理** | 仅靠 Top-K 相似度，闲聊/词面重叠陷阱误召回高 | 侧重云端重抽取与图谱召回，端到端延迟与 API 成本较高 | **本地双路 C1 + 保形 `rr_margin` 弃权 + 宿主意图/证据门控**，合成难负例 FPR `0.00%` |
| **删除与压缩治理** | 多为软删或单表删除，旧摘要与向量易复活 | 较少直接介入宿主的流式压缩手帐与 KV-Cache 工具裁剪 | **三插件联动 `forgetEpoch` 级联擦除 + 即时 WAL 截断 + HMAC 压缩手帐 Loom + KV-Cache 空闲裁剪** |
| **LoCoMo 评测口径** | 极少提供公开基准 | 行业论文多报告“云端写时抽取 + 云端 Reader + LLM-Judge `J-score`”端到端分数 | 上文默认展示**零云端检索召回率（R@K / EvR@K / Cat 5 弃权）**；如需与论文端到端 `J-score` / Token-F1 同口径对比，可直接运行本仓库自带的 `--qa-eval`（见第 5 节） |

---

## 4. 治理对抗矩阵（30/30）与写链路验证（5/5） / Governance & Write Pipeline

### 4.1 治理对抗与反幻觉矩阵（`benchmarks/run_benchmarks.py` · `30 / 30` 通过）

| 治理类别 | 通过 / 总数 | 覆盖要点 |
| :--- | :---: | :--- |
| 取代不复活 `supersession_non_resurrection` | `5 / 5` | 查旧值命中新后继、退役旧值绝不借尸还魂 |
| 反幻觉提纯 `anti_hallucination_distill` | `5 / 5` | 拒绝否定反转、第三人称转述、悬空指代、虚构角色设定与凭据 |
| 定向永久遗忘 `permanent_erasure` | `5 / 5` | 全表 + FTS + 向量 + 归档 + 队列级联清除，仅留 SHA-256 墓碑并阻断重入 |
| 流式中断采纳安全 `stream_abort_safety` | `5 / 5` | 生成中断/报错绝不发送 `recall.confirm`，不强化半衰期 |
| 热层 CAS 与纠错不变量 `hot_layer_cas_and_invariant` | `5 / 5` | SHA-256 乐观锁、删除纠错规则需二次确认、`oplog.rollback` 精确回滚 |
| 24 小时争议隔离与冷归档 `quarantine_and_cold_archive` | `5 / 5` | 争议条目进入隔离态不参与检索、冷归档过期清扫与确认后唤醒 |
| **合计** | **`30 / 30 (100%)`** | 全部为确定性离线/本地验证用例 |

### 4.2 写链路前置治噪与实时 0.6B 合并验证（`benchmarks/run_write_pipeline.py` · `5 / 5` 通过）

| 检查项 | 实测结果 | 锁定数值明细 |
| :--- | :---: | :--- |
| 双轨快慢窗 `dual_track_windowing` | **PASS** | 7 轮普通对话合并为 1 个批量提纯任务（**减少 85.7% 云端调用**）；显式硬规则 **`126.4 ms`** 同步落盘 `L_pinned` |
| 同事务影子 FTS `shadow_same_tx_clean_fts` | **PASS** | 提交瞬间 `clean_fts` 即刻可查，零异步索引漂移 |
| 写入噪点与降级门控 `write_noise_and_demotion_gates` | **PASS** | 5 项子检全过：拒悬空指代、拒第三人称偏好、玩笑降级 `T0_1d`、临时请求降级 `T1_7d`、拒否定反转 |
| `T0` 日配额与双曲冷清扫 `t0_quota_and_cold_eviction` | **PASS** | 尝试写入 `28` 条 → 准入 `25` 条（`t0_daily_limit=25`）；`5` 条过期记忆清扫进入 `cold_archive` |
| 实时 0.6B 向量自动合并与单槽取代 `live_0.6b_vector_auto_merge_and_supersession` | **PASS** | 近重复（余弦 `0.9625`）与单槽更新（余弦 `0.9925`）均自动退役旧记录，并写入 `single_slot_conflict` 取代链（`local-0.6b-raw-v1`） |

---

## 5. 复现命令 / Reproduction Commands

> 提示：离线复现请通过 `--output` 输出到临时路径，避免覆盖仓库内锁定的 RTX 5080 基线 JSON。

```bash
# 1. CPU-only (L3) 离线复现（零 GPU）
python benchmarks/run_benchmarks.py --fts-only --output /tmp/fts-results.json
python benchmarks/run_write_pipeline.py --fts-only --output /tmp/fts-write.json
python -B benchmarks/run_locomo.py --download --fts-only --output /tmp/fts-locomo.json

# 2. 全量 GPU 双 0.6B (L0) 复现
python benchmarks/run_benchmarks.py --model-root /abs/path/to/models --output /tmp/gpu-results.json
python benchmarks/run_write_pipeline.py --model-root /abs/path/to/models --output /tmp/gpu-write.json

# 3. 因果 LoCoMo-10 v3 评测（支持冻结快照、dev2/test8/all 切分与 2.0pp 回归门禁）
python -B benchmarks/run_locomo.py --download --model-root /abs/path/to/models --pipeline enriched --split all --snapshot-save /tmp/locomo-snap --output /tmp/locomo-all.json
python -B benchmarks/run_locomo.py --model-root /abs/path/to/models --fork-from /tmp/locomo-snap --split test8 --baseline-report benchmarks/locomo_results.json --regression-pp 2.0 --output /tmp/locomo-test8.json

# 4. 可选：端到端 LoCoMo QA Reader + Pinned LLM-Judge（需 pip install -r requirements-eval.txt + API Key）
# 先零开销估算成本（无需安装 eval 依赖；本地已缓存 locomo10.json 时零联网，首次运行请附 --download）：
python -B benchmarks/run_locomo.py --split dev2 --pipeline enriched --qa-eval --dry-run-cost
# 带预算上限运行（Token-F1/EM + binary LLM-Judge J-score 与 95% Wilson CI，全量 n=1,540 Cat 1-4 与隔离 n=446 Cat 5）：
python -B benchmarks/run_locomo.py --model-root /abs/path/to/models --split all --pipeline enriched --qa-eval --max-cost-usd 5.0

# 5. 实时 GPU L0 全栈 3 插件 E2E 验证（含退出后零孤儿进程 PID 校验）
DSH_E2E_MODEL_ROOT=/abs/path/to/models npm run test:e2e
```
