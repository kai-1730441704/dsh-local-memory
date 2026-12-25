# 系统架构 / Architecture (`dsh-local-memory`)

`dsh-local-memory` 是面向 [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) 的本地优先长期记忆与上下文连续性底座，兼顾日常陪伴对话与工程工作流。套件由三个可独立或协同挂载的 Cordis 插件（`dsh-memory-panel`、`dsh-auto-recall`、`dsh-continuity`）和一个独立的 Python SQLite WAL + 双 0.6B NDJSON JSON-RPC 2.0 Worker（`runtime/sandbox_v2/worker_v2.py`）组成。

上层应用既可直接将其作为标准 DSH 记忆套件即插即用，重度一体化框架（如含私有社交/好感总线的多角色或 QQ 集成插件）也可通过 `dshMemoryWorker` / `dshAutoRecall` Cordis 服务或 stdio JSON-RPC 复用底层存储、混合检索、去重提纯、级联遗忘与压缩治理能力。

---

## 1. 总体拓扑 / High-Level Topology

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ DSH Host (Node.js / Cordis · 0.3.x & 0.4.0-alpha.1 compat)                   │
│                                                                              │
│  ┌─────────────────────────┐  ┌──────────────────────────┐  ┌──────────────┐ │
│  │ plugins/dsh-auto-recall │  │ plugins/dsh-continuity   │  │ dsh-memory-  │ │
│  │ • pre-step 意图与规划   │  │ • 压缩手帐 Loom (§ops)   │  │ panel        │ │
│  │ • dsh_memory_search     │◄─┼─• KV-Cache 空闲裁剪      │◄─┼─• Worker 托管│ │
│  │ • 流式采纳 + 脱敏 Trace │  │ • 恢复胶囊与 4h 工作折页 │  │ • HTTP + SSE │ │
│  │ • Qwen3 BPE 证据分级    │  │ • 遗忘纪元摘要遮罩       │  │ • React 面板 │ │
│  └─────────────────────────┘  └────────────┬─────────────┘  └──────┬───────┘ │
└────────────────────────────────────────────┼───────────────────────┼─────────┘
                                             │  NDJSON JSON-RPC 2.0 (stdio)
                                             ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Python Worker (runtime/sandbox_v2/worker_v2.py)                              │
│                                                                              │
│  • SQLite WAL (mem_v2.sqlite, application_id=0x44534D00, user_version=4/v5)  │
│  • 迁前自动快照 (.vN.bak) + 同事务 ShadowConnection 双 FTS5 + Float32 缓存   │
│  • 热层 Markdown (USER.md 8 KiB / MEMORY.md 17 KiB) + CAS + 精确回滚         │
│  • 写链路：7 轮双轨窗口 + 反幻觉核验 + 0.6B 向量自动合并/单槽取代            │
│  • C1 双路检索 + Phase 2B 零云端扩展 + 索引感知 retrieval_health             │
│  • 连续性 RPC：pre_compact_flush / sync_snapshot / fetch_enrichment          │
│  • 双曲遗忘衰减 + 冷归档 + 24h 争议隔离                                      │
│  • 定向级联永久擦除 + SHA-256 墓碑 + 即时 WAL TRUNCATE checkpoint            │
│  • ModelSupervisor (Win64 Job Object / POSIX PG + NVML 迟滞)                 │
└──────────────────┬───────────────────────────────────────┬───────────────────┘
                   │ Loopback HTTP + Bearer                │ Loopback HTTP + Bearer
                   ▼                                       ▼
     ┌───────────────────────────┐           ┌────────────────────────────────┐
     │ llama-server (CUDA)       │           │ reranker_service.py (PyTorch)  │
     │ Qwen3-Embedding-0.6B      │           │ Qwen3-Reranker-0.6B (bf16)     │
     │ Q8_0 GGUF · 1024-dim      │           │ 2-row lm_head + Packed SDPA    │
     └───────────────────────────┘           └────────────────────────────────┘
```

---

## 2. 核心子系统 / Core Subsystems

### 2.1 存储层、迁前自动快照、影子 FTS 与热层治理 (`migrations/`, `schema.py`, `hot.py`, `core/governance.py`)

- **单文件 SQLite WAL 存储**：强制 `PRAGMA synchronous=FULL`、`PRAGMA foreign_keys=ON`、`PRAGMA application_id=0x44534D00`、`PRAGMA user_version=4` 与 `meta.schema_version='5'`。
- **迁前自动快照（`migrations/index.py` + `_contracts/sqlite_migrations_py.py`）**：
  - `_prepare` 在可写打开文件库且检测到 `application_id == 0` 或 `user_version < target` 需要迁移时，自动注入 `db_path`。
  - `prepare_schema` 在任何物理变更开始前，先执行 `VACUUM main INTO '<db_path>.v<version>.bak'`（若已存在则自动附加 `.1`/`.2` 递增后缀）落盘一份一致性完整快照，再在单个 `BEGIN IMMEDIATE` 事务中线性回放迁移步骤，收尾校验 `foreign_key_check`、必选表/列清单与 `migration_cookie`。
- **同事务影子提交钩子（`ShadowConnection`）**：脏 FTS5 标记（`cfts_dirty`）在提交事务内部直接刷入 `clean_fts`，实现写入与全文索引零异步漂移。
- **热层 Markdown 治理（`USER.md` 8 KiB / `MEMORY.md` 17 KiB）**：所有修改经由 `hot.propose` → `hot.apply` 完成 SHA-256 乐观锁（CAS）、unified diff 预览、崩溃恢复意图（`hot_write_intents`）、移除纠错规则二次确认（`correction_requires_confirm`）与字节级 `oplog.rollback`。

### 2.2 写链路前置治噪与提纯 (`windows.py`, `cloud_schema.py`, `dynamics_engine.py`)

1. **双轨快慢窗**：普通对话暂存至 `memory_windows` 并按 7 轮批量入队提纯（`window_distill`，实测减少 **85.7%** 云端调用）；用户显式立下的硬规则绕过批窗，在 **126.4 ms** 内同步落盘 `L_pinned`。
2. **确定性反幻觉核验**：所有写入候选均通过 Pydantic 契约与 `cloud_schema.grounded` 校验，在落库前拒绝否定反转、第三人称偏好/转述、悬空指代、虚构角色扮演与凭据（`credentials.json`）；玩笑自动降级至 `T0_1d`，一次性临时请求封顶 `T1_7d`。
3. **实时 0.6B 向量去重与单槽取代（`merge_long_neighbors`）**：在写 RPC 关键路径之外，本地 `Qwen3-Embedding-0.6B` 向量同步完成后，对同主题高相似邻居（`>= 0.86`）自动执行近重复合并（`long_near_duplicate`，实测余弦 `0.9625`）与单槽冲突取代（`single_slot_conflict`，实测余弦 `0.9925`），自动退役旧 `L_long` 并写入 `supersession_links`，查旧词也能命中最新有效后继。
4. **层级配额与冷归档**：`T0_1d` 强制 `25/日` 准入配额；过期记忆清扫进入 `cold_archive` + `cold_fts`，支持限期检索并在确认命中后重新唤醒。

### 2.3 C1 双路检索、索引感知降级与跨层脱敏 Trace (`runtime/sandbox_v2/`, `plugins/dsh-auto-recall/`)

**扁平无环检索模块结构（`runtime/sandbox_v2/`）**：
- `retrieval.py`：顶层编排门面，无循环依赖。
- `retrieval_index.py`：同事务 `ShadowConnection` `clean_fts`、常驻 Float32 `ram_block`（`RAW` / `CTX`）、`inspect_index_health` 与 `embed_model_sig` 签名漂移检查。
- `retrieval_exposure.py`：可见性过滤、说话人提取与 `L2`/`L3` `degraded_admit` 降级准入规则。
- `retrieval_models.py`：环回 embedding / reranker 适配器、向量打分与进程内预热缓存。
- `retrieval_candidates.py`：多路候选召回融合、`turn_next` 短回复邻接、碎片拼接与输出塑形。
- `retrieval_expand.py`：单次 GEMM 代数 PRF（含硬冲突说话人排斥 `HARD_ACTOR_CONFLICTS`）/阻尼正交残差/1 跳扩散、双 0.6B 非对称双语 facet 投影（`D_F = raw_mat @ F_d.T`, `P_intent`）与 DF 门控单跳桥接实体 `clean_fts` 探测。
- `c1.py` / `c1_query.py` / `c1_passage.py` / `c1_select.py` / `c1_gate.py`：双路重排调度、零 I/O 意图指令路由（`strict_attr` / `partial_fact` / `clue`）、`dense_span` 与 `[Photo: ...]` 尾部保护、零 DDL 双时态锚定（`bitemporal.py`）、`16→32` Pass-2 扩展与 `HotPath` Pass-1 延迟隔离、自适应 `3→8` 子模覆盖 + Float32 MMR 选排、双机制保形 `rr_margin` 弃权与 `rr_evidence.premise_flags`、主动 `{actor, offset}` 分页与过滤零命中 `drop_filter` 提示。

**`v0.2.0` 索引感知 `retrieval_health` 降级机制（`worker_v2.py`, `retrieval_index.py`, `Toolbar.tsx`）**：
- `worker_v2.py:handle_health_status` 同时汇总 `local_models` 与 `inspect_index_health(conn, expected_model_sig=...)`，输出紧凑的只读 `retrieval_health` 载荷：
  `level`、`degraded`、`reason`、`configured`、`embed_status`、`reranker_status`、`last_level`、`last_fallback`、`last_ts`、`dirty_fts`、`vectors_ready`、`index_missing_tables`、`model_sig_mismatch`。
- 降级判定覆盖两类原因：
  1. **模型与延迟阶梯（`L0 → L1 → L2 → L3`）**：`l3_lockout`、`gpu_disabled`、模型报错/超时、`hot_path_l1`（Pass-1 EWMA `> 220 ms` 收紧预算并跳过 Pass-2）、`hot_path_l2`、`hot_path_l3`。
  2. **索引完整性与模型签名漂移**：即使本地模型已就绪，只要检测到 `index_missing_tables`（缺表）、`model_sig_mismatch`（GGUF SHA-256 与库内 `meta.embed_model_sig` 不一致）、`dirty_fts`（未刷盘脏全文）、`index_not_ready`（`clean_fts` 未就绪）或 `vectors_not_ready`（已配置模型且非 `L3` 且存在待同步向量），即刻标记 `degraded: true` 并在面板展示琥珀色 `降级 L1/L2/L3` 胶囊与 `.mem-degraded-bar` 横幅；而有意未配置模型的 CPU `L3`（`models_unconfigured`）显示平静 `就绪 (L3)`。

**跨层 `requestId`/`turnId` 脱敏 Trace 与日志轮转（`dsh-auto-recall/lib/trace.js`, `worker_v2.py`, `InjectTab.tsx`, `scripts/doctor.py`）**：
- 全链路关联：`dsh-auto-recall` 生成不透明 `requestId`（`<= 64` 字符，经凭据校验）与 `turnId`，传入 `worker_v2.py` (`recall.query`) 并在响应原样回显，同步写入 `auto-recall.jsonl` 与面板 `InjectTab`（常驻展示 `L0–L3` 徽标；调试模式下展示 `req:<8>`、降级原因与 `rejectedReasons`），支持 `scripts/doctor.py --trace-log ... --request-id <id>` 精准串查。
- 深度脱敏与轮转：`trace.js` 写入前对嵌套数组/对象键值递归执行凭据清理（包括 `password`、`api_key`、`secret`、`Bearer ...` 等分拆键值），先序列化快照再入串行队列，避免后续对象变更污染落盘记录；日志文件达到 **`5 MiB`** 时顺序轮转保留最多 **`3`** 份历史（`.1` / `.2` / `.3`），POSIX 强制 `0o600` 权限。
- 隐私隔离：`noTrace` / `privateMode` / `private_keyword` 下严格 fail-closed：内存中仅留结构化字段（`private_keyword` 跳过不附 `turnId`），**绝不触发任何磁盘写入**；且每次遗忘事件会立即清空 Worker 内的 `_last_retrieval`。

### 2.4 证据锚定式上下文压缩连续性与 KV-Cache 裁剪 (`plugins/dsh-continuity/`)

- **独立本地 SQLite WAL 存储**（`application_id = 0x44534300`，独立迁移链），私密/无痕期间延迟零写入，仅在公开边界落盘。
- **压前刷写、恢复胶囊与双模式工作折页**：监测上下文压力并调用 Worker `continuity.pre_compact_flush` / `sync_snapshot` / `fetch_enrichment`；将 `cwd`、活跃文件路径与待办隔离在 4 小时 TTL `【工作折页】` 内，仅对工程相关回合投射，避免路径噪音污染日常聊天。
- **压缩手帐 Loom（`compaction.js`, `journal.js`, `evidence.js`）**：拦截 DSH `llm/stream` 压缩流，输出受限结构化手帐（`【此刻】/【延续】/【近事】`）；每条延续项必须通过 `§ops:`（`add`/`upd`/`drop`）并与真实用户原话 HMAC 校验绑定，限 7 天保鲜期与最多 2 代延续（`↻0→↻2`），生成中途隐私或遗忘变更立即 fail-closed 撤销。
- **KV-Cache 感知空闲裁剪（`pruner.js`, `cache-audit.js`）**：评估 `> 8 KiB` 的 `tool/result` 残留，只有当未来折现读取节省超过一次性前缀缓存重填成本（`worthPruning`）时，才在空闲维护窗口执行裁剪。

### 2.5 流式采纳与定向级联永久遗忘 (`adoption.js`, `governance.js`, `forgetting.py`, `privacy.js`)

- **流式采纳确认**：`dsh-auto-recall` 在内存监听 `llm/stream`，仅当可见文本或成功工具调用（含 `'tool-calls'` / `'tool_calls'` 终态）正常完成时发送 `recall.confirm`；中断或报错的流永不强化记忆半衰期。
- **定向级联永久擦除与即时 WAL Checkpoint（`forgetting.py`）**：
  - `cascade_forget` 开启 `PRAGMA secure_delete=ON`，在事务内级联删除目标关联的 `memories`、`chunks`、三张 FTS5 索引（并执行 `'optimize'` 压缩倒排表）、向量、边、冷归档、前瞻循环与待处理任务队列（并中止在途云端分发）。
  - 仅落盘 64 位 SHA-256 墓碑（`forget_tombstones`，磁盘零明文），递增 `forgetEpoch` 并写入崩溃可重试的 `forget_cleanup:<epoch>` 标记；随后 `resume_cleanup` 清理内存向量缓存、磁盘 `.npz` 缓存、手工目录与 JSONL 镜像。
  - **收尾即时执行 `PRAGMA wal_checkpoint(TRUNCATE)`**，确保已删除明文不会残留在 `-wal` 边车日志中。
- **三插件联动撤销与匿名回执**：`dsh-memory-panel/lib/governance.js` 自动向 `dsh-auto-recall`（作废在途声明并清洗过期 `dsh_memory_search` 工具输出为 `[memory result expired]`）与 `dsh-continuity`（原子写入 `pendingForgets`/`forgetFloors`、修复工具配对 `repairToolPairing`、将旧压缩摘要遮罩为 `[早期对话摘要已因遗忘操作隐藏，请以当前对话和最新记忆库为准]`）广播 `forgetEpoch`；面板前端仅展示匿名计数回执（清理条目数、墓碑数、镜像数与 Epoch，不回显敏感正文）。

### 2.6 本地运维工具链与 `backup-restore` 防复活护栏 (`scripts/`)

- **`scripts/setup-models.py`**：双 0.6B 与 `llama-server` 一键下载/安全解压、`.cache/` 自动清理与 `manifest.sha256.json` 校验。
- **`scripts/doctor.py`**：100% 只读综合体检（环境、8 组契约镜像哈希、SQLite `?mode=ro` + WAL/FTS/向量/签名漂移/墓碑复活抽查、热层、模型资产与隐私安全的 `--tail-trace` / `--request-id` 日志检视）。
- **`scripts/backup-restore.py`**（100% 纯标准库）：
  - `backup`：通过 `sqlite3.Connection.backup()` 在线原子热备主库与连续性库 + `PRAGMA quick_check` + 热层文件打包，并将 `db_forget_epoch` 写入 `backup-manifest.json`（默认拒绝输出到仓库根目录内，除非 `--allow-in-repo`）。
  - `verify`：严格拒绝路径穿越、符号链接/硬链接/设备文件、重复或大小写碰撞成员、未登记文件、SHA-256 失配及损坏库，并校验 `db_forget_epoch` 与解压库一致。
  - `restore`：先完整 `verify`；若目标已存在需 `--force`；**`forgetEpoch` 防复活护栏**在 `archive_forget_epoch < target_forget_epoch` 时直接拒绝恢复（防止旧备份将已永久遗忘的记忆复活，仅允许显式 `--allow-forget-rollback` 覆写）；落盘前自动对现有目标库生成 `.pre-restore.<timestamp>.bak` 回滚点；原子替换后清除旧 `-wal`/`-shm`/`-journal` 边车并自动执行 `_post_restore_audit`（`governance_audit` + `inspect_index_health`）。

---

## 3. DSH `0.3.x / 0.4.0` 宿主适配层 / DSH `0.3.x / 0.4.0` Compatibility Layer

| 适配面 | DSH `0.3.0-rc.2` – `0.3.0-rc.5` | DSH `0.4.0-alpha.1` (`e018ed8b`) |
| :--- | :--- | :--- |
| **认证与 HTTP/SSE 传输** | `connection:authentication` + `webServer.register` | `createOwnerCheck` 双键兼容 `connection:authentication` 与 `connection.authentication`（支持 LIFO 释放保留旧有效绑定）；面板采用相对路径 SSE（`dsh-mem/events`） |
| **前端包与事件钩子** | 单参 `factory(require)` `client.js`；`'tool-calls'` 终态确认；`agent/pre-step` | 同步支持 `agent/request-error` + `agent/request-finish` 双监听与 `assistant/message` `event.time` 优先（回退 `timestamp`） |
| **压缩输入解析** | 标准 `<compacted-summary>` 与 `PREAMBLE` | `journal.js` 新增 `stripRecentMessages` 顺序词法剥离 `<recent-messages>`（保护说明句与摘要正文）并兼容新版 `CHECKPOINT_PREAMBLE` |
| **工具宿主与生态共存** | PTC 工具 schema 冻结兼容 | `dsh_memory_search` 与 `continuity_manage` 显式声明 `host: 'independent'`，兼容远程 SSH/exec-host；与 `@deepseek-ai/dsh-tool-session-query` 零工具名冲突可共存 |
| **配置 Schema 说明** | 完全支持 | Standard Schema `Config` 运行与配置同步完全正常；仅上游 `dsh config schema` 诊断标为 `unsupported` |

---

## 4. 适用边界 / Scope & Architectural Boundaries

- **单机个人工作区定位（1k–50k 条记忆）**：以本地 SQLite WAL 可靠性、低显存（~2.45 GiB）与零外部服务为核心目标，不面向多租户分布式云端向量集群。
- **跨平台范围**：Win64 Job Object 与 POSIX 进程组隔离均已实现；自动化 CUDA 12/13 双 0.6B 托管在 Windows 实测验证，Linux/macOS 开箱运行 CPU `L3` 并支持对接本机 POSIX `llama-server`。
- **双语启发式画像**：确定性否定、拒答、日期锚定、说话人归因与压缩手帐规则主要面向中文与中英双语日常/工程对话，并借助双 0.6B 神经检索桥接跨语种与纯英文场景。
