# 变更日志 / Changelog

本文件以诚实、精简的工程口径记录 `dsh-local-memory` 各版本的关键变更。

---

## [0.2.0] - 2026-12

### 新增 / Added
- **DSH `0.4.0-alpha.1` (`e018ed8b`) 核心运行时适配与 `0.3.0-rc.2`–`0.3.0-rc.5` 全量核验**：
  - `dsh-memory-panel` HTTP 鉴权双键兼容（`connection:authentication` + `connection.authentication`，支持 LIFO 释放）与相对路径 SSE 订阅（`dsh-mem/events`）。
  - `dsh_memory_search` 与 `continuity_manage` 工具声明 `host: 'independent'`，适配远程 SSH / exec-host 环境，且与实验性 `@deepseek-ai/dsh-tool-session-query` 零工具名冲突可共存。
  - `dsh-auto-recall` 补齐 `'tool-calls'` / `'tool_calls'` 工具流式采纳终态确认与 `assistant/message` `event.time` 优先兼容。
  - `dsh-continuity` 增加 `agent/request-error` + `agent/request-finish` 双监听，并在 `journal.js` 中新增 `<recent-messages>` 顺序词法剥离与新版 `CHECKPOINT_PREAMBLE` 识别。
- **索引感知 `retrieval_health` 与 Embedding 模型签名漂移检测**：
  - `worker_v2.py` 在 `health.status` 中联动 `inspect_index_health`，显式暴露 `dirty_fts`、`vectors_ready`、`index_missing_tables`、`model_sig_mismatch` 并在异常时驱动面板降级横幅。
  - `retrieval_index.py` 将 `Qwen3-Embedding-0.6B.gguf` 的 SHA-256 持久化写入 `meta.embed_model_sig`，支持运行时与 `doctor.py` 离线检测模型替换导致的向量空间漂移。
- **跨层脱敏 Trace 与日志自动轮转**：
  - 全链路透传不透明 `requestId` / `turnId`（`dsh-auto-recall` → `worker_v2.py` → `auto-recall.jsonl` → `InjectTab` → `doctor.py --request-id`）。
  - `auto-recall.jsonl` 新增 `5 MiB` / 最多 `3` 份顺序轮转、POSIX `0o600` 权限、嵌套对象凭据递归脱敏，以及 `noTrace` / `privateMode` 零落盘保障。
- **数据安全与防复活护栏**：
  - `migrations/index.py` + `sqlite_migrations_py.py` 物理迁移前自动通过 `VACUUM main INTO` 落盘 `.vN.bak` 一致性快照。
  - `forgetting.py` 定向级联永久删除收尾即时执行 `PRAGMA wal_checkpoint(TRUNCATE)`，面板删除改为仅返回匿名计数回执。
  - `scripts/backup-restore.py` 新增 **`forgetEpoch` 防删后复活护栏**（默认拒绝将更早 `forgetEpoch` 的归档恢复到更高 `forgetEpoch` 的目标库，需显式 `--allow-forget-rollback` 才允许覆写）、恢复前 `.pre-restore.<timestamp>.bak` 自动回滚点及恢复后 `governance_audit` + 索引核验。
- **本地运维工具链补全**：
  - `scripts/setup-models.py` 支持 `--download-all` / `--download-embed` / `--download-llama` / `--llama-tag` / `--hf-mirror`（严格 HTTPS）/ `--dry-run`、压缩包安全校验、自动清理 `.cache/`，并新增独立依赖清单 `requirements-setup.txt`。
  - `scripts/doctor.py` 覆盖 8 组跨语言契约哈希核验、SQLite `?mode=ro` 墓碑复活与索引签名漂移抽查及脱敏 trace 查看器。

### 变更与文档 / Changed & Docs
- 重写 `README.md` 为中文优先 + 顶栏 English Summary 的精简速查首页，明确“标准 DSH 记忆插件即插即用替代”与“重度一体化框架底层底座”双定位。
- 新建 `docs/BENCHMARKS.md` 承接完整 RTX 5080 实测数据、合成 200 条与 LoCoMo-10 v3 全类分解及复现命令。
- 全面更新 `docs/MODELS.md`、`docs/ARCHITECTURE.md`（中文优先 + 双语小标题）与 `examples/cordis.patch.example.yml`。

---

## [0.1.0] - 2026-12

### 初始发布与 Phase 1 / Phase 2A / Phase 2B 基线
- 发布三大解耦 Cordis 插件（`dsh-memory-panel`、`dsh-auto-recall`、`dsh-continuity`）与独立 SQLite WAL + 双 0.6B Python Worker（`runtime/sandbox_v2/worker_v2.py`）。
- 完成 `retrieval*.py` / `c1*.py` 扁平无环模块化重构，交付 2 行裁剪 `lm_head` + 块对角打包 SDPA 重排服务（`runtime/reranker_service.py`）、单次 GEMM 代数 PRF/残差/扩散、双语 facet 投影、DF 门控桥接探测、零 DDL 双时态锚定（`bitemporal.py`）、`16→32` Pass-2 扩展、双机制保形 `rr_margin` 弃权与 `{actor, offset}` 主动分页。
- 交付 7 轮双轨写窗、反幻觉写入核验、实时 0.6B 向量自动合并与单槽取代、热层 CAS 与回滚、定向级联永久遗忘、证据锚定式压缩手帐 Loom 与 KV-Cache 空闲裁剪。
- 锁定 RTX 5080 全量基准（合成 200 条全链路 FPR `0.00%` / `auto` R@3 `100.0%`、LoCoMo-10 v3 `L0` R@8 `75.83%` / Cat 5 弃权 `55.83%`、治理 30/30、写链路 5/5）及 Python / JS / 3 插件真实进程 E2E 测试套件。
