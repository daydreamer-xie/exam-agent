# 更新日志（Changelog）

本文件记录项目的显著变更，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [1.0.0] - 2026-12-18

首个开源版本（仓库转为公开）。

### 新增：LangGraph 编排层

- `src/graph/`：用 LangGraph 状态图重构多 Agent 协作层，业务 Agent 保留为节点内的薄封装。
  - `state.py`：`StudyState` / `QAState` 与 reducer（`trace`、`stages`、`notes`、`queries`）。
  - `study_graph.py`：学习闭环图 `prepare → (review) → predict_paragraph →（降级）predict_chapter
    → evaluate → plan → verify →（回退重试）→ finalize`；支持段落级→章节级自动降级、
    计划质量门禁（小时守恒）与回退重试、`interrupt/resume` 人工答题。
  - `qa_graph.py`：问答图（Corrective RAG）`retrieve → grade →（rewrite → retrieve）
    → generate → verify → finalize`；基于确定性查询词覆盖率判定证据相关性，
    弱相关问题明确拒答。
  - `checkpoint.py`：SQLite / 内存检查点与运行记录 `data/graph/runs/<thread_id>.json`。
  - `runner.py`：`ExamGraphRunner` 统一门面（`run_study / resume / run_qa / get_state / history`）。
- CLI 新增 `graph` 子命令（study / qa / state / history，支持 `--interactive`）。
- API 新增 `POST /api/graph/study`、`POST /api/graph/qa`、`GET /api/graph/runs/{thread_id}`。
- `src/main.py` 主控制器改为委托 LangGraph 执行器。
- 新增 `tests/test_graph.py`（15 项）与 `docs/LangGraph架构说明.md`。

### 新增：开源社区文件

- `LICENSE`（MIT）、`CONTRIBUTING.md`、`CODE_OF_CONDUCT.md`、`SECURITY.md`、`CHANGELOG.md`；
- GitHub Issue / PR 模板与 GitHub Actions CI（离线测试，不依赖私有数据）。

### 既有能力（1.0.0 之前）

- 多证书/科目分层数据布局（一建 / 二建 / 造价 / 消防 / 监理 / 软考等 10 类证书注册表）。
- 多格式多态提取：Word / PDF（含扫描件 OCR、表格结构还原）/ 文本 / 图片；
  内联选项切分、去水印与噪声清理。
- 教材结构感知分块 + 混合检索（BM25 + 向量 + RRF + 图表加权）。
- 段落级题库数据库（SQLite）：教材逐段落、真题、段落归因，题型加权热度。
- 考点预测：段落级（教材原文 + 命中真题 + 知识点）与章节级统计基线/LLM 预测。
- 水平测评：按年份分层抽题、`question_uid` 定位、章节级薄弱点归因。
- 学习计划：预测热度 × 掌握度缺口的时间分配，结构化三阶段计划。
- 问答：严格限定证据、带引用与图表提示、证据不足拒答、SSE 流式问答。
- Web 层：FastAPI + 单文件轻量页面（8 个功能页），API 令牌鉴权、速率限制、启动守卫。
- 用户与学习进度：章节课程清单、掌握度回写、学习事件流水、连续学习天数。
