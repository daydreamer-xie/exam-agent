# LangGraph 编排架构说明

本文说明如何用 **LangGraph** 重构 exam_agent 的多 Agent 协作层：为什么改、
图怎么设计、状态如何流转、检查点与人工介入如何落地，以及实施中的关键技术点。

> 对应代码：`src/graph/`（`state.py` / `study_graph.py` / `qa_graph.py` /
> `checkpoint.py` / `runner.py`），测试：`tests/test_graph.py`。

---

## 1. 改造前的问题与目标

改造前，多 Agent 协作写在 `src/main.py` 的顺序调用里，业务 Agent 之间靠
"各自读盘、各自写盘"传递结果。实际落地时暴露出四类问题：

| 问题 | 具体表现 | 后果 |
|---|---|---|
| 无显式状态机 | 流程是 `if/else + 顺序调用`，分支条件散落 | 新增降级/重试路径时改动面大，容易漏 |
| 无持久化执行 | 进程中断只能从头重跑 | 预测/测评耗时白费，无法断点续跑 |
| 无人工介入机制 | 测评必须同步阻塞等输入 | CLI 与 Web 无法共用同一套流程 |
| 可观测性弱 | 只有 print，没有结构化执行轨迹 | 出问题只能翻日志猜走到哪一步 |

LangGraph 的目标模型正好对应这四点：**共享状态 + 节点 + 条件边 + 检查点 +
interrupt/resume + 流式事件**。因此本次改造保留全部业务 Agent 不动，
在其上增加一层显式的图编排层，保证：

1. 既有 CLI / REST 接口与测试全部兼容（回归 0 失败）；
2. 学习闭环（预测 → 测评 → 计划）与教材问答各一张图；
3. 支持断点续跑、人工答题挂起恢复、质量门禁回退、审计记录。

---

## 2. 总体分层

```
┌──────────────────────────────────────────────────────────────┐
│ 接入层   CLI: python -m src.cli graph ... / src/main.py        │
│          API: POST /api/graph/study | /api/graph/qa           │
│               GET  /api/graph/runs/{thread_id}                │
├──────────────────────────────────────────────────────────────┤
│ 门面层   src/graph/runner.py  ExamGraphRunner                 │
│          统一 thread_id、中断/恢复、运行记录、状态查询          │
├──────────────────────────────────────────────────────────────┤
│ 图编排层 src/graph/study_graph.py   study_graph.py(qa)        │
│          节点 = 对既有 Agent 的薄封装；条件边 = 路由策略         │
│          src/graph/state.py 状态定义 + reducer                 │
├──────────────────────────────────────────────────────────────┤
│ 检查点   src/graph/checkpoint.py  SqliteSaver / InMemorySaver  │
│          data/graph/checkpoints.sqlite + data/graph/runs/*.json│
├──────────────────────────────────────────────────────────────┤
│ 业务层   src/agents/{paragraph_predictor,predictor,evaluator, │
│          planner,reviewer}.py、src/answer.py、src/llm.py      │
└──────────────────────────────────────────────────────────────┘
```

**关键原则：业务逻辑只保留一份。** 节点里不复制预测/评分/分配算法，
而是调用既有 Agent；图只负责"什么时候调用谁、失败怎么办、结果怎么合并"。

---

## 3. 状态模型（State）

状态定义在 `src/graph/state.py`，使用 `TypedDict` + `Annotated` reducer。

### 3.1 三类字段

| 类别 | 例子 | 合并方式 | 说明 |
|---|---|---|---|
| 输入 | `certificate`、`subject`、`use_llm`、`user_profile` | 覆盖 | 调用方提供 |
| 产物 | `predictions`、`evaluation`、`plan` | 覆盖 | 节点产出，下游消费 |
| 观测 | `trace`、`stages`、`queries` | `append_list` | 跨节点累积 |
| 节点告警 | `notes` | `merge_dict`（按节点名键控） | 重跑时只覆盖自己那一项 |
| 路由 | `failed`、`error`、`quality`、`plan_retries` | 覆盖 | 条件边只读这些字段 |

### 3.2 为什么用 reducer

LangGraph 的每个节点返回"增量更新"，框架按字段的 reducer 合并进全局状态：

- `trace: Annotated[List[dict], append_list]`：每个节点追加一条轨迹，
  不需要先读旧值再拼新列表（避免并发/重试时丢记录）；
- `stages: Annotated[Dict[str, Any], merge_dict]`：每个节点写入自己的耗时摘要，
  `finalize` 时一次读全量；
- `notes` 用字典而不是列表：`plan` 重试时不会把上一轮同节点的告警再堆一遍。

### 3.3 状态可序列化约束

检查点后端会对状态做序列化（msgpack/json）。因此状态里**只放原始类型**：
`dict / list / str / int / float / bool / None`。证书对象、检索器、LLM 客户端
这类重对象不进状态：

- 需要时在节点内用 `resolve(certificate_id, subject_id)` 还原；
- 检索器按 `(证书, 科目, 是否向量)` 在 `qa_graph.py` 内做线程安全缓存。

如果图不需要跨进程恢复，也可以不传 checkpointer（无状态图），
但一旦涉及 `interrupt()` 就必须有 checkpointer。

---

## 4. 学习闭环图（study_graph）

### 4.1 拓扑

```
START → prepare ──(解析失败)──────────────────────────────→ finalize → END
           │
           ├─(run_review=True)→ review ─┐
           │                            ▼
           └──────────────────→ predict_paragraph ──(有结果)──→ evaluate
                                    │
                              (无段落库/异常)
                                    ▼
                              predict_chapter ──(有结果)──→ evaluate
                                    │
                                 (仍失败)
                                    ▼
                                 finalize

evaluate → plan → verify ──(质量不达标且未超重试上限)──→ plan
                    │
                 (通过/耗尽)
                    ▼
                 finalize → END
```

### 4.2 节点职责

| 节点 | 调用 | 产出 | 失败策略 |
|---|---|---|---|
| `prepare` | `certificates.resolve` | 规范 id/名称、清空失败标记 | 致命：直接 `finalize` |
| `review` | `ExamReviewer.run` | 问题数 / 修复数 | 非致命：记 `notes.review` 告警 |
| `predict_paragraph` | `ParagraphPredictor.predict` | 段落级预测（原文+命中真题） | 可降级：清空 `predictions` 交给条件边 |
| `predict_chapter` | `PredictorAgent.predict` | 章节级预测 | 致命：`failed=True` |
| `evaluate` | `UserEvaluator` | 评分、薄弱章节 | 非致命：跳过测评，计划按教材章节均匀分配 |
| `plan` | `StudyPlanner.create_plan` | 时间分配 + 三阶段计划 | 致命：`failed=True` |
| `verify` | 纯校验逻辑 | `quality`（检查项/问题/是否重试） | 可回退：带次数上限重试 |
| `finalize` | 纯组装 | 统一结构的 `result` | 成功/失败都产出结构一致的结果 |

### 4.3 两条显式分支

**降级分支（段落级 → 章节级）**
段落级预测依赖 `data/exam_agent.db` 的段落归因数据。数据库缺失时，
`predict_paragraph` 不抛异常，而是返回空 `predictions` 并记一条 `fallback` 轨迹，
条件边 `route_after_paragraph` 据此路由到 `predict_chapter`。
相比把降级塞进一个节点的 `try/except`，显式节点让"走了哪条路"在
`trace` 与 `stages` 里一目了然。

**质量门禁（verify → plan）**
`verify` 校验四项：

1. 预测非空；
2. 时间分配非空；
3. 计划阶段非空；
4. 阶段小时合计 ≈ `每日时长 × 天数`（容差 `max(0.5, 2%)`）。

第 4 项针对的是真实故障：LLM 曾给出"27+45+18=90 天，但阶段小时 54+135+81=270h"
的自相矛盾计划。校验不通过且 `plan_retries < max_plan_retries` 时，
`verify` 递增计数并设置 `quality.retry=True`，条件边回到 `plan`；
`plan` 节点检测到 `plan_retries > 0` 后**强制关闭大模型**，改用确定性时间分配表。
理由：LLM 输出自相矛盾时再问一次同样不可控，确定性基线才是可核验的兜底。

### 4.4 人工介入（interrupt / resume）

`interactive=True` 且未提供作答时，`evaluate` 节点调用 `interrupt(payload)`
挂起，payload 是抽好的题目（不含答案）。Runner 返回：

```json
{"status": "interrupted", "thread_id": "...", "interrupt": {"type": "evaluation_answers_required", "questions": [...]}}
```

调用方收集答案后 `runner.resume(thread_id, {"answers": [...]})`，
图从 `evaluate` 节点恢复并继续 `plan → verify → finalize`。

---

## 5. 问答图（qa_graph，Corrective RAG）

### 5.1 拓扑

```
START → prepare → retrieve → grade ──(证据达标)──────────────→ generate → verify → finalize → END
                      ▲         │                                  ▲          │
                      │         └─(不达标且可改写)→ rewrite ───────┘          │
                      └──────────────────┘                        └─(空回答重试)─┘
```

### 5.2 为什么需要 grade 节点

BM25 对**任何**查询都会返回"字面有重叠"的片段：实测"今天天气怎么样"也能命中
3 个片段，而 RRF 融合分数量级只有 0.02，没有区分度。若不做相关性判定，
"检索到即视为有依据"会把无关片段当证据交给用户。

本实现采用**确定性的查询词覆盖率**：

1. `query_terms`：中文按二元组切分（英文/数字按整词），先剔除虚词与停用词
   （如"如何/的/多少"），避免"线路如何确定"切出"路如/何确"这类跨词碎片；
2. `grade_evidence`：计算查询词在 top-3 证据中的最高覆盖率，阈值 0.5；
3. 达标 → `generate`；不达标且启用 LLM 且未超 `max_rewrites` → `rewrite`
   让模型把口语化问题改写为关键词查询，再回到 `retrieve`；
4. 不达标且无法改写（无 LLM 或改写耗尽）→ `generate` 直接输出
   `grounded=false, generated_by="low-relevance"` 的明确说明，不硬答。

实测校准：相关问题的覆盖率为 0.78–1.00，无关问题为 0.00–0.33，区分清晰。

### 5.3 回答校验

`verify` 检查：答案长度 ≥ 10、有依据时引用非空、`grounded` 与证据一致。
不通过且启用了 LLM 时回到 `generate` 以温度 0 重试一次（`answer_retries` 上限 1）。

返回结构与 `AnswerAgent.answer()` 兼容，并额外附带 `relevance`、
`verification`、`queries`、`trace`，便于解释"为什么这样答/为什么拒答"。

---

## 6. 检查点、恢复与审计

`CheckpointManager`（`src/graph/checkpoint.py`）：

| 后端 | 适用场景 | 说明 |
|---|---|---|
| `sqlite`（默认） | 生产 / 本地服务 / 跨进程恢复 | `langgraph-checkpoint-sqlite`，WAL + 内置锁；默认路径 `data/graph/checkpoints.sqlite` |
| `memory` | 测试 / 一次性运行 | `InMemorySaver`，进程退出即丢 |
| `auto` | 缺可选依赖时 | 优先 sqlite，ImportError 时自动退回 memory，不崩溃 |

每次运行还会把摘要原子写入 `data/graph/runs/<thread_id>.json`
（先写 `.tmp` 再 `os.replace`），包含：请求参数、`status`、
各节点耗时、`notes`、`quality`、`trace`、结果摘要。用途是审计与排障，
不复制完整预测/计划明细。

查询入口：

- CLI：`python -m src.cli graph --mode state --thread-id <id>`
- API：`GET /api/graph/runs/{thread_id}?kind=study`
- 代码：`runner.get_state(thread_id)` / `runner.history(thread_id)`

---

## 7. 接入方式

### CLI

```powershell
# 学习闭环（无 LLM，零费用）
python -m src.cli graph --cert 一建 --subject 管理 --mode study --no-llm

# 学习闭环 + 命令行人工作答（interrupt/resume）
python -m src.cli graph --cert 一建 --subject 管理 --mode study --interactive

# 问答图
python -m src.cli graph --cert 一建 --subject 管理 --mode qa -q "网络计划的关键线路如何确定？" --no-llm

# 查看检查点 / 历史
python -m src.cli graph --mode state --thread-id <id>
python -m src.cli graph --mode history --thread-id <id>
```

### API

```
POST /api/graph/study          学习闭环图
POST /api/graph/qa             问答图
GET  /api/graph/runs/{thread}  检查点状态 + 执行历史
```

### 依赖

```
langgraph==1.2.11
langgraph-checkpoint-sqlite==3.2.0
```

---

## 8. 关键实现要点（实施经验）

1. **`GraphInterrupt` 继承自 `Exception`，绝不能被宽泛的 `except` 吞掉。**
   最初 `evaluate` 节点把整段逻辑包在 `try/except Exception` 里，
   结果 `interrupt()` 抛出的挂起异常被当成"测评失败"降级处理，
   图带着空测评结果一路跑完，既不报错也不挂起 —— 这类 bug 极难定位。
   正确做法：`interrupt()` 调用放在 `try` 之外，或显式 re-raise
   `GraphInterrupt`。
2. **`interrupt` 恢复会从头重跑所在节点。**
   LangGraph 在执行节点前先写检查点，恢复时从该节点的起点重新执行。
   因此 interrupt 之前的代码必须确定/幂等：测评抽题固定随机种子 `eval_seed`，
   保证恢复时看到的题目与挂起时展示的题目是同一套；
   `save_result` 等副作用放在 interrupt 之后。
3. **致命错误与可降级告警要分开建模。**
   `failed/error` 是覆盖型字段，决定路由；`notes` 是按节点键控的字典。
   不要把"复核失败""测评跳过"设成 `failed=True`，否则主流程会被无谓中断。
4. **重试必须有上限，且重试策略要变化。**
   质量门禁回退到 `plan` 时不是简单重复调用，而是切换为确定性基线；
   同时 `plan_retries` 有上限，避免图在条件边之间无限循环
   （也配合 `recursion_limit=50` 兜底）。
5. **检查点后端要可降级。**
   `langgraph-checkpoint-sqlite` 是可选依赖；`auto` 模式在缺失时退回内存检查点，
   保证核心链路不被可选依赖阻塞；需要跨进程恢复时再显式要求 sqlite。
6. **状态只放可序列化数据。**
   领域对象（Certificate/Subject）只存 id，节点内按需还原；
   检索器/LLM 客户端用模块级缓存或闭包，不进入状态。
7. **节点薄封装，业务逻辑单点维护。**
   图只做编排；预测、评分、时间分配、证据格式化全部复用既有模块，
   避免同一规则出现两份实现后逐渐分叉。
8. **`thread_id` 是运行关联键。**
   新运行自动生成 uuid；中断恢复复用同一 id。学习图与问答图共用检查点库，
   调用方应避免两图使用同一个 thread_id。

---

## 9. 测试与验证

```powershell
.\.venv\Scripts\python.exe tests\test_graph.py
```

覆盖 15 项：

- 图编译与节点集合；
- 查询词抽取与证据相关性判定（含跨词碎片回归）；
- 学习闭环无 LLM 全流程、降级路径、非法证书快速失败；
- 质量门禁小时不守恒检测、计划回退重试一次并成功；
- interrupt/resume（内存）、SQLite 检查点跨实例恢复；
- 问答图：有依据作答 / 弱相关拒答 / 无教材分块报错；
- `/api/graph/*` 端点（TestClient）。

测试把运行目录、检查点、预测/计划/测评落盘目录重定向到临时目录，
不触碰工作区真实数据。

---

## 10. 后续演进方向

- **并行节点**：`predict` 与 `evaluate` 互不依赖，可并行后汇合（fan-out/fan-in）；
- **流式事件**：用 `graph.stream(..., stream_mode="updates")` 驱动 SSE，
  让前端实时看到每个节点的完成状态；
- **人工审核节点**：复核（review）自动修复前 `interrupt` 请求确认，
  适合真题答案这类高风险字段；
- **Postgres 检查点**：多实例部署时替换 SQLite 后端，实现水平扩展；
- **评测集**：为问答图与预测图建立离线评测集，量化质量门禁阈值（如覆盖率 0.5）的收益。
