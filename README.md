# 智能备考系统（Exam Agent）

[![CI](https://github.com/daydreamer-xie/exam-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/daydreamer-xie/exam-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1f6feb.svg)](docs/LangGraph架构说明.md)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](src/api/app.py)

> 把教材、历年真题与个人测评变成**可核验**的考点预测与学习计划：
> 预测必须落在教材段落上，问答必须给出引用，证据不足就明说，AI 接口可零费用降级运行。

基于多 Agent 协作的**考证智能备考系统**：把投喂的多格式文档（Word/PDF/TXT）提取、
切分、归档成**按证书类型与科目分层**的数据库，在**官方教材范围约束**下结合历年真题
推理预测次年考点，并根据用户水平测评结果生成个性化学习计划。

### 亮点速览

- **教材约束预测**：段落级预测要求模型用 `P1..Pn` 引用候选段落，回填真实 `paragraph_id`，编造不存在的段落会被直接丢弃；
- **LangGraph 状态图编排**：学习闭环（预测→测评→计划）与问答各一张状态图，显式降级路径、计划质量门禁回退、SQLite 检查点与 `interrupt/resume` 人工介入；
- **可解释的个性化**：时间分配 = 预测热度 × 掌握度缺口，阶段小时数与总预算可校验（不依赖模型"自觉"）；
- **Corrective RAG 问答**：确定性查询词覆盖率判定证据相关性，不达标先改写查询、仍不达标则明确拒答；
- **零费用可用**：所有 AI 接口支持 `use_llm=false`，未配置 Key 也能获得检索证据、统计基线预测与时间分配表；
- **工程质量**：10 个测试套件、密钥拦截 pre-commit 钩子、API 令牌鉴权 + 速率限制 + 启动守卫。

当前内置**一级建造师**（管理 / 法规 / 经济 / 机电，2021–2025 真题 1575 道、
教材分块 3393 块），并已注册二建 / 造价 / 消防的科目结构，新增证书只需加一段配置。

支持**多格式多态提取**：Word / PDF（含扫描件 OCR 与表格结构还原）/ 文本 / 图片，
并保留表格与图片内容在**入库、检索、回答**各环节的相关性。

提供 **CLI** 与 **Web 层（FastAPI + 轻量页面）** 两种用法，二者共用同一套服务与数据库。

### 已登记的证书类型

| 证书 | 科目数 | 证书 | 科目数 |
|---|---|---|---|
| 一级建造师 | 9 | 软件水平考试（软考） | 6 |
| 二级建造师 | 7 | 教师资格证 | 6 |
| 一级造价工程师 | 4 | 会计职称（初级+中级） | 5 |
| 一级注册消防工程师 | 3 | 执业医师 / 护士资格 | 5 |
| 监理工程师 | 4 | 公务员 / 事业单位 | 4 |

**新证书的数据库不需要写代码**：注册表里登记好科目后，
直接在 Web 页面的「文档入库」上传教材/真题即可建库；
科目目录会自动创建。在 [src/certificates.py](src/certificates.py) 里加一条
`Certificate(...)` 就能新增证书类型。

---

> 🔐 **安全提示**：`.env`（含 API Key）与 `data/`（教材真题、用户进度）**不入库**。
> 克隆后请 `cp .env.example .env` 并填入自己的 Key，再启用密钥拦截钩子
> `git config core.hooksPath .githooks`。详见
> [docs/安全与部署说明.md](docs/安全与部署说明.md)。

## 快速开始

```powershell
# 0) 环境（仓库不含虚拟环境与依赖，需自行创建，Python 3.12+）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 0.5) 配置密钥（.env 不入库）
Copy-Item .env.example .env    # 然后编辑 .env 填入 DEEPSEEK_API_KEY

# 1) 把旧版扁平数据迁移到「证书/科目」分层布局（默认复制，不动原文件）
.\.venv\Scripts\python.exe -m src.cli migrate

# 2) 构建检索数据：教材分块 + 真题结构化
.\.venv\Scripts\python.exe -m src.cli build --cert 一建

# 2b) 构建段落级题库数据库（教材逐段落 + 真题 + 真题→段落归因）
#     产物：data/exam_agent.db（19 MB / 一建四科约 2.9 万段）
.\.venv\Scripts\python.exe -m src.cli db build --cert 一建
.\.venv\Scripts\python.exe -m src.cli db stats

# 3) 查看结果
.\.venv\Scripts\python.exe -m src.cli layout    # 数据分层结构
.\.venv\Scripts\python.exe -m src.cli status    # 各证书/科目完备度

# 4) 入库前预检（结构 / 是否扫描件 / OCR 可用性）
.\.venv\Scripts\python.exe -m src.cli probe --dir data/yijian/management/raw/textbook

# 5) 检索教材（验证检索准确性）
.\.venv\Scripts\python.exe -m src.cli retrieve --cert 一建 --subject 管理 -q "网络计划关键线路"

# 6) 基于教材回答（带出处，依赖图表会提示结合原表/原图）
.\.venv\Scripts\python.exe -m src.cli ask --cert 一建 --subject 管理 -q "根据表1.1-1，机场项目的最低资本金比例是多少？"

# 7) 考点预测——默认精确到教材自然段，附原文与命中真题
#    （--no-llm 只用统计基线，零 API 费用；--granularity chapter 切回旧版章节级）
.\.venv\Scripts\python.exe -m src.cli predict --cert 一建 --subject 管理 --show-usage

# 8) 测评 + 计划（一键跑通）
.\.venv\Scripts\python.exe -m src.cli full --cert 一建 --subject 管理 --daily-hours 3 --days 90

# 9) 启动 Web 服务（浏览器操作：问答/检索/预测/测评/计划/入库）
.\.venv\Scripts\python.exe -m src.api.app --port 8000

# 10) LangGraph 编排层（状态图 / 检查点 / 人工介入）
#     学习闭环（预测→测评→计划），无 LLM 零费用
.\.venv\Scripts\python.exe -m src.cli graph --cert 一建 --subject 管理 --mode study --no-llm
#     学习闭环 + 命令行人工答题（interrupt 挂起，提交后 resume）
.\.venv\Scripts\python.exe -m src.cli graph --cert 一建 --subject 管理 --mode study --interactive
#     问答图（检索→相关性判定→改写/生成→校验）
.\.venv\Scripts\python.exe -m src.cli graph --cert 一建 --subject 管理 --mode qa -q "网络计划的关键线路如何确定？" --no-llm
#     查看某线程的检查点与执行历史
.\.venv\Scripts\python.exe -m src.cli graph --mode state --thread-id <thread_id>
```

### Web 服务

启动后：

| 地址 | 说明 |
|---|---|
| `http://127.0.0.1:8000/` | 轻量 Web 页面（单文件 + 原生 JS，无需 npm 构建） |
| `http://127.0.0.1:8000/docs` | 交互式 API 文档（FastAPI 自带） |
| `http://127.0.0.1:8000/openapi.json` | OpenAPI 规范 |

页面包含 8 个功能页：概览 / 教材问答 / 检索 / 考点预测 / 水平测评 /
学习计划 / **学习进度** / 文档入库。

「考点预测」页支持**粒度切换**：默认段落级（精确到教材自然段，
逐条展示原文、定位、可考要点、历年命中真题、题型构成与加权热度），
可切回章节级做快速概览；段落级还提供候选段落数与热度窗口两个参数。

> ⚠️ **必须通过服务器地址访问**，不要双击打开 `src/api/templates/index.html`。
> 以 `file://` 打开时浏览器无法解析相对地址 `/api/*`，会报
> `Failed to execute 'fetch': Failed to parse URL from /api/status`。
> 为此页面已内置**API 地址设置**：可在页面顶部填写
> `http://127.0.0.1:8000` 后点「保存并重连」，此时配合 CORS 也能正常工作。
> 但推荐直接用 `http://127.0.0.1:8000/`。
>
> 另外下拉框会标注「（需要上传资料）」，
> 表示该科目还没有建库数据——避免选了空科目后所有操作都报 409。

主要接口：

```
GET  /api/health              健康检查（含 LLM 是否就绪）
GET  /api/certificates        证书与科目清单（10 个证书）
GET  /api/status              各证书/科目数据完备度
GET  /api/db/stats            ★ 题库数据库统计（段落/表格/真题/归因覆盖率）
POST /api/retrieve            教材检索（带出处、图表类型）
POST /api/ask                 教材问答（严格限定证据，证据不足会明说）
POST /api/ask/stream          ★ 流式问答（SSE：meta / delta / done）
POST /api/predict             考点预测（章节级，教材范围内推理，附原文依据）
POST /api/predict/paragraph   ★ 段落级预测（精确到自然段，附原文+命中真题+知识点）
POST /api/evaluate/generate   生成测评题（不下发答案）
POST /api/evaluate/submit     提交评分（返回章节级薄弱点）
POST /api/plan                学习计划（可解释的时间分配）
POST /api/probe               上传并预检（是否扫描件、表格/图片数）
POST /api/ingest              上传文档归档入库，可选立即重建
POST /api/build               重建数据库并让检索缓存失效

# 用户与学习进度
GET    /api/users                     学习者列表（含完成度摘要）
POST   /api/users                     创建学习者（自动生成课程清单）
GET    /api/users/{id}                用户详情
PATCH  /api/users/{id}                更新每日时长 / 考试日期 / 昵称
DELETE /api/users/{id}                删除
POST   /api/users/{id}/switch-subject 切换目标证书/科目并重建课程清单
POST   /api/users/{id}/rebuild-lessons 按当前教材章节重建课程清单
GET    /api/users/{id}/progress       逐章进度 + 汇总（完成度/时长/连续天数）
POST   /api/users/{id}/progress       更新某章进度
POST   /api/users/{id}/progress/from-evaluation  用测评结果更新章节掌握度
GET    /api/users/{id}/events         学习事件流水（画趋势用）

# LangGraph 编排层
POST   /api/graph/study               学习闭环图（预测→测评→计划，质量门禁）
POST   /api/graph/qa                  问答图（相关性判定 + 弱相关拒答）
GET    /api/graph/runs/{thread_id}    检查点状态 / 中断 / 执行历史
```

`certificate` / `subject` 在所有接口中一致接受 id、全称或简称
（`yijian` / `一建` / `一级建造师`）。

**经济性**：所有需要大模型的接口都支持 `use_llm=false`，
零 API 费用也能拿到检索证据、统计基线预测、时间分配表。未配置 Key 时
这些接口返回 `503` 并提示可关闭 LLM，而不是直接失败。

### 流式问答（SSE）

`POST /api/ask/stream` 返回 `text/event-stream`，事件序列：

```
event: meta   -> {grounded, citations, visual_note, generated_by}   ← 立刻可见命中章节
event: delta  -> {"text": "增量文字"}                                ← 多次，逐字显示
event: done   -> {grounded, generated_by, usage?}
event: error  -> {"detail": "..."}
```

实测一次回答产生 **65 个 delta 帧**（真实 HTTP），
用户不再需要等十几秒才看到内容；`meta` 先到，命中章节与图表提示立即展示。

实现上底层是同步生成器（OpenAI SDK 的流式迭代器是同步的），
用 `iterate_in_threadpool` 包成异步生成器，既复用同步代码又不阻塞事件循环。
流式失败会降级为"证据摘要"继续推送，而不是让前端卡住。

### LangGraph 编排层（`src/graph/`）

多 Agent 协作已由 LangGraph 状态图编排，业务 Agent 保留为图节点内的薄封装。
详见 [docs/LangGraph架构说明.md](docs/LangGraph架构说明.md)。

- **学习闭环图**：`prepare → (review) → predict_paragraph →（降级）predict_chapter
  → evaluate → plan → verify →（质量不达标回退重试）→ finalize`；
  支持段落级→章节级自动降级、计划小时守恒校验、`interrupt/resume` 人工答题；
- **问答图（Corrective RAG）**：`prepare → retrieve → grade →（rewrite → retrieve）
  → generate → verify → finalize`；用确定性的查询词覆盖率判定证据相关性，
  弱相关问题明确拒答而非硬答；
- **检查点与审计**：SQLite 检查点（`data/graph/checkpoints.sqlite`，缺失依赖时
  自动退回内存），运行摘要落盘 `data/graph/runs/<thread_id>.json`；
- **接入**：CLI `graph` 子命令、`/api/graph/study`、`/api/graph/qa`、
  `/api/graph/runs/{thread_id}`；`src/main.py` 已改为委托图执行器。

```
POST /api/graph/study           学习闭环图（预测→测评→计划，带质量门禁）
POST /api/graph/qa              问答图（相关性判定 + 弱相关拒答）
GET  /api/graph/runs/{thread}   检查点状态、待处理中断与执行历史
```

测试：`tests/test_graph.py`（15 项，覆盖图结构、降级、质量门禁重试、
interrupt/resume、SQLite 跨实例恢复、问答拒答与 API 端点）。

### 用户与学习进度

- **课程清单来自教材章节目录**：把「章」当作学习单元，
  这样"进度、检索、计划"三处说的是同一套章节，不会各说各话；
- **测评 → 进度 → 计划 闭环**：测评的章节正确率写入 `progress.mastery`，
  学习计划再据此分配时间（高频且薄弱的章获得最多时间）；
- **连续学习天数**：按事件流里的日期去重统计，一天内多次学习算 1 天；
- 存储在 `data/users/<id>.json`，**原子写入**（先写临时文件再 `os.replace`），
  避免中途失败留下截断的 JSON 导致整份数据不可读。



`.env`（项目根目录）只需一行：

```
DEEPSEEK_API_KEY=sk-xxxx
```

处理扫描件时另加（见 [docs/提取与OCR说明.md](docs/提取与OCR说明.md)）：

```
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
POPPLER_PATH=D:\tools\poppler-26.02.0\Library\bin
```

---

## 目录结构

```
exam_agent/
├─ config.py                 全局配置（路径助手 / 分块与检索参数 / LLM 客户端）
├─ src/
│  ├─ certificates.py        ★ 证书类型注册表（新增证书改这里）
│  ├─ library.py             数据库构建 / 迁移 / 状态
│  ├─ llm.py                 LLM 调用层（重试 + JSON 解析 + LRU 本地缓存）
│  ├─ prompts.py             ★ 各 Agent 提示词模板（集中管理，便于调优）
│  ├─ answer.py              ★ 检索增强回答（图表相关性 + 无依据拒答）
│  ├─ cli.py                 统一命令行入口（含 serve 启动 Web）
│  ├─ api/                   ★ Web 层（FastAPI）
│  │  ├─ app.py              应用组装 + CORS + 启动入口
│  │  ├─ routes.py           核心业务路由（14 个接口）
│  │  ├─ routes_users.py     用户/进度 + SSE 流式问答
│  │  ├─ schemas.py          Pydantic 请求/响应模型
│  │  ├─ services.py         重对象缓存（检索器/各 Agent）
│  │  └─ templates/index.html 轻量 Web 页面（单文件 + 原生 JS，8 个功能页）
│  ├─ progress.py            ★ 用户与学习进度存储（原子写 JSON）
│  ├─ db/                    ★ SQLite 题库数据库
│  │  ├─ schema.py          表结构（段落/真题/归因多对多，WAL + 作用域隔离）
│  │  ├─ builder.py         教材逐段落 + 真题入库 + 段落归因（BM25 重排）
│  │  └─ repository.py      段落热度矩阵 / 上下文 / 命中真题查询
│  ├─ loaders/
│  │  ├─ docx_parser.py      ★ docx 结构化解析（段落/表格/图片 + 拆内联标注）
│  │  ├─ doc_cleaner.py      ★ 去水印 / 去乱码 / 版式噪声
│  │  ├─ ocr_loader.py       ★ 扫描件 OCR（按需触发 + 缓存 + 质量增强）
│  │  ├─ universal_loader.py 多格式加载 + 预检
│  │  ├─ exam_loader.py      ★ 真题解析（内联选项切分）
│  │  ├─ textbook_loader.py  ★ 教材结构感知分块（表格/图片不可分）
│  │  └─ rag/
│  │     ├─ retriever.py     ★ 混合检索（BM25 + 向量 + RRF + 图表加权）
│  │     └─ vector_store.py  Chroma 向量库
│  ├─ agents/
│  │  ├─ base.py             公共数据加载/落盘
│  │  ├─ predictor.py        考点预测（章节级，教材约束 + 证据链）
│  │  ├─ paragraph_predictor.py ★ 段落级预测（原文 + 命中真题 + 知识点）
│  │  ├─ evaluator.py        ★ 水平测评（章节级薄弱点）
│  │  ├─ planner.py          ★ 学习计划（时间分配 + 结构化计划）
│  │  ├─ reviewer.py         数据复核
│  │  └─ validator.py        提取质量校验
│  ├─ graph/                 ★ LangGraph 编排层
│  │  ├─ state.py            图状态定义 + reducer（StudyState / QAState）
│  │  ├─ study_graph.py      学习闭环图（降级 / 质量门禁 / interrupt）
│  │  ├─ qa_graph.py         问答图（相关性判定 / 改写 / 拒答）
│  │  ├─ checkpoint.py       检查点后端（SQLite/内存）+ 运行记录
│  │  └─ runner.py           ExamGraphRunner 统一门面
│  └─ utils/text_cleaner.py  文本归一化（保留中文标点与换行结构）
├─ tests/                    测试套件（10 个脚本：离线 7 个 + 依赖本地数据 3 个）
├─ .github/                  CI 工作流 + Issue / PR 模板
├─ docs/                     架构、数据来源、安全部署、提取与 OCR 说明
├─ LICENSE                   MIT
├─ CONTRIBUTING.md / SECURITY.md / CODE_OF_CONDUCT.md / CHANGELOG.md
└─ data/
   ├─ <证书>/<科目>/raw/{textbook,exams}/       原始文档
   └─ <证书>/<科目>/processed/{textbook,exams}/ 分块与结构化结果
```

### 数据分层（多证书的核心）

```
data/
├─ yijian/            一级建造师
│  ├─ management/     管理
│  │  ├─ raw/textbook/     一建管理教材.docx + _index.txt
│  │  ├─ raw/exams/        一建管理历年真题(_normalized).docx
│  │  ├─ processed/textbook/chunks.json
│  │  ├─ processed/exams/questions.json
│  │  └─ index/            提取报告
│  ├─ law/  economics/  mechanics/ …
├─ erjian/            二级建造师（与一建**完全隔离**，同名科目也不共用目录）
└─ zaojia/  xiaofang/
```

新增一个证书类型，只需在 [src/certificates.py](src/certificates.py) 的注册表里加一条：

```python
Certificate(id="yijian", name="一级建造师", short_name="一建",
            aliases=("一级建造师", "1建"),
            subjects=(Subject("management", "管理", ("项目管理",)), ...))
```

分层目录、文件名解析、章节体系、检索过滤会全部自动生效。

---

## 设计要点（与"准确性"直接相关）

### 1. 多态提取：内联标注拆分（影响最大的一处）

原始真题把答案内联在题干**同一段**：

```
1.题干内容（）。 A. 甲 B. 乙 C. 丙 D. 丁【答案】B【解析】因为…
```

解析器先判"答案行"、再判"题号"，因此不拆行时**该题题号永不生效**。
旧实现（以及早期版本）只靠这个顺序，导致：

| 科目 | 不拆内联标记 | 拆内联标记后 |
|---|---|---|
| 管理 | 3 题 | **500 题** |
| 法规 | 4 题 | **500 题** |
| 经济 | 12 题 | **400 题** |
| 机电 | 13 题 | **175 题** |

> 这也是 `_normalized.docx` 存在的原因（你的代码把标注拆到了独立行）。
> 现在解析器自己就能处理原始排版，**不再依赖预归一化**。

### 2. 真题解析：选项切分

源文档把选项内联在题干同一行，且全角/半角分隔符混用：

```
下列起重机中，属于桥架型起重机的是（）。A. 塔式起重机 B．半门式起重机 C．流动式起重机 D．半门座式起重机
```

旧实现用 `^([A-E])[.、．)）]` 要求选项在**行首**，永不匹配 ——
实测 1644/1657 道选择题选项为空。现改为"选项标记扫描 + 标签严格递增"：

| 科目 | 旧选项覆盖率 | 现选项覆盖率 | 现答案覆盖率 |
|---|---|---|---|
| 管理 | 0.6% | **99.4%** | 100% |
| 法规 | 0% | **100%** | 100% |
| 经济 | 2.5% | **99.8%** | 100% |
| 机电 | 0% | **100%** | 100% |

同时处理 LaTeX 选项 `A.\(\boldsymbol{O_2}\)`、`B【解析】…` 紧贴写法、
`C. +3%・D. +5%` 中点分隔，并避免把 `BIM` / `CAD` 里的字母误判为选项。

### 3. 教材分块：结构感知 + 图表完整

- 用 Word Heading 样式建立「章 → 节 → 小节」层级；
- 章标题取自**正文的"第N章"**（实测教材用的是 Body Text 而非 Heading，
  旧思路"把 Heading 3 当章"会把每章切成几十个假章）；
- 章节索引与正文做**章号约束的严格对齐**（早期宽松子串匹配曾把经济教材的
  "第1章 资金时间价值计算及应用"错误贴到法规教材上）；
- **表格与图片是不可分单元**：表格整体成块，且与前后的说明文字合并进同一块，
  这样"见表1.1-1"这类指代在检索时能与表格一起被召回；
- 剔除营销标题（"看本章精讲课做本章自测题"）与公式转写噪声。

**对齐结果**：3393 块中 95.5% 与官方目录索引一致；剩余经核对是
**源教材本身章标题写错**（法规第1章、机电第1章），已标记
`chapter_aligned=false` 并在构建时告警，而不是静默信任。

### 4. 去水印 / 去乱码

三类噪声分别处理：关键词水印（扫描全能王、关注公众号、网址）、
页码页眉（`- 12 -`、`50 第1篇 xx`）、版式导航（`续表`）、
重复页眉（位置加权的重复度检测）、乱码（替换符/私用区/符号堆叠/base64 残留）。

两个关键取舍：

- **`第N章 XXX` 绝不当作页眉删除** —— 那是真正的章标题；
- **行尾数字一律不动** —— `…35%`、`…220 万元` 是正文数据；
  只剥离**行首**与篇名绑定的页码。

清洗可审计：`🧹 清洗：共 1515 行 → 1387 行（水印/页眉 6，重复 122 …）`

### 5. OCR 与**扫描件表格还原**

先试文本层，只有"每页平均字符 < 40"才判定扫描件并 OCR ——
纯文本 PDF 从不加载 OCR 依赖。加上结果缓存（重复解析 0 成本）、
Otsu 自适应二值化、中文去空格（Tesseract 会在字间插空格，不处理会让分词被切碎）。实测能正确识别并**自动清除页眉** `50 第1篇 机电工程技术`。

**扫描件表格单独成层处理**：扫描版 PDF 没有文本层，实测 pdfplumber 在它上面
`extract_text`／`find_tables`／`lines`／`rects` **全为 0**，Tesseract 又只输出纯文本，
表格会退化成 `指标 符号 单位 抗拉强度 Rm MPa …` 这样无法区分行列的一串文字。
因此 `table_structurer.py` 用 numpy + PIL 实现了结构还原（环境无 `cv2`/`img2table`）：

1. **定位表格区域** —— 判据是"边框线彼此跨度一致"；
   并用"允许 ≤3px 缺口的连续段"区分实心表格线与文字连成的假长线
   （实测某页正文行的最长连续段达 **1201px，占页宽 73%**，与真边框无法区分）；
2. **定行列边界** —— 首选线检测；无边框表格退化为空白通道检测；
3. **装格** —— 用 Tesseract 词级坐标按**词框中心**归属。

实测效果（合成扫描件，无文本层）：

```
有边框  method=lines+cells 4x3        无边框  method=whitespace 5x3
| 指标 | 符号 | 单位 |                | 工作名称 | 持组时间 | 紧后工作 |
| 抗拉强度 | Rm | MPa |              | 场地平整 | 3天 | 基础施工 |
| 屈服强度 | ReL | MPa |             | 基础施工 | 5天 | 主体施工 |
| 断后伸长率 | A | % |               | 主体施工 | 12天 | 砌筑施工 |
```

行列归位全部正确；`持组时间` 是 OCR 固有误识（真值"持续时间"），
属于识别模型局限，结构化层无法修正。

两种模式：`cells`（默认，逐格 OCR，约 4s/页，准确）/ `words`（整页取词，
约 1s/页，快但实测会拆散文字、甚至丢行）。
详见 [docs/提取与OCR说明.md](docs/提取与OCR说明.md)。

### 6. 检索：BM25 + 向量 + RRF

旧"关键词检索"把整句当一个 token（对"网络计划的关键线路"返回整串），
再做子串判断 —— 几乎永不命中。现在：

- 中文分词优先 jieba，未安装则退化为 **bigram/trigram**（不联网、免安装）；
- 标准 BM25（k1=1.5, b=0.75），**章节标题命中加权 2.0**；
- 向量路（本地 embedding，collection 按证书+科目隔离）可选，缺失自动降级；
- **RRF 融合**两路排名，免调权重；
- 查询含"下表/下图"时对表格/图片块小幅加权；
- 按 `certificate_id` / `subject_id` / 章节过滤，避免跨证书串味。

性能实测：824 块索引构建 0.74s，单次查询 **0.3ms**。

### 7. 回答：图表相关性 + 无依据拒答

- 证据在提示词里显式标注类型（正文/表格/图片），要求按**表格行列关系**解读、
  禁止跨行混用数值；
- 依赖图形而证据不足时**明确说明需结合原图**，不猜；
- 检索不到相关内容时直接拒答，不让模型自由发挥 —— 这是考证场景最重要的约束。

实测：

> **Q**：根据表1.1-1，机场项目的最低资本金比例是多少？
> **A**：根据表1.1-1，机场项目的最低资本金比例为 **25%**。[证据1]
> 📌 该问题涉及图表/表格…请结合原图/原表核对。

> **Q**：如下图所示的双代号网络计划，关键线路是哪条？
> **A**：教材资料中未找到依据，无法判断该网络计划的关键线路。…
> 需结合原图及各项工作持续时间等参数，才能进行判断。

### 8. 预测：教材范围约束 + 可核验证据

系统提供两级粒度，`predict` 命令与 `/api/predict` 默认为**段落级**：

**段落级（默认，`src/agents/paragraph_predictor.py`）**
- 教材按**自然段**入库（`data/exam_agent.db`，一建四科约 2.9 万段），
  每段保留章/节/小节层级与段序；
- 真题经段落级 BM25 召回 + 「答案文本命中 / 小节名命中」重排，
  归因到具体段落（一建四科 **100%**，共 1575 道），
  并自动对小标题段、图题段、课后习题段降权，避免预测复述标题；
- **案例题按子问题拆开检索**：一道案例大题含 3~5 问、跨多个章节，
  逐问召回后合并候选（同段取最高分），平均归因到 6~8 个不同段落，
  而不是被一整段长 query 稀释到某一个章节；
- 热度按**题型加权**统计：案例题 2.0、多选题 1.5、单选题 1.0
  （`Config.QTYPE_WEIGHTS` 可调）。同等命中次数下，
  出过案例题/多选题的段落优先，因为其单题分值更大；
- 先按小节聚合锁定高频命题区，再下沉到区内高频段，
  统计「年份 × 段落」热度矩阵（避免单段样本过少的噪声）；
- 每条预测附带：**段落原文 quote + 教材定位 + 历年命中真题 + 可考知识点
  + 题型构成 + 加权热度**；
- 教材例题常把问题单独成段、答案在别处：问句段自动续接下一段正文，
  续不到时补一条「参考答案要点」（与 quote 分字段，保证引用可溯源）；
- 大模型只能用 `ref`（P1…Pn）引用给定段落，
  **引用不存在的段落一律丢弃**，从机制上杜绝编造出处；
- 无 API Key 时回退统计基线，仍输出段落原文与数字型关键事实。

**章节级（`--granularity chapter`，旧版）**
- 章节体系动态取自本教材，不使用写死的科目词表；
- 每道真题映射到教材章节形成「年份 × 章节」矩阵；
- 输出强制结构化 JSON，每个考点带教材原文引用。

### 9. 学习计划：可解释的时间分配

权重 = **预测热度占比 × 掌握度缺口**，因此"高频且薄弱"的章节获得最多时间。
并会**校正模型自相矛盾的数字**（实测模型给出 27+45+18=90 天却写成 270h 阶段小时，
现已统一以「每日小时 × 天数」为准），各章小时数用最大余数法保证**精确求和**。

### 10. 经济性

| 措施 | 效果 |
|---|---|
| LLM 结果本地缓存（键=模型+prompt+温度） | 重复预测 **0 次 API 调用** |
| LLM 缓存 LRU 淘汰（`LLM_CACHE_MAX_FILES`，默认 2000） | 长期运行不再无限膨胀磁盘 |
| SSE 客户端断开检测 | 用户关页即停生成，**不空跑 API** |
| BM25 索引增量追加（`extend_chunks`） | 新增章节无需重建整库 |
| OCR 结果缓存（键=路径+大小+mtime+dpi+lang） | 重复解析 **0 次 OCR** |
| OCR 按需触发 | 纯文本 PDF 完全不加载 OCR |
| 本地 embedding（CPU） | 向量检索 **零 API 费用** |
| 检索器/Agent 进程内复用 | 每个请求省 0.7–1.0s（避免重建 BM25 索引） |
| Web 层无前端构建链（单文件 + 原生 JS） | 部署只需一个 Python 进程，无 Node 依赖 |
| `--no-llm` / `use_llm=false` 全链路可用 | 无 Key 也能出结果 |

### 11. Web 层

FastAPI + Jinja2，与 CLI **共用同一套服务层**（`src/api/services.py` 暴露的
`ServiceContainer` 缓存检索器与各 Agent）。几个刻意的取舍：

- **同步路由**：底层（pdfplumber / Tesseract / OpenAI SDK）都是同步的，
  路由声明为普通 `def` 交给 FastAPI 的线程池，比在 `async` 里直接调同步代码更安全；
- **缓存键必须含 `use_llm`**：`AnswerAgent` 在构造时就决定是否有 LLM 客户端。
  若只按 (证书, 科目) 缓存，先到的 `use_llm=false` 请求会把"无 LLM 实例"
  缓存下来，之后的 `use_llm=true` 会**静默退化为 evidence-only**（实测踩到过，已修并加断言）；
- **新建库后失效缓存**：`/api/ingest`、`/api/build` 成功后会调用
  `container.invalidate()`，否则会出现"刚入库但检索还是旧数据"；
  此外 `SERVICE_CACHE_TTL`（默认 0=不按时间过期）可给重对象缓存加存活时间，
  作为"忘记 invalidate"的兜底；
- **并发安全**：同步路由跑在线程池里，因此 LLM 磁盘缓存、BM25 索引、
  `ServiceContainer` 缓存都加了锁，避免并发读写导致读到半更新状态；
- **SSE 断开检测**：`/api/ask/stream` 每帧前检查 `request.is_disconnected()`，
  客户端断开即停止生成，避免大模型继续空跑浪费 API 费用；
- **访问鉴权**：设置 `API_AUTH_TOKEN` 后，`/api/*` 与 `/docs` 均需
  `Authorization: Bearer <令牌>`；并按 IP 限速（默认 120 次/分钟）。
  监听非本机地址却未配令牌时**拒绝启动**，从源头避免额度被刷。
  详见 [docs/安全与部署说明.md](docs/安全与部署说明.md)；
- **计划接口的兜底**：全新用户往往"先看计划、再做题"，此时既无预测也无测评。
  若候选章节为空，会得到一份"请求成功但每章 0 小时"的空计划（界面不报错，很隐蔽）。
  现已退化为**按教材全部章节均匀分配**作为起点；
- **页面可配置 API 地址**：直接双击 HTML 会以 `file://` 打开，
  相对地址 `/api/*` 无法解析（用户实际遇到的就是这个）。页面顶部提供
  API 地址输入并以 localStorage 记忆，服务端同时开启 CORS
  （`file://` 的 Origin 是 `null`，因此默认放开；可用 `API_CORS_ORIGINS` 收紧）。

---

## 命令行参考

```
python -m src.cli certs                              列出已登记证书
python -m src.cli migrate [--dry-run] [--move]       迁移旧布局
python -m src.cli build --cert 一建 [--subject 管理] [--vector]
python -m src.cli db build --cert 一建 [--subject 管理] [--top-k 3]   构建段落级题库
python -m src.cli db stats                           查看题库统计
python -m src.cli layout | status                    分层结构与完备度
python -m src.cli probe <文件...> [--dir 目录] [--json]   入库前预检
python -m src.cli retrieve -q "关键词" [-k 5] [--chapter 第4章] [--vector]
python -m src.cli ask -q "问题" [-k 6] [--no-llm] [--show-usage]
python -m src.cli predict [--no-llm] [--target-year 2026] [--show-usage]
  # 默认段落级；可加 [--granularity chapter] [--window 3] [--top-n 18]
python -m src.cli evaluate [-n 10] [--auto] [--show-details]
python -m src.cli plan --daily-hours 3 --days 90 [--no-llm]
python -m src.cli full -n 10 --daily-hours 3 --days 90
python -m src.cli serve [--host 127.0.0.1] [--port 8000] [--reload]   启动 Web 服务

python -m src.api.app [--host 127.0.0.1] [--port 8000] [--reload]   启动 Web 服务（等价入口）
```

`--cert` / `--subject` 接受 id、全称或简称（`yijian` / `一建` / `一级建造师`）。

---

## 测试

```powershell
.\.venv\Scripts\python.exe tests\test_all.py               # 18 项：解析/检索/分配/证书
.\.venv\Scripts\python.exe tests\test_extraction.py        # 15 项：结构保留/去噪/OCR/分块
.\.venv\Scripts\python.exe tests\test_table_structurer.py  # 13 项：扫描件表格结构还原
.\.venv\Scripts\python.exe tests\test_graph.py             # 15 项：LangGraph 图/检查点/问答拒答
.\.venv\Scripts\python.exe tests\test_api.py               # 17 项：Web 层核心接口（需本地数据）
.\.venv\Scripts\python.exe tests\test_users.py             # 16 项：证书扩充/用户进度/SSE 流式（需本地数据）
.\.venv\Scripts\python.exe tests\test_predictor.py         #  5 项：预测（离线）
.\.venv\Scripts\python.exe tests\test_exam_loader.py       #  5 项：解析（含选项硬断言）
.\.venv\Scripts\python.exe tests\test_security.py          #  8 项：鉴权/限流/启动守卫
.\.venv\Scripts\python.exe tests\test_paragraph_db.py      # 44 项：段落题库、案例题归因、题型加权、段落级预测（需本地数据）
```

GitHub Actions（[.github/workflows/ci.yml](.github/workflows/ci.yml)）使用精简依赖
[requirements-ci.txt](requirements-ci.txt) 运行**离线 7 个套件**；仓库不包含教材/真题，
依赖私有数据的 `test_api.py`、`test_users.py`、`test_paragraph_db.py` 不在 CI 中运行。

`test_paragraph_db.py` 依赖已建库（`python -m src.cli db build --cert 一建`）；
其余测试各自构建独立测试数据，可重复运行。

`test_api.py` 与 `test_users.py` 各自构建独立数据库（`_api_test_data/`、
`_user_test_data/`），**不触碰 `data/`**，可用 `API_TEST_DATA` /
`USER_TEST_DATA` 改路径；但两者仍从 `data/<cert>/<subject>/raw/` 读取原始
资料来建库，空数据目录下只能建出 0 道题，因此需要本地有资料才能通过。

> **为什么旧测试没能发现问题**：旧的 `test_basic_parse` 把四个选项写在
> 同一行且以 `A` 开头，旧解析器只产出 1 个选项，但测试**没有断言 options**，
> 只断言题目数量与答案 —— 于是在"1537 道选择题选项全空"的情况下依然通过。
> 新测试对选项内容做硬断言，并覆盖内联选项、LaTeX 选项、空行分行的题干、
> 表格列对齐、表格成块完整性、正文数字不被误删、以及
> "LLM 接口不得静默降级为证据模式"等。

---

## 已知源数据问题（不静默修改，只标记）

| 位置 | 问题 | 处理 |
|---|---|---|
| 法规教材 | 第1章标题被写成"资金时间价值计算及应用"（经济教材的章名） | 标记 `chapter_aligned=false` |
| 机电教材 | 第1章标题被写成"施工成本管理"（应为第11章） | 标记 `chapter_aligned=false` |
| 少数选择题 | 原文只有 1 个选项（图片题/排版丢失） | 标记 `needs_review=missing_options` |
| 少数题 | 答案字母超出选项范围 | 复核时标记 `answer_out_of_range` |
| 扫描版 PDF 表格 | OCR 无法完整恢复表格行列关系 | 建议保留原 PDF 核对；可选中文字的 PDF 走结构化提取、不受影响 |

`_normalized.docx` 由你的代码从原始 docx 生成，用于把内联的
`【答案】/【解析】` 拆到独立行。新解析器已内置该拆分能力，
**原始 docx 现在也能解析出 500 道题**，因此不再依赖预归一化。
详见 [docs/数据来源说明.md](docs/数据来源说明.md)。

---

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | 必需（仅 LLM 功能） |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | |
| `MODEL_NAME` | `deepseek-chat` | |
| `EXAM_AGENT_DATA` | `./data` | 数据根目录（受限环境可指向别处） |
| `ENABLE_LLM_CACHE` | `1` | 关闭缓存设 0 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `700` / `120` | 分块参数 |
| `RETRIEVAL_TOP_K` / `RRF_K` | `8` / `60` | 检索参数 |
| `ENABLE_VECTOR_SEARCH` | `1` | 设 0 则只用 BM25 |

---

## 参与贡献

欢迎提交 Issue 与 PR：

- 开发环境、测试要求与提交规范见 [CONTRIBUTING.md](CONTRIBUTING.md)；
- 社区行为准则见 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)；
- 安全漏洞请按 [SECURITY.md](SECURITY.md) 私密报告，**不要**公开提 Issue；
- 版本变更记录见 [CHANGELOG.md](CHANGELOG.md)。

克隆后请先启用密钥拦截钩子：

```bash
git config core.hooksPath .githooks
```

## 免责声明

- 本项目是**非官方**开源学习工具，与任何考试主管部门、教材出版机构无关；
- 仓库**不包含**任何教材、真题等受版权保护的资料，使用者需自行准备合法来源的资料；
- 考点预测基于历年真题统计与教材内容推理，**不构成命题承诺**，仅供备考参考；
- 大模型生成内容可能存在错误，请以官方教材与真题答案为准；
- 使用本项目产生的任何后果由使用者自行承担。

## 许可证

[MIT License](LICENSE) © 2026 daydreamer-xie
