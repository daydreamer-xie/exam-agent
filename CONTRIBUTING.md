# 参与贡献（Contributing）

感谢你愿意改进 exam-agent。提交 Issue 或 PR 前请先阅读本文与
[行为准则](CODE_OF_CONDUCT.md)。

## 目录

- [红线：不要提交什么](#红线不要提交什么)
- [开发环境](#开发环境)
- [测试](#测试)
- [提交规范](#提交规范)
- [常见改动指引](#常见改动指引)
- [Pull Request 流程](#pull-request-流程)

## 红线：不要提交什么

| 禁止入库 | 原因 |
|---|---|
| `.env`、任何真实 API Key / Token | 密钥泄露；仓库启用了 pre-commit 拦截钩子 |
| `data/` 下的教材、真题、解析产物、用户进度 | 体积大且含受版权保护资料与个人数据 |
| `_api_test_data/`、`_user_test_data/` 等测试产物 | 临时数据 |
| 模型/向量缓存（`data/.cache/`、`chroma_db/`） | 体积大、可重建 |

首次克隆后请启用密钥拦截钩子：

```bash
git config core.hooksPath .githooks
```

本地开发时用 `.env.example` 复制出 `.env` 填入自己的 Key 即可，不要提交。

## 开发环境

- Python 3.12+
- 不需要 GPU；向量检索为可选能力（`--vector` 时才用本地 embedding）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # 填入 DEEPSEEK_API_KEY（仅 AI 功能需要）
```

如果只跑离线测试，可安装精简依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
```

## 测试

测试脚本均可独立运行（无需 pytest），退出码 0 表示通过：

```powershell
# 离线测试（不依赖私有数据，CI 默认跑这一组）
.\.venv\Scripts\python.exe tests\test_all.py
.\.venv\Scripts\python.exe tests\test_exam_loader.py
.\.venv\Scripts\python.exe tests\test_extraction.py
.\.venv\Scripts\python.exe tests\test_table_structurer.py
.\.venv\Scripts\python.exe tests\test_security.py
.\.venv\Scripts\python.exe tests\test_predictor.py
.\.venv\Scripts\python.exe tests\test_graph.py

# 需要本地已构建数据（data/ 或题库 DB）
.\.venv\Scripts\python.exe tests\test_paragraph_db.py
.\.venv\Scripts\python.exe tests\test_api.py
.\.venv\Scripts\python.exe tests\test_users.py
```

要求：

1. 修复 bug 时先补一个能复现问题的测试（旧代码曾因测试未断言选项内容而长期漏检）；
2. 新增功能尽量附带离线可跑的测试；依赖私有数据的测试需在无数据时**跳过**而不是失败；
3. 测试不得写入工作区 `data/`，应使用临时目录或独立 `*_test_data/`。

## 提交规范

提交信息使用中文，一句话说明"改了什么、为什么"，可加前缀：

```
新增：段落级预测支持案例题题型加权
修复：学习计划小时数取整累积偏差
优化：检索缓存按证书/科目复用
文档：补充 LangGraph 架构说明
```

一个提交只做一件事；格式化/重排等无行为变更的改动单独提交。

## 常见改动指引

| 想改什么 | 改哪里 |
|---|---|
| 新增证书类型/科目 | `src/certificates.py` 注册表 |
| 调整提示词 | `src/prompts.py`（集中管理，勿散落各模块） |
| 新增/修改业务 Agent | `src/agents/`，保持"读盘/落盘走 `Config` 路径助手" |
| 调整图节点/路由/状态 | `src/graph/`（状态字段需可序列化；`trace/stages` 用 reducer） |
| 新增接口 | `src/api/routes.py` + `src/api/schemas.py`，并补 `tests/test_api.py` |
| 检索/分块参数 | `config.py`（优先用环境变量覆盖） |
| 新增 CLI 命令 | `src/cli.py`（同步更新模块 docstring 用法示例） |

约定：

- 注释与文档使用中文，重点解释**为什么**这样设计（尤其是踩过的坑）；
- 不引入需要联网才能跑测试的依赖；
- 涉及大模型调用的新路径必须支持 `use_llm=false` 降级；
- 不改动 `data/` 下的原始资料。

## Pull Request 流程

1. Fork 仓库并从 `main` 切出分支：`git checkout -b feat/your-change`；
2. 完成修改并跑通相关测试；
3. 确认 `git status` 不包含 `.env`、`data/` 等禁止入库内容；
4. 提交 PR，按模板填写变更说明、测试方式与影响范围；
5. CI 通过且维护者 review 后合并。

## 报告问题

- Bug：使用 Issue 模板，附最小复现步骤、期望/实际行为、脱敏后的日志；
- 安全漏洞：**不要**公开提 Issue，按 [SECURITY.md](SECURITY.md) 私密报告；
- 功能建议：说明使用场景与期望效果，欢迎附设计草图。
