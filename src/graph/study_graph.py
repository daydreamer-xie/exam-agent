# src/graph/study_graph.py
"""
学习闭环 LangGraph 图

把原来「main.py 里一串顺序调用」的流程显式建模为有向状态图：

    START
      │
      ▼
    prepare ──(解析失败)──────────────────────────────┐
      │                                                │
      ├─(run_review=True)→ review ─┐                   │
      │                            ▼                   │
      └──────────────────→ predict_paragraph           │
                               │                       │
                    (有段落级结果)│  (无段落库/失败)      │
                               ▼        ▼              │
                            evaluate  predict_chapter  │
                               ▲        │ (仍失败)      │
                               │        └──────────────┤
                               └───────────┐           │
                                           ▼           ▼
                                          plan → verify ──(质量不达标且可重试)──┐
                                                    │                          │
                                                    │◄─────────────────────────┘
                                                    ▼
                                                 finalize → END

为什么要这样拆，而不是继续写顺序脚本：
  1. **降级路径显式化**：段落级预测依赖题库数据库，缺失时自动走章节级，
     两条路径在图上各自是独立节点，排障时一眼能看出走了哪条；
  2. **质量门禁可回退**：`verify` 校验「预测非空 / 时间分配非空 / 阶段小时守恒」，
     不通过时带次数上限回到 `plan` 重试（重试时强制走确定性基线），
     而不是把一份自相矛盾的计划交给用户；
  3. **人工介入**：`interactive=True` 时 `evaluate` 节点用 `interrupt()` 挂起，
     把测评题交给用户，提交答案后从挂起点恢复（依赖 checkpointer）；
  4. **可观测**：每个节点写入 `stages`（耗时/摘要）与 `trace`（执行轨迹），
     随结果一起返回，便于审计与前端展示。

节点只做「薄封装」：真正的业务逻辑仍在 `src/agents/*`，
避免把已验证的检索/统计/提示词逻辑复制一份造成双份维护。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents.evaluator import UserEvaluator
from src.agents.paragraph_predictor import ParagraphPredictor
from src.agents.planner import StudyPlanner
from src.agents.predictor import PredictorAgent
from src.agents.reviewer import ExamReviewer
from src.certificates import Certificate, Subject, resolve
from src.graph.state import StudyState, trace_entry


# ----------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------
def _stage(t0: float, status: str = "ok", **extra: Any) -> Dict[str, Any]:
    """节点执行摘要：统一带耗时，便于定位慢节点"""
    info: Dict[str, Any] = {
        "status": status,
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    info.update(extra)
    return info


def _entities(state: StudyState) -> tuple[Certificate, Subject]:
    """从状态里的规范 id 还原领域对象（状态里只存 id，不存对象以保证可序列化）"""
    cert, subj = resolve(state["certificate_id"], state["subject_id"])
    return cert, subj


def _prediction_count(prediction: Optional[Dict[str, Any]]) -> int:
    if not isinstance(prediction, dict):
        return 0
    preds = prediction.get("predictions")
    return len(preds) if isinstance(preds, list) else 0


def _normalize_answers(resumed: Any, test: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    规范化人工提交的答案。

    支持三种形态，降低调用方（CLI / Web / 脚本）的接入成本：
      - [{"question_uid": ..., "user_answer": "A"}, ...]
      - {"answers": [...]}
      - ["A", "B", ...]（按抽题顺序对齐）
    """
    if isinstance(resumed, dict):
        resumed = resumed.get("answers") or []
    if not isinstance(resumed, list):
        return []

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(resumed):
        uid = test[i]["_uid"] if i < len(test) else None
        if isinstance(item, dict):
            uid = item.get("question_uid") or item.get("uid") or uid
            answer = item.get("user_answer", item.get("answer", ""))
        else:
            answer = item
        if uid:
            out.append({"question_uid": uid, "user_answer": str(answer or "").strip().upper()})
    return out


# ----------------------------------------------------------------------
# 节点实现
# ----------------------------------------------------------------------
def node_prepare(state: StudyState) -> Dict[str, Any]:
    """解析证书/科目并初始化路由字段；解析失败直接收口"""
    t0 = time.perf_counter()
    cert_token = state.get("certificate") or ""
    subject_token = state.get("subject") or ""
    try:
        cert, subj = resolve(cert_token, subject_token)
    except ValueError as exc:
        msg = f"证书/科目解析失败：{exc}"
        return {
            "failed": True,
            "error": msg,
            "stages": {"prepare": _stage(t0, "failed", error=msg)},
            "trace": [trace_entry("prepare", "failed", error=msg)],
        }

    return {
        "certificate_id": cert.id,
        "subject_id": subj.id,
        "certificate_name": cert.name,
        "subject_name": subj.name,
        "failed": False,
        "error": "",
        "stages": {
            "prepare": _stage(t0, "ok", certificate=cert.name, subject=subj.name)
        },
        "trace": [trace_entry("prepare", "ok", certificate=cert.id, subject=subj.id)],
    }


def node_review(state: StudyState) -> Dict[str, Any]:
    """真题复核（可选）：LLM 补解析等。失败不阻断主流程，只记录告警。"""
    t0 = time.perf_counter()
    cert, subj = _entities(state)
    try:
        reviewer = ExamReviewer(cert, subj, use_llm=bool(state.get("use_llm", True)))
        data = reviewer.run()
        summary = {
            "questions": len(data),
            "issues": len(reviewer.issues),
            "fixed": reviewer.fixed_count,
        }
        return {
            "review": summary,
            "stages": {"review": _stage(t0, "ok", **summary)},
            "trace": [trace_entry("review", "ok", issues=summary["issues"])],
        }
    except Exception as exc:  # noqa: BLE001
        # 复核是增强步骤，不是正确性前提：失败降级为告警
        msg = f"复核失败，已跳过：{exc}"
        return {
            "review": {"error": str(exc)},
            "notes": {"review": msg},
            "stages": {"review": _stage(t0, "failed", error=str(exc))},
            "trace": [trace_entry("review", "failed", error=str(exc))],
        }


def node_predict_paragraph(state: StudyState) -> Dict[str, Any]:
    """段落级考点预测（首选路径，依赖题库数据库）"""
    t0 = time.perf_counter()
    cert, subj = _entities(state)
    use_llm = bool(state.get("use_llm", True))
    try:
        agent = ParagraphPredictor(use_llm=use_llm)
        result = agent.predict(
            cert,
            subj,
            target_year=state.get("target_year"),
            window=int(state.get("window") or 3),
            top_n=int(state.get("top_n") or 18),
        )
        if "error" in result:
            msg = str(result["error"])
            return {
                "predictions": {},
                "notes": {"predict_paragraph": msg},
                "stages": {"predict_paragraph": _stage(t0, "fallback", error=msg)},
                "trace": [trace_entry("predict_paragraph", "fallback", error=msg)],
            }
        agent.save(result)
        count = _prediction_count(result)
        return {
            "predictions": result,
            "stages": {
                "predict_paragraph": _stage(
                    t0, "ok", granularity="paragraph", predictions=count,
                    generated_by=result.get("generated_by", ""),
                )
            },
            "trace": [
                trace_entry(
                    "predict_paragraph", "ok", granularity="paragraph",
                    predictions=count, generated_by=result.get("generated_by", ""),
                )
            ],
        }
    except Exception as exc:  # noqa: BLE001
        msg = f"段落级预测异常：{exc}"
        return {
            "predictions": {},
            "notes": {"predict_paragraph": msg},
            "stages": {"predict_paragraph": _stage(t0, "fallback", error=str(exc))},
            "trace": [trace_entry("predict_paragraph", "fallback", error=str(exc))],
        }


def node_predict_chapter(state: StudyState) -> Dict[str, Any]:
    """章节级预测（降级路径，不依赖题库数据库）"""
    t0 = time.perf_counter()
    cert, subj = _entities(state)
    use_llm = bool(state.get("use_llm", True))
    try:
        agent = PredictorAgent(use_llm=use_llm)
        result = agent.predict(cert, subj, target_year=state.get("target_year"))
        if "error" in result:
            msg = str(result["error"])
            return {
                "failed": True,
                "error": msg,
                "predictions": {},
                "stages": {"predict_chapter": _stage(t0, "failed", error=msg)},
                "trace": [trace_entry("predict_chapter", "failed", error=msg)],
            }
        agent.save_prediction(result)
        count = _prediction_count(result)
        return {
            "predictions": result,
            "failed": False,
            "notes": {
                "predict": "段落级预测不可用，已降级为章节级预测（粒度较粗，建议先构建题库数据库）"
            },
            "stages": {
                "predict_chapter": _stage(
                    t0, "ok", granularity="chapter", predictions=count,
                    generated_by=result.get("generated_by", ""),
                )
            },
            "trace": [
                trace_entry(
                    "predict_chapter", "ok", granularity="chapter",
                    predictions=count, generated_by=result.get("generated_by", ""),
                )
            ],
        }
    except Exception as exc:  # noqa: BLE001
        msg = f"章节级预测异常：{exc}"
        return {
            "failed": True,
            "error": msg,
            "predictions": {},
            "stages": {"predict_chapter": _stage(t0, "failed", error=str(exc))},
            "trace": [trace_entry("predict_chapter", "failed", error=str(exc))],
        }


def node_evaluate(state: StudyState) -> Dict[str, Any]:
    """
    水平测评：抽题 →（可选人工作答）→ 评分 → 落盘。

    三种作答来源，优先级从高到低：
      1. 调用方在 state["answers"] 中传入；
      2. `interactive=True`：`interrupt()` 挂起等待人工提交，恢复后继续；
      3. `auto_evaluate=True`：确定性模拟作答（一半正确），用于无头跑通全流程。

    ⚠️ 实现要点：`interrupt()` 必须在 `try/except Exception` **之外**调用。
       LangGraph 用 `GraphInterrupt` 异常实现挂起，而它继承自 Exception；
       如果被宽泛的 except 捕获并"降级处理"，挂起会被静默吞掉，
       图会带着空测评结果继续往下跑 —— 这是极难排查的坑。
    """
    t0 = time.perf_counter()
    cert, subj = _entities(state)
    answers = list(state.get("answers") or [])
    interactive = bool(state.get("interactive"))
    auto = bool(state.get("auto_evaluate", True))

    if not answers and not interactive and not auto:
        return {
            "evaluation": {},
            "stages": {"evaluate": _stage(t0, "skipped")},
            "trace": [trace_entry("evaluate", "skipped", reason="未提供作答且关闭自动测评")],
        }

    # ---------- 阶段 1：抽题（可失败，失败则跳过测评） ----------
    try:
        # 固定种子：interrupt 恢复时节点会从头重跑，抽题必须与挂起时完全一致
        seed = int(state.get("eval_seed", 42))
        num = int(state.get("eval_num") or 5)
        evaluator = UserEvaluator(cert, subj, seed=seed)
        test = evaluator.generate_test(num)
    except Exception as exc:  # noqa: BLE001
        msg = f"测评抽题失败，已跳过：{exc}"
        return {
            "evaluation": {},
            "notes": {"evaluate": msg},
            "stages": {"evaluate": _stage(t0, "failed", error=str(exc))},
            "trace": [trace_entry("evaluate", "failed", error=str(exc))],
        }

    if not test:
        msg = "没有可用于测评的选择题（缺选项或答案）"
        return {
            "evaluation": {},
            "notes": {"evaluate": f"测评已跳过：{msg}"},
            "stages": {"evaluate": _stage(t0, "skipped", reason=msg)},
            "trace": [trace_entry("evaluate", "skipped", reason=msg)],
        }

    # ---------- 阶段 2：人工作答（挂起 / 恢复） ----------
    mode = "provided"
    if not answers and interactive:
        payload = [
            {
                "question_uid": q["_uid"],
                "index": q.get("index"),
                "year": q.get("year"),
                "type": q.get("type"),
                "content": q.get("content", ""),
                "options": q.get("options", []),
            }
            for q in test
        ]
        resumed = interrupt(
            {
                "type": "evaluation_answers_required",
                "questions": payload,
                "total": len(payload),
            }
        )
        answers = _normalize_answers(resumed, test)
        mode = "human"

    if not answers and auto:
        answers = [
            {
                "question_uid": q["_uid"],
                "user_answer": q["answer"] if i % 2 == 0 else "X",
            }
            for i, q in enumerate(test)
        ]
        mode = "auto"

    # ---------- 阶段 3：评分与落盘（可失败，失败不阻断计划） ----------
    try:
        result = evaluator.evaluate(answers)
        if not result.get("total_questions"):
            msg = "没有任何答案匹配到题目"
            return {
                "evaluation": {},
                "notes": {"evaluate": f"测评已跳过：{msg}"},
                "stages": {"evaluate": _stage(t0, "skipped", reason=msg)},
                "trace": [trace_entry("evaluate", "skipped", reason=msg)],
            }

        evaluator.save_result(result)
        result["_answer_mode"] = mode
        return {
            "evaluation": result,
            "stages": {
                "evaluate": _stage(
                    t0, "ok", score=result["score"], level=result["level"],
                    total=result["total_questions"], mode=mode,
                )
            },
            "trace": [
                trace_entry(
                    "evaluate", "ok", score=result["score"], level=result["level"],
                    mode=mode,
                )
            ],
        }
    except Exception as exc:  # noqa: BLE001
        # 测评失败不阻断计划：planner 在无测评时会按教材章节均匀分配
        msg = f"测评失败，已跳过：{exc}"
        return {
            "evaluation": {},
            "notes": {"evaluate": msg},
            "stages": {"evaluate": _stage(t0, "failed", error=str(exc))},
            "trace": [trace_entry("evaluate", "failed", error=str(exc))],
        }


def node_plan(state: StudyState) -> Dict[str, Any]:
    """
    学习计划：预测热度 × 掌握度缺口 → 时间分配 → 可执行计划。

    重试策略：`verify` 判定计划不达标并回退时，`plan_retries > 0`，
    此时强制关闭大模型，改用确定性时间分配表。
    理由：LLM 输出自相矛盾时再问一次同样不可控，确定性基线才是可核验的兜底。
    """
    t0 = time.perf_counter()
    cert, subj = _entities(state)
    retries = int(state.get("plan_retries") or 0)
    use_llm = bool(state.get("use_llm", True)) and retries == 0
    try:
        planner = StudyPlanner(use_llm=use_llm)
        result = planner.create_plan(
            cert,
            subj,
            user_profile=dict(state.get("user_profile") or {}),
            prediction=state.get("predictions") or None,
            evaluation=state.get("evaluation") or None,
        )
        if result.get("error"):
            msg = str(result["error"])
            return {
                "plan": {},
                "failed": True,
                "error": msg,
                "stages": {"plan": _stage(t0, "failed", error=msg)},
                "trace": [trace_entry("plan", "failed", error=msg)],
            }
        planner.save_plan(result)
        return {
            "plan": result,
            "failed": False,
            "stages": {
                "plan": _stage(
                    t0, "ok", generated_by=result.get("generated_by", ""),
                    retries=retries, use_llm=use_llm,
                    allocation=len(result.get("allocation") or []),
                )
            },
            "trace": [
                trace_entry(
                    "plan", "ok", generated_by=result.get("generated_by", ""),
                    retries=retries,
                )
            ],
        }
    except Exception as exc:  # noqa: BLE001
        msg = f"学习计划生成异常：{exc}"
        return {
            "plan": {},
            "failed": True,
            "error": msg,
            "stages": {"plan": _stage(t0, "failed", error=str(exc))},
            "trace": [trace_entry("plan", "failed", error=str(exc))],
        }


def node_verify(state: StudyState) -> Dict[str, Any]:
    """
    质量门禁：校验产物内部一致性，决定是否回退重试。

    当前校验项：
      - 预测非空；
      - 时间分配非空；
      - 计划阶段非空；
      - 阶段小时合计 ≈ 每日时长 × 天数（防止出现"天数 90 天但小时数对不上"的计划）。
    """
    t0 = time.perf_counter()
    issues: List[str] = []
    checks: Dict[str, Any] = {}

    prediction = state.get("predictions") or {}
    preds = prediction.get("predictions") if isinstance(prediction, dict) else None
    checks["predictions_non_empty"] = bool(preds)
    if not preds:
        issues.append("预测结果为空")

    plan = state.get("plan") or {}
    allocation = plan.get("allocation") or []
    phases = (plan.get("plan") or {}).get("phases") or []
    checks["allocation_non_empty"] = bool(allocation)
    checks["phases_non_empty"] = bool(phases)
    if not allocation:
        issues.append("时间分配为空")
    if not phases:
        issues.append("计划阶段为空")

    total_hours = float(plan.get("total_hours") or 0)
    sum_hours = round(sum(float(p.get("hours") or 0) for p in phases), 1)
    tolerance = max(0.5, round(total_hours * 0.02, 2))
    checks["hours_conserved"] = bool(phases) and abs(sum_hours - total_hours) <= tolerance
    checks["hours"] = {
        "expected": round(total_hours, 1),
        "actual": sum_hours,
        "tolerance": tolerance,
    }
    if phases and not checks["hours_conserved"]:
        issues.append(
            f"阶段小时合计 {sum_hours}h 与总预算 {total_hours}h 不一致（容差 {tolerance}h）"
        )

    plan_issues = (
        not checks["allocation_non_empty"]
        or not checks["phases_non_empty"]
        or not checks["hours_conserved"]
    )
    retries = int(state.get("plan_retries") or 0)
    max_retries = int(state.get("max_plan_retries") or 0)
    retry = plan_issues and retries < max_retries

    ok = all(
        checks[k]
        for k in (
            "predictions_non_empty",
            "allocation_non_empty",
            "phases_non_empty",
            "hours_conserved",
        )
    )
    quality: Dict[str, Any] = {
        "ok": ok,
        "checks": checks,
        "issues": issues,
        "retry": retry,
    }

    update: Dict[str, Any] = {
        "quality": quality,
        "stages": {"verify": _stage(t0, "ok" if ok else "warn", ok=ok, issues=len(issues))},
        "trace": [trace_entry("verify", "ok" if ok else "warn", ok=ok, retry=retry)],
    }
    if retry:
        # 在 verify 里递增重试计数：plan 节点据此切换为确定性基线
        update["plan_retries"] = retries + 1
        update["trace"] = [
            trace_entry("verify", "warn", ok=ok, retry=True, attempt=retries + 1)
        ]
    elif not ok:
        update["notes"] = {"verify": "；".join(issues)}
    return update


def node_finalize(state: StudyState) -> Dict[str, Any]:
    """收口：组装最终结果（无论成功或失败都产出结构一致的结果对象）"""
    t0 = time.perf_counter()
    failed = bool(state.get("failed"))
    stages = dict(state.get("stages") or {})
    finalize_stage = _stage(t0, "failed" if failed else "ok")
    stages["finalize"] = finalize_stage

    prediction = state.get("predictions") or {}
    result: Dict[str, Any] = {
        "certificate_id": state.get("certificate_id", ""),
        "subject_id": state.get("subject_id", ""),
        "certificate": state.get("certificate_name", ""),
        "subject": state.get("subject_name", ""),
        "target_year": prediction.get("target_year") or state.get("target_year"),
        "predictions": prediction,
        "evaluation": state.get("evaluation") or {},
        "plan": state.get("plan") or {},
        "review": state.get("review") or {},
        "quality": state.get("quality") or {},
        "notes": state.get("notes") or {},
        "stages": stages,
        "trace": (state.get("trace") or []) + [trace_entry("finalize", "failed" if failed else "ok")],
        "generated_by": "langgraph",
        "engine": "langgraph",
    }
    if failed:
        result["error"] = state.get("error") or "未知错误"

    return {
        "result": result,
        "stages": {"finalize": finalize_stage},
        "trace": [trace_entry("finalize", "failed" if failed else "ok")],
    }


# ----------------------------------------------------------------------
# 条件边（路由函数只读状态、返回目标节点名，不做副作用）
# ----------------------------------------------------------------------
def route_after_prepare(state: StudyState) -> str:
    if state.get("failed"):
        return "finalize"
    if state.get("run_review"):
        return "review"
    return "predict_paragraph"


def route_after_paragraph(state: StudyState) -> str:
    return "evaluate" if _prediction_count(state.get("predictions")) else "predict_chapter"


def route_after_chapter(state: StudyState) -> str:
    if state.get("failed"):
        return "finalize"
    return "evaluate" if _prediction_count(state.get("predictions")) else "finalize"


def route_after_verify(state: StudyState) -> str:
    quality = state.get("quality") or {}
    return "plan" if quality.get("retry") else "finalize"


# ----------------------------------------------------------------------
# 构图
# ----------------------------------------------------------------------
def build_study_graph(checkpointer: Any = None):
    """
    编译学习闭环图。

    传 checkpointer 才会启用检查点（断点续跑 / interrupt 恢复必需）；
    不传则得到无状态图，适合单元测试或一次性运行。
    """
    builder = StateGraph(StudyState)

    builder.add_node("prepare", node_prepare)
    builder.add_node("review", node_review)
    builder.add_node("predict_paragraph", node_predict_paragraph)
    builder.add_node("predict_chapter", node_predict_chapter)
    builder.add_node("evaluate", node_evaluate)
    builder.add_node("plan", node_plan)
    builder.add_node("verify", node_verify)
    builder.add_node("finalize", node_finalize)

    builder.add_edge(START, "prepare")
    builder.add_conditional_edges(
        "prepare",
        route_after_prepare,
        {"finalize": "finalize", "review": "review", "predict_paragraph": "predict_paragraph"},
    )
    builder.add_edge("review", "predict_paragraph")
    builder.add_conditional_edges(
        "predict_paragraph",
        route_after_paragraph,
        {"evaluate": "evaluate", "predict_chapter": "predict_chapter"},
    )
    builder.add_conditional_edges(
        "predict_chapter",
        route_after_chapter,
        {"evaluate": "evaluate", "finalize": "finalize"},
    )
    builder.add_edge("evaluate", "plan")
    builder.add_edge("plan", "verify")
    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {"plan": "plan", "finalize": "finalize"},
    )
    builder.add_edge("finalize", END)

    if checkpointer is not None:
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()
