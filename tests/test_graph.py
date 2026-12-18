# tests/test_graph.py
"""
LangGraph 编排层测试

覆盖：
  1. 图编译与节点集合（拓扑符合设计）；
  2. 证据相关性判定（确定性、无 LLM）；
  3. 学习闭环：无 LLM 全流程、降级路径、解析失败快速收口；
  4. 质量门禁：计划小时不守恒时回退重试一次并采用确定性基线；
  5. 人工介入：interrupt 挂起 → resume 恢复；SQLite 检查点跨实例恢复；
  6. 问答图：有依据作答 / 弱相关拒答 / 无教材分块报错；
  7. 运行记录与检查点查询接口。

测试把图运行目录、检查点与预测/计划/测评落盘目录重定向到临时目录，
不触碰工作区真实数据（教材/题库只读）。

运行：
    .\.venv\Scripts\python.exe tests\test_graph.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402

# 隔离输出目录（必须在导入 src.graph 之前改好；各模块均按 Config 的当前值取路径）
_TMP = Path(tempfile.mkdtemp(prefix="graph_test_"))
Config.GRAPH_DIR = str(_TMP / "graph")
Config.GRAPH_CHECKPOINT_PATH = str(_TMP / "graph" / "checkpoints.sqlite")
Config.GRAPH_RUN_DIR = str(_TMP / "graph" / "runs")
Config.PREDICTION_DIR = str(_TMP / "predictions")
Config.PLAN_DIR = str(_TMP / "plans")
Config.EVALUATION_DIR = str(_TMP / "evaluations")

from src.graph import (  # noqa: E402
    ExamGraphRunner,
    build_qa_graph,
    build_study_graph,
    grade_evidence,
    query_terms,
)
from src.graph.study_graph import (  # noqa: E402
    node_verify,
    route_after_verify,
)
import src.graph.study_graph as study_graph_module  # noqa: E402

HAS_DB = Path(Config.DATABASE_PATH).exists()
HAS_CHUNKS = Path(
    Config.textbook_chunks_path("yijian", "management")
).exists()


# ======================================================================
# 1. 图结构
# ======================================================================
def test_study_graph_compiles_with_expected_nodes():
    nodes = set(build_study_graph().get_graph().nodes)
    expected = {
        "prepare", "review", "predict_paragraph", "predict_chapter",
        "evaluate", "plan", "verify", "finalize",
    }
    assert expected.issubset(nodes), nodes
    print("✅ test_study_graph_compiles_with_expected_nodes")


def test_qa_graph_compiles_with_expected_nodes():
    nodes = set(build_qa_graph().get_graph().nodes)
    expected = {"prepare", "retrieve", "grade", "rewrite", "generate", "verify", "finalize"}
    assert expected.issubset(nodes), nodes
    print("✅ test_qa_graph_compiles_with_expected_nodes")


# ======================================================================
# 2. 相关性判定
# ======================================================================
def test_query_terms_keep_content_words():
    terms = query_terms("网络计划的关键线路如何确定？")
    # "关键" 不能被虚词过滤误伤（曾因把"关"当停用字而被丢弃）
    assert "关键" in terms and "线路" in terms, terms
    # 口语疑问词不应成为检索词
    assert "如何" not in terms, terms
    assert query_terms("今天天气怎么样"), "应能抽取有效词"


def test_grade_evidence_pass_and_fail():
    good = grade_evidence(
        "网络计划的关键线路如何确定？",
        [{"content": "网络图中从起点节点开始，沿箭头方向顺序通过一系列箭线与节点，"
                     "最后到达终点节点的通路称为线路。关键线路是总持续时间最长的线路。"}],
    )
    assert good["passed"] is True and good["score"] >= 0.5, good

    bad = grade_evidence("今天天气怎么样", [{"content": "投标人可以在截止时间前递交降价信。"}])
    assert bad["passed"] is False and bad["score"] < 0.5, bad

    empty = grade_evidence("网络计划", [])
    assert empty["passed"] is False and "无命中" in empty["reason"], empty
    print("✅ test_grade_evidence_pass_and_fail")


# ======================================================================
# 3. 学习闭环
# ======================================================================
def test_study_pipeline_no_llm():
    if not HAS_DB:
        print("⏭️  跳过（尚未 db build）")
        return
    runner = ExamGraphRunner(checkpointer="memory")
    res = runner.run_study(
        "一建", "管理", use_llm=False,
        user_profile={"daily_hours": 2, "days_to_exam": 30},
    )
    assert res["status"] == "completed", res.get("error")
    assert res["thread_id"]
    preds = res["predictions"]["predictions"]
    assert len(preds) > 0
    assert res["evaluation"]["total_questions"] > 0
    assert res["evaluation"]["_answer_mode"] == "auto"
    plan = res["plan"]
    assert plan["allocation"] and plan["plan"]["phases"]
    assert res["quality"]["ok"] is True, res["quality"]
    assert res["quality"]["checks"]["hours_conserved"] is True

    nodes = [t["node"] for t in res["trace"]]
    for required in ("prepare", "predict_paragraph", "evaluate", "plan", "verify", "finalize"):
        assert required in nodes, nodes
    # 每个节点都记录了耗时
    for stage in ("prepare", "predict_paragraph", "evaluate", "plan", "verify", "finalize"):
        assert res["stages"][stage]["ms"] >= 0, stage

    # 运行记录落盘可读
    record_path = Path(Config.GRAPH_RUN_DIR) / f"{res['thread_id']}.json"
    assert record_path.exists(), record_path
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["status"] == "completed" and record["kind"] == "study"

    # 检查点可查
    state = runner.get_state(res["thread_id"])
    assert state is not None and state["next"] == []
    assert state["record"]["status"] == "completed"
    assert len(runner.history(res["thread_id"])) >= 5
    print("✅ test_study_pipeline_no_llm")


def test_study_degrades_to_chapter_and_fails_gracefully():
    runner = ExamGraphRunner(checkpointer="memory")
    # 已登记但工作区没有数据的科目：段落级无库 → 降级章节级 → 仍无数据 → 优雅失败
    res = runner.run_study("一建", "通信", use_llm=False)
    assert res["status"] == "failed", res
    assert "build" in res.get("error", ""), res.get("error")
    trace = [(t["node"], t["status"]) for t in res["trace"]]
    assert ("predict_paragraph", "fallback") in trace, trace
    assert ("predict_chapter", "failed") in trace, trace
    assert trace[-1] == ("finalize", "failed"), trace
    print("✅ test_study_degrades_to_chapter_and_fails_gracefully")


def test_study_invalid_certificate_fails_fast():
    runner = ExamGraphRunner(checkpointer="memory")
    res = runner.run_study("不存在的证书", "管理", use_llm=False)
    assert res["status"] == "failed"
    assert "解析失败" in res["error"]
    trace = [(t["node"], t["status"]) for t in res["trace"]]
    assert trace == [("prepare", "failed"), ("finalize", "failed")], trace
    print("✅ test_study_invalid_certificate_fails_fast")


# ======================================================================
# 4. 质量门禁
# ======================================================================
def test_verify_gate_detects_hours_mismatch():
    state = {
        "predictions": {"predictions": [{"chapter": "第1章"}]},
        "plan": {
            "total_hours": 60.0,
            "allocation": [{"chapter": "第1章", "hours": 60.0}],
            "plan": {"phases": [{"phase": "基础期", "days": 30, "hours": 10.0}]},
        },
        "plan_retries": 0,
        "max_plan_retries": 1,
    }
    update = node_verify(state)
    quality = update["quality"]
    assert quality["ok"] is False
    assert quality["checks"]["hours_conserved"] is False
    assert quality["retry"] is True
    assert update["plan_retries"] == 1
    assert route_after_verify({**state, **update}) == "plan"

    # 重试次数耗尽：不再回退，记录告警
    update2 = node_verify({**state, **update, "plan_retries": 1})
    assert update2["quality"]["retry"] is False
    assert route_after_verify({**state, **update2}) == "finalize"
    assert "hours" in update2["notes"]["verify"] or "不一致" in update2["notes"]["verify"]
    print("✅ test_verify_gate_detects_hours_mismatch")


def test_plan_retry_loops_back_and_succeeds():
    """计划不达标 → 条件边回到 plan → 第二次产出合格计划 → 收口"""
    if not HAS_DB:
        print("⏭️  跳过（尚未 db build）")
        return

    class FlakyPlanner:
        calls = 0
        use_llms = []

        def __init__(self, use_llm=True):
            self.use_llm = use_llm

        def create_plan(self, cert, subj, user_profile=None, prediction=None, evaluation=None):
            FlakyPlanner.calls += 1
            FlakyPlanner.use_llms.append(self.use_llm)
            base = {
                "certificate_id": cert.id,
                "subject_id": subj.id,
                "total_hours": 60.0,
                "daily_hours": 2.0,
                "days_to_exam": 30,
                "allocation": [{"chapter": "第1章", "hours": 60.0}],
            }
            if FlakyPlanner.calls == 1:
                # 第一次故意给出自相矛盾的小时数（阶段合计 10h ≠ 预算 60h）
                base["plan"] = {"phases": [{"phase": "基础期", "days": 30, "hours": 10.0}]}
                base["generated_by"] = "bad"
            else:
                base["plan"] = {"phases": [{"phase": "基础期", "days": 30, "hours": 60.0}]}
                base["generated_by"] = "good"
            return base

        def save_plan(self, result, output_path=None):
            return "memory://plan"

    original = study_graph_module.StudyPlanner
    study_graph_module.StudyPlanner = FlakyPlanner
    try:
        runner = ExamGraphRunner(checkpointer="memory")
        res = runner.run_study(
            "一建", "管理", use_llm=False, auto_evaluate=False,
            user_profile={"daily_hours": 2, "days_to_exam": 30},
        )
    finally:
        study_graph_module.StudyPlanner = original

    assert res["status"] == "completed", res.get("error")
    assert FlakyPlanner.calls == 2, FlakyPlanner.calls
    assert res["plan"]["generated_by"] == "good"
    assert res["quality"]["ok"] is True
    retries = [t for t in res["trace"] if t["node"] == "verify" and t.get("retry")]
    assert len(retries) == 1, res["trace"]
    assert res["stages"]["plan"]["retries"] == 1
    print("✅ test_plan_retry_loops_back_and_succeeds")


# ======================================================================
# 5. 人工介入 / 检查点
# ======================================================================
def test_interrupt_resume_memory():
    if not HAS_DB:
        print("⏭️  跳过（尚未 db build）")
        return
    runner = ExamGraphRunner(checkpointer="memory")
    out = runner.run_study(
        "一建", "管理", use_llm=False, interactive=True, eval_num=3,
        user_profile={"daily_hours": 2, "days_to_exam": 20},
    )
    assert out["status"] == "interrupted", out
    questions = out["interrupt"]["questions"]
    assert len(questions) == 3
    tid = out["thread_id"]

    state = runner.get_state(tid)
    assert state["next"] == ["evaluate"]
    assert len(state["interrupts"]) == 1

    # 按题目顺序提交纯字母答案（也验证输入规范化）
    done = runner.resume(tid, {"answers": ["A", "B", "C"]})
    assert done["status"] == "completed", done.get("error")
    assert done["evaluation"]["_answer_mode"] == "human"
    assert done["evaluation"]["total_questions"] == 3
    assert runner.get_state(tid)["interrupts"] == []
    print("✅ test_interrupt_resume_memory")


def test_sqlite_checkpoint_survives_new_runner():
    """SQLite 检查点：挂起后销毁执行器，新实例仍能恢复（模拟进程重启）"""
    if not HAS_DB:
        print("⏭️  跳过（尚未 db build）")
        return
    path = str(_TMP / "graph" / "resume.sqlite")
    r1 = ExamGraphRunner(checkpointer="sqlite", checkpoint_path=path)
    out = r1.run_study(
        "一建", "管理", use_llm=False, interactive=True, eval_num=2,
        user_profile={"daily_hours": 1, "days_to_exam": 10},
    )
    assert out["status"] == "interrupted"
    tid = out["thread_id"]
    assert Path(path).exists()
    r1.close()

    r2 = ExamGraphRunner(checkpointer="sqlite", checkpoint_path=path)
    state = r2.get_state(tid)
    assert state is not None and state["next"] == ["evaluate"], state
    done = r2.resume(tid, {"answers": ["A", "B"]})
    assert done["status"] == "completed"
    assert done["evaluation"]["_answer_mode"] == "human"
    r2.close()
    print("✅ test_sqlite_checkpoint_survives_new_runner")


# ======================================================================
# 6. 问答图
# ======================================================================
def test_qa_graph_grounded():
    if not HAS_CHUNKS:
        print("⏭️  跳过（尚未 build 教材分块）")
        return
    runner = ExamGraphRunner(checkpointer="memory")
    res = runner.run_qa(
        "一建", "管理", "网络计划的关键线路如何确定？", use_llm=False, top_k=4
    )
    assert res["status"] == "completed", res.get("error")
    assert res["grounded"] is True
    assert res["generated_by"] == "evidence-only"
    assert res["citations"] and res["evidence"]
    assert res["relevance"]["passed"] is True
    nodes = [t["node"] for t in res["trace"]]
    assert nodes == ["prepare", "retrieve", "grade", "generate", "verify", "finalize"], nodes
    print("✅ test_qa_graph_grounded")


def test_qa_graph_rejects_low_relevance():
    if not HAS_CHUNKS:
        print("⏭️  跳过（尚未 build 教材分块）")
        return
    runner = ExamGraphRunner(checkpointer="memory")
    res = runner.run_qa("一建", "管理", "如何做红烧肉", use_llm=False, top_k=4)
    assert res["status"] == "completed"
    assert res["grounded"] is False
    assert res["generated_by"] == "low-relevance"
    assert res["relevance"]["passed"] is False
    assert "相关性不足" in res["answer"]
    print("✅ test_qa_graph_rejects_low_relevance")


def test_qa_graph_missing_chunks_and_empty_question():
    runner = ExamGraphRunner(checkpointer="memory")
    res = runner.run_qa("一建", "通信", "网络计划是什么", use_llm=False)
    assert res["status"] == "failed"
    assert "教材分块" in res.get("error", ""), res.get("error")
    trace = [(t["node"], t["status"]) for t in res["trace"]]
    assert trace[-1] == ("finalize", "failed")

    res2 = runner.run_qa("一建", "管理", "   ", use_llm=False)
    assert res2["status"] == "failed" and "不能为空" in res2["error"]
    print("✅ test_qa_graph_missing_chunks_and_empty_question")


# ======================================================================
# 7. API 端点（进程内 TestClient）
# ======================================================================
def test_api_graph_endpoints():
    if not HAS_DB:
        print("⏭️  跳过（尚未 db build）")
        return
    import os

    from dotenv import load_dotenv
    from fastapi.testclient import TestClient

    load_dotenv(ROOT / ".env", override=False)
    from src.api.app import app

    client = TestClient(app)
    token = os.getenv("API_AUTH_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    r = client.post(
        "/api/graph/study",
        json={"certificate": "一建", "subject": "管理", "use_llm": False,
              "daily_hours": 2, "days_to_exam": 20},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "completed" and body["thread_id"]
    assert body["quality"]["ok"] is True

    r2 = client.get(f"/api/graph/runs/{body['thread_id']}", headers=headers)
    assert r2.status_code == 200, r2.text
    run = r2.json()
    assert run["next"] == [] and len(run["history"]) >= 5

    r3 = client.post(
        "/api/graph/qa",
        json={"certificate": "一建", "subject": "管理",
              "question": "网络计划的关键线路如何确定？", "use_llm": False},
        headers=headers,
    )
    assert r3.status_code == 200, r3.text
    qa = r3.json()
    assert qa["status"] == "completed" and qa["grounded"] is True
    assert qa["relevance"]["passed"] is True

    r4 = client.post(
        "/api/graph/study",
        json={"certificate": "不存在的证书", "subject": "管理", "use_llm": False},
        headers=headers,
    )
    assert r4.status_code == 400, r4.text
    r5 = client.get("/api/graph/runs/no-such-thread", headers=headers)
    assert r5.status_code == 404, r5.text
    print("✅ test_api_graph_endpoints")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\nLangGraph 编排测试：通过 {passed} / {len(tests)}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
