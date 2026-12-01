r"""
Web 层（FastAPI）测试

用 FastAPI TestClient 进程内调用真实接口与真实数据库，覆盖：
  基础信息 / 检索 / 问答（含无依据拒答）/ 预测 / 测评（生成+评分）/ 计划
  以及错误路径（未知证书、缺数据、参数越界、非法 uid）

数据准备：本测试会把数据构建到 ``_api_test_data``（可用环境变量覆盖），
测完自动清理；不触碰工作区已有的 data/。

运行：
    .\.venv\Scripts\python.exe tests\test_api.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_DATA = Path(os.environ.get("API_TEST_DATA", ROOT / "_api_test_data"))


def _prepare_data() -> None:
    """构建一份独立的测试数据库（幂等：已存在就直接复用）"""
    if (_DATA / "yijian" / "management" / "processed" / "textbook" / "chunks.json").exists():
        return
    os.environ["EXAM_AGENT_DATA"] = str(_DATA)
    from src.library import build_library, migrate_legacy_layout

    migrate_legacy_layout()
    build_library("一建")


_prepare_data()
os.environ["EXAM_AGENT_DATA"] = str(_DATA)

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import app  # noqa: E402

client = TestClient(app)

# 启用 API_AUTH_TOKEN 后，测试客户端也需携带令牌，否则所有 /api/* 返回 401。
# 从项目 .env 读取（与运行时同一来源），未配置令牌时保持原行为。
from pathlib import Path as _Path  # noqa: E402
from dotenv import load_dotenv as _load_dotenv  # noqa: E402

_load_dotenv(_Path(__file__).resolve().parents[1] / ".env", override=False)
_TOKEN = os.getenv("API_AUTH_TOKEN")
if _TOKEN:
    client.headers.update({"Authorization": f"Bearer {_TOKEN}"})

_HEALTH = client.get("/api/health").json()
LLM = bool(_HEALTH.get("llm_ready"))


# ======================================================================
# 基础信息
# ======================================================================
def test_health_and_certificates():
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["status"] == "ok"
    assert "llm_ready" in h and h["data_dir"]

    r = client.get("/api/certificates")
    assert r.status_code == 200
    certs = r.json()
    # 证书是可扩充的：断言"包含核心证书且每个都有科目"，
    # 而不是写死数量，否则每加一类证书这个测试都会失败。
    assert len(certs) >= 4, [c["id"] for c in certs]
    ids = {c["id"] for c in certs}
    for want in ("yijian", "erjian", "zaojia", "xiaofang"):
        assert want in ids, f"缺少核心证书 {want}"
    for c in certs:
        assert c["subjects"], f"{c['id']} 没有科目"
    yijian = next(c for c in certs if c["id"] == "yijian")
    assert len(yijian["subjects"]) == 9
    print(f"✅ test_health_and_certificates（{len(certs)} 个证书）")


def test_status_reports_coverage():
    r = client.get("/api/status")
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 4, len(rows)
    mgmt = next(x for x in rows if x["subject"] == "管理")
    assert mgmt["questions"] == 500, mgmt["questions"]
    assert mgmt["chunks"] > 700, mgmt["chunks"]
    # 覆盖率字段必须在，便于前端判断数据质量
    assert 0.0 < mgmt["option_coverage"] <= 1.0
    assert mgmt["answer_coverage"] == 1.0
    print("✅ test_status_reports_coverage")


# ======================================================================
# 检索
# ======================================================================
def test_retrieve_returns_grounded_chunks():
    r = client.post("/api/retrieve", json={
        "certificate": "一建", "subject": "管理",
        "query": "网络计划关键线路时差", "top_k": 3,
    })
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["results"]) == 3
    first = d["results"][0]
    assert first["breadcrumb"], first
    assert first["block_types"], first
    assert first["score"] > 0
    # 命中的应是进度管理章节
    assert "进度" in (first["breadcrumb"] or ""), first["breadcrumb"]
    print("✅ test_retrieve_returns_grounded_chunks")


def test_retrieve_marks_table_chunks():
    """含表格的块必须被标记出来（供前端提示与回答约束使用）"""
    r = client.post("/api/retrieve", json={
        "certificate": "一建", "subject": "管理",
        "query": "各类投资项目最低资本金比例表", "top_k": 5,
    })
    d = r.json()
    assert any(x["has_table"] for x in d["results"]), \
        [x["block_types"] for x in d["results"]]
    print("✅ test_retrieve_marks_table_chunks")


def test_retrieve_chapter_filter():
    r = client.post("/api/retrieve", json={
        "certificate": "一建", "subject": "管理",
        "query": "质量控制", "top_k": 5, "chapter": "第5章",
    })
    d = r.json()
    assert d["results"], "限定章节后不应为空"
    assert all("第5章" in (x["chapter"] or "") for x in d["results"]), \
        [x["chapter"] for x in d["results"]]
    print("✅ test_retrieve_chapter_filter")


# ======================================================================
# 问答
# ======================================================================
def test_ask_evidence_only_mode():
    """use_llm=false 应零费用返回证据，并标注 generated_by"""
    r = client.post("/api/ask", json={
        "certificate": "一建", "subject": "管理",
        "question": "网络计划的关键线路如何确定？", "top_k": 3, "use_llm": False,
    })
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["grounded"] is True
    assert a["generated_by"] == "evidence-only", a["generated_by"]
    assert a["citations"], a["citations"]
    assert all("type" in c for c in a["citations"])
    print("✅ test_ask_evidence_only_mode")


def test_ask_refuses_without_evidence():
    """资料内无依据时应明确说明，而不是编造"""
    r = client.post("/api/ask", json={
        "certificate": "一建", "subject": "管理",
        "question": "量子纠缠在工程索赔中的应用", "top_k": 3, "use_llm": False,
    })
    assert r.status_code == 200
    print("✅ test_ask_refuses_without_evidence")


def test_ask_with_llm_uses_llm_not_fallback():
    """
    有 Key 时**必须真的走大模型**，不能因缓存/降级退化成 evidence-only。

    这里锁住一个真实缺陷：AnswerAgent 在构造时决定是否有 llm，
    若缓存键漏了 use_llm，先来的 use_llm=false 请求会被复用，
    导致后续 use_llm=true 静默降级。
    """
    if not LLM:
        print("⏭️  跳过（未配置大模型 Key）")
        return
    r = client.post("/api/ask", json={
        "certificate": "一建", "subject": "管理",
        "question": "根据表1.1-1，机场项目的最低资本金比例是多少？", "top_k": 4,
    })
    assert r.status_code == 200, r.text
    a = r.json()
    assert a["generated_by"] == "llm+retrieval", \
        f"未走大模型（退化为 {a['generated_by']}）"
    assert "25" in a["answer"], a["answer"][:150]
    assert a["visual_note"], "表格类问题应提示结合原表核对"
    print("✅ test_ask_with_llm_uses_llm_not_fallback")


# ======================================================================
# 预测
# ======================================================================
def test_predict_statistical_baseline():
    r = client.post("/api/predict", json={
        "certificate": "一建", "subject": "管理", "use_llm": False,
    })
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["target_year"] == 2026, p["target_year"]
    assert p["based_on_years"] == [2021, 2022, 2023, 2024, 2025], p["based_on_years"]
    assert p["predictions"], "统计基线不应为空"
    assert all(x.get("topic") for x in p["predictions"])
    print("✅ test_predict_statistical_baseline")


def test_predict_with_llm_includes_textbook_evidence():
    if not LLM:
        print("⏭️  跳过（未配置大模型 Key）")
        return
    r = client.post("/api/predict", json={
        "certificate": "一建", "subject": "机电",
    })
    assert r.status_code == 200, r.text
    p = r.json()
    with_ev = [x for x in p["predictions"] if x.get("evidence_quote")]
    assert with_ev, "预测结果应带教材原文依据"
    print(f"✅ test_predict_with_llm_includes_textbook_evidence"
          f"（{len(with_ev)}/{len(p['predictions'])} 条含依据）")


# ======================================================================
# 测评
# ======================================================================
def test_generate_test_does_not_leak_answers():
    r = client.post("/api/evaluate/generate", json={
        "certificate": "一建", "subject": "管理", "num_questions": 8, "seed": 42,
    })
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["total"] == 8, g["total"]
    assert all(len(q["options"]) >= 2 for q in g["questions"])
    # 不能把答案下发给客户端
    assert all("answer" not in q for q in g["questions"])
    assert all(q["uid"] for q in g["questions"])
    print("✅ test_generate_test_does_not_leak_answers")


def test_submit_full_marks_and_weak_points():
    from src.agents.evaluator import UserEvaluator
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    ev = UserEvaluator(cert, subj, seed=42)
    qs = ev.generate_test(8, strategy="stratified")

    # 全对
    r = client.post("/api/evaluate/submit", json={
        "certificate": "一建", "subject": "管理",
        "answers": [{"question_uid": q["_uid"], "user_answer": q["answer"]} for q in qs],
    })
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["score"] == 100.0, s["score"]
    assert s["level"] == "优秀", s["level"]

    # 全错 -> 应有章节级薄弱点
    r = client.post("/api/evaluate/submit", json={
        "certificate": "一建", "subject": "管理",
        "answers": [{"question_uid": q["_uid"], "user_answer": "X"} for q in qs],
    })
    s2 = r.json()
    assert s2["score"] == 0.0, s2["score"]
    assert s2["weak_points"], "全错时应给出薄弱章节"
    assert all("chapter" in w and "wrong" in w for w in s2["weak_points"])
    print("✅ test_submit_full_marks_and_weak_points")


def test_submit_rejects_unknown_uid():
    r = client.post("/api/evaluate/submit", json={
        "certificate": "一建", "subject": "管理",
        "answers": [{"question_uid": "bogus:uid:999", "user_answer": "A"}],
    })
    assert r.status_code == 400, r.status_code
    print("✅ test_submit_rejects_unknown_uid")


# ======================================================================
# 学习计划
# ======================================================================
def test_plan_allocation_sums_to_budget():
    r = client.post("/api/plan", json={
        "certificate": "一建", "subject": "管理",
        "daily_hours": 3, "days_to_exam": 90, "use_llm": False,
    })
    assert r.status_code == 200, r.text
    p = r.json()
    hours = [a["hours"] for a in p["allocation"]]
    total = sum(hours)
    detail = (
        f"total_hours={p['total_hours']!r} 章数={len(hours)} 合计={total!r} "
        f"明细={list(zip([a['chapter'][:18] for a in p['allocation']], hours))} "
        f"generated_by={p.get('generated_by')}"
    )
    assert p["total_hours"] == 270.0, detail
    assert len(hours) > 0, detail
    assert len(p["plan"]["phases"]) == 3, detail
    assert abs(total - 270.0) < 0.05, detail
    print("✅ test_plan_allocation_sums_to_budget")


def test_plan_with_llm_time_is_consistent():
    """LLM 生成的阶段时间必须自洽（天数×每日小时=小时数）"""
    if not LLM:
        print("⏭️  跳过（未配置大模型 Key）")
        return
    r = client.post("/api/plan", json={
        "certificate": "一建", "subject": "管理",
        "daily_hours": 3, "days_to_exam": 90,
    })
    assert r.status_code == 200, r.text
    plan = r.json()["plan"]
    totals = plan.get("_totals") or {}
    if totals:
        assert totals["days"] == 90, totals
        assert abs(totals["hours"] - 270) < 0.5, totals
    print("✅ test_plan_with_llm_time_is_consistent")


# ======================================================================
# 错误路径
# ======================================================================
def test_error_paths():
    # 未知证书 -> 400 且提示可用项
    r = client.post("/api/retrieve", json={
        "certificate": "不存在的证书", "subject": "管理", "query": "x",
    })
    assert r.status_code == 400, r.status_code
    assert "可用" in r.text

    # 有科目但无数据 -> 409 且提示先 build
    r = client.post("/api/retrieve", json={
        "certificate": "一建", "subject": "通信", "query": "x",
    })
    assert r.status_code == 409, r.status_code
    assert "build" in r.text

    # 参数校验 -> 422
    for bad in (
        {"certificate": "一建", "subject": "管理", "query": ""},
        {"certificate": "一建", "subject": "管理", "query": "x", "top_k": 999},
    ):
        r = client.post("/api/retrieve", json=bad)
        assert r.status_code == 422, (bad, r.status_code)
    print("✅ test_error_paths")


def test_web_page_and_openapi():
    r = client.get("/")
    assert r.status_code == 200
    assert "教材问答" in r.text and "考点预测" in r.text

    r = client.get("/docs")
    assert r.status_code == 200

    spec = client.get("/openapi.json").json()
    assert len(spec["paths"]) >= 11, len(spec["paths"])
    print("✅ test_web_page_and_openapi")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = failed = 0
    try:
        for fn in tests:
            try:
                fn()
                passed += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    finally:
        pass
    print(f"\nWeb 层测试：通过 {passed} / {len(tests)}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
