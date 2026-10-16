"""
考点预测测试：画像构建、统计基线、以及"预测必须落在教材范围内"。

这些测试不调用大模型，因此可离线、零成本运行。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.predictor import (  # noqa: E402
    PredictorAgent,
    SubjectProfile,
    build_profile,
    chapter_catalog,
)
from src.certificates import resolve  # noqa: E402


def test_chapter_catalog_comes_from_textbook():
    """章节体系必须来自教材分块，而不是写死的词表"""
    cert, subj = resolve("一建", "管理")
    chapters = chapter_catalog(cert.id, subj.id)
    if not chapters:
        print("⏭️  跳过（尚未 build 教材分块）")
        return
    assert all(ch.strip() for ch in chapters)
    assert len(chapters) >= 5, chapters
    assert sum(1 for ch in chapters if ch.startswith("第")) >= 5
    print("✅ test_chapter_catalog_comes_from_textbook")


def test_profile_maps_questions_to_chapters():
    cert, subj = resolve("一建", "管理")
    prof = build_profile(cert, subj)
    if not prof.total_questions:
        print("⏭️  跳过（尚未 build 真题）")
        return
    assert prof.years, "应有年份分布"
    mapped = prof.total_questions - prof.unmapped_questions
    ratio = mapped / prof.total_questions
    assert ratio > 0.8, f"真题到章节的映射率过低: {ratio:.2%}"
    print(f"✅ test_profile_maps_questions_to_chapters（映射率 {ratio:.1%}）")


def test_statistical_baseline_is_ordered_and_bounded():
    """统计基线：结果有界、置信度降序、含概率档位与逐年序列"""
    prof = SubjectProfile(
        certificate_id="yijian", subject_id="management", subject="管理",
        total_questions=10, years=[2023, 2024, 2025],
        yearly_chapter={
            2023: {"甲章": 5, "乙章": 1},
            2024: {"甲章": 6, "丙章": 2},
            2025: {"甲章": 7, "丙章": 4},
        },
        chapter_trend={
            "甲章": [(2023, 5), (2024, 6), (2025, 7)],
            "乙章": [(2023, 1), (2024, 0), (2025, 0)],
            "丙章": [(2023, 0), (2024, 2), (2025, 4)],
        },
        year_distribution={2023: 6, 2024: 8, 2025: 11},
    )
    agent = PredictorAgent(use_llm=False)
    baseline = agent._statistical_baseline(prof, prof.rising_chapters())
    assert baseline, "统计基线不应为空"
    scores = [p["confidence_score"] for p in baseline]
    assert scores == sorted(scores, reverse=True), scores
    assert all(p["probability"] in ("高", "中", "低") for p in baseline)
    order = [p["topic"] for p in baseline]
    assert order.index("甲章") < order.index("乙章"), order
    assert all(isinstance(p["yearly"], list) for p in baseline)
    print("✅ test_statistical_baseline_is_ordered_and_bounded")


def test_rising_chapters_detects_growth():
    prof = SubjectProfile(
        certificate_id="yijian", subject_id="management", subject="管理",
        years=[2021, 2022, 2023, 2024, 2025],
        chapters=["上升章", "下降章"],
        yearly_chapter={
            2021: {"上升章": 2, "下降章": 9},
            2022: {"上升章": 3, "下降章": 8},
            2023: {"上升章": 5, "下降章": 6},
            2024: {"上升章": 7, "下降章": 4},
            2025: {"上升章": 9, "下降章": 2},
        },
    )
    rising = dict(prof.rising_chapters())
    assert "上升章" in rising, rising
    assert "下降章" not in rising, rising
    print("✅ test_rising_chapters_detects_growth")


def test_predict_without_data_reports_error_not_crash():
    """没有数据时应给出可执行的提示，而不是抛异常"""
    from src.certificates import get_certificate

    cert = get_certificate("一建")
    subj = cert.get_subject("通信")  # 工作区没有该科目数据
    agent = PredictorAgent(use_llm=False)
    result = agent.predict(cert, subj)
    assert "error" in result
    assert "build" in result["error"]
    print("✅ test_predict_without_data_reports_error_not_crash")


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
            print(f"❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n预测测试：通过 {passed} / {len(tests)}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
