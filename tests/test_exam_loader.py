"""
真题解析测试（健壮版）

⚠️ 旧版本的问题（已在本版本修正）：
   旧 `test_basic_parse` 把四个选项写在**同一行且以 A 开头**
   （`A. 30% B. 35% C. 40% D. 45%`），旧解析器只会产出一个选项
   `{"label":"A","text":"30% B. 35% C. 40% D. 45%"}`；
   但该测试**没有断言 options**，只断言题目数量与答案，
   于是它在"1537 道选择题选项全空"的情况下依然通过，给出虚假信心。

本版本对**选项内容**做硬断言，并把真实文档的排版特征（选项内联在题干行、
全角/半角分隔符混用、LaTeX 选项）都纳入用例。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loaders.exam_loader import (  # noqa: E402
    ParseStats,
    extract_answer,
    parse_questions_from_text,
    split_stem_and_options,
)


def test_basic_parse():
    """基本解析：题干 + 内联选项 + 答案 + 解析"""
    text = """
2025年真题

一、单项选择题

1.根据固定资产投资项目资本金制度，水泥项目的最低资本金比例是（）。
A. 30% B. 35% C. 40% D. 45%
【答案】B
【解析】水泥项目最低资本金比例 35%。

2.在工程总承包模式下，负责施工图准备工作的单位是（）。
A. 工程设计单位 B. 工程建设单位 C. 工程总承包单位 D. 工程总承包管理单位
【答案】C
【解析】工程总承包（EPC）模式，总承包单位承担设计工作。
"""
    questions = parse_questions_from_text(text, "管理")
    assert len(questions) == 2, f"应解析出2道题，实际{len(questions)}"
    assert questions[0]["answer"] == "B"
    assert questions[1]["answer"] == "C"

    # ★ 关键断言：选项必须被真正切出来（旧测试缺的就是这一段）
    assert len(questions[0]["options"]) == 4, questions[0]["options"]
    assert [o["label"] for o in questions[0]["options"]] == ["A", "B", "C", "D"]
    assert questions[0]["options"][1]["text"] == "35%"
    assert questions[1]["options"][2]["text"] == "工程总承包单位"
    # 选项不应残留在题干里
    assert "30%" not in questions[0]["content"]
    assert questions[0]["analysis"].startswith("水泥项目")
    print("✅ test_basic_parse")


def test_inline_options_on_stem_line():
    """真实文档排版：选项紧跟题干末尾的"（）。"，无空格"""
    text = (
        "下列起重机中，属于桥架型起重机的是（）。"
        "A. 塔式起重机 B．半门式起重机 C．流动式起重机 D．半门座式起重机"
    )
    r = split_stem_and_options(text)
    assert [o["label"] for o in r.options] == ["A", "B", "C", "D"], r.options
    assert r.options[1]["text"] == "半门式起重机"
    print("✅ test_inline_options_on_stem_line")


def test_parse_stats_reports_option_coverage():
    """解析统计必须能反映选项覆盖率（这是本次修复的核心指标）"""
    text = """
2025年真题
一、单项选择题
1.题干一（）。A. 甲 B. 乙 C. 丙 D. 丁
【答案】A
2.题干二（）。A. 甲 B. 乙 C. 丙 D. 丁
【答案】B
"""
    stats = ParseStats()
    parse_questions_from_text(text, "管理", "yijian", "management", "t.docx", stats)
    rep = stats.as_dict()
    assert rep["total"] == 2
    assert rep["option_coverage"] == 1.0, rep
    assert rep["answer_coverage"] == 1.0, rep
    print("✅ test_parse_stats_reports_option_coverage")


def test_answer_extraction_forms():
    """答案的各种写法"""
    assert extract_answer("B") == "B"
    assert extract_answer("ABE") == "ABE"
    assert extract_answer("B【解析】因为…") == "B"
    assert extract_answer("选 C") == "C"
    assert extract_answer("答案为 AB") == "AB"
    # 叙事型答案原样保留（不得从 "EPC" 里抠出字母）
    assert extract_answer("EPC 模式下的总承包") == "EPC 模式下的总承包"
    assert extract_answer("企业管理费") == "企业管理费"
    print("✅ test_answer_extraction_forms")


def test_question_metadata_has_certificate_dimension():
    """多证书分层：每题必须带 certificate_id / subject_id"""
    text = "2025年真题\n一、单项选择题\n1.题干（）。A. 甲 B. 乙\n【答案】A\n"
    qs = parse_questions_from_text(text, "法规", "erjian", "law", "t.docx")
    assert qs[0]["certificate_id"] == "erjian"
    assert qs[0]["subject_id"] == "law"
    print("✅ test_question_metadata_has_certificate_dimension")


if __name__ == "__main__":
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
    print(f"\n解析测试：通过 {passed} / {len(tests)}，失败 {failed}")
    raise SystemExit(1 if failed else 0)
