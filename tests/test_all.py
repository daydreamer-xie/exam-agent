"""
测试套件：python -m pytest tests/ -v   或   python tests/test_all.py

重点覆盖旧代码出过错、且一旦回归就会静默丢数据的地方：
  1. 内联选项切分（旧实现导致 1537/1576 道选择题 options 为空，
     而当时的单元测试只断言题目数量，所以完全没发现）；
  2. 答案提取不得把叙事文本里的字母误当答案（"【答案】EPC 模式…" -> 'E'）；
  3. 章节标题对齐与归一化（索引里"第14 章工程计价依据"这类写法）；
  4. 大模型返回值的 JSON 解析（旧 planner 拿到字符串后静默失败）；
  5. 时间分配：高频且薄弱的章节应获得更多时间。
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
from src.llm import extract_json  # noqa: E402


# ======================================================================
# 1. 选项切分（核心回归点）
# ======================================================================
def test_inline_options_fullwidth_and_halfwidth():
    """选项内联在题干同一行，且混用全角/半角分隔符"""
    text = (
        "下列起重机中，属于桥架型起重机的是（）。"
        "A. 塔式起重机 B．半门式起重机 C．流动式起重机 D．半门座式起重机"
    )
    r = split_stem_and_options(text)
    assert [o["label"] for o in r.options] == ["A", "B", "C", "D"], r.options
    assert r.options[0]["text"] == "塔式起重机"
    assert r.options[3]["text"] == "半门座式起重机"
    # 题干保留到选项之前。注：normalize_text 会把全角括号转成半角，
    # 因此这里是 "()" 而不是 "（）"。
    assert r.stem.endswith("()"), r.stem
    assert "塔式起重机" not in r.stem
    print("✅ test_inline_options_fullwidth_and_halfwidth")


def test_options_after_closing_paren_no_space():
    """题末"（）。A." 紧贴、无空格 —— 旧正则在这里 100% 失败"""
    text = "下列起重机中，属于桥架型起重机的是（）。A. 塔式起重机 B. 履带式起重机"
    r = split_stem_and_options(text)
    assert len(r.options) == 2, r.options
    assert r.options[0] == {"label": "A", "text": "塔式起重机"}
    print("✅ test_options_after_closing_paren_no_space")


def test_latex_options():
    """LaTeX 公式选项：A.\\(\\boldsymbol{O_2}\\)"""
    text = r"下列气体中，可作为保护气体的是（）。 A.\(\boldsymbol{O_2}\) B.\(\boldsymbol{H_2}\) C.\(\boldsymbol{N_2}\)"
    r = split_stem_and_options(text)
    assert [o["label"] for o in r.options] == ["A", "B", "C"], r.options
    assert r"O_2" in r.options[0]["text"]
    print("✅ test_latex_options")


def test_no_false_positive_on_english_acronyms():
    """BIM/CAD 里的 B、C 不得被误判为选项"""
    text = "关于BIM技术应用的说法，正确的是（）。A. BIM仅用于设计阶段 B. BIM可用于全生命周期"
    r = split_stem_and_options(text)
    assert [o["label"] for o in r.options] == ["A", "B"], r.options
    # 纯叙事、无选项
    plain = "这是关于BIM和CAD技术的背景资料，没有选项。"
    assert split_stem_and_options(plain).options == []
    print("✅ test_no_false_positive_on_english_acronyms")


def test_single_option_is_not_treated_as_options():
    """只有一个选项时不应切分（源数据缺陷，标记待复核而非瞎猜）"""
    text = "下列地脚螺栓中，属于长地脚螺栓的是（）。 A.T 型头活动地脚螺栓"
    r = split_stem_and_options(text)
    assert r.options == [], r.options
    print("✅ test_single_option_is_not_treated_as_options")


# ======================================================================
# 2. 答案提取
# ======================================================================
def test_answer_letters():
    assert extract_answer("B") == "B"
    assert extract_answer("BCDE") == "BCDE"
    assert extract_answer(" B ") == "B"
    assert extract_answer("B【解析】…") == "B"
    print("✅ test_answer_letters")


def test_answer_does_not_mine_letters_from_prose():
    """
    旧实现把"【答案】EPC 模式下的总承包" 误判为 'E'，
    改进过程中又曾误判为 EPC 里的 'C'。两种情况都必须拒绝。
    """
    got = extract_answer("EPC 模式下的总承包")
    assert got == "EPC 模式下的总承包", f"叙事文本被误提取为字母答案: {got!r}"
    got2 = extract_answer("企业管理费")
    assert got2 == "企业管理费", got2
    # 明确指示词仍然要能解析
    assert extract_answer("选 B") == "B"
    assert extract_answer("答案为 ABE") == "ABE"
    assert extract_answer("（C）") == "C"
    print("✅ test_answer_does_not_mine_letters_from_prose")


# ======================================================================
# 3. 端到端解析（覆盖真实文档的排版特征）
# ======================================================================
def test_parse_with_blank_lines_between_number_and_stem():
    """
    标准化文档会把 "1." 与题干拆行，且中间夹空行。
    旧实现取"下一行"拿到空串，题干丢失导致整篇解析崩塌。
    """
    text = (
        "2025年真题\n"
        "一、单项选择题\n"
        "1.\n"
        "\n"
        "关于网络计划关键线路的说法，正确的是（）。A. 关键线路上可以有非关键工作 B. 关键线路只有一条 C. 关键线路总时差为零 D. 关键线路不可转移\n"
        "【答案】C\n"
        "【解析】关键线路上的工作总时差为零。\n"
        "2.\n"
        "\n"
        "关于成本控制的说法，正确的是（）。A. 甲 B. 乙 C. 丙 D. 丁\n"
        "【答案】A\n"
    )
    stats = ParseStats()
    qs = parse_questions_from_text(text, "管理", "yijian", "management", "t.docx", stats)
    assert len(qs) == 2, f"应解析出 2 道题，实际 {len(qs)}"
    assert qs[0]["index"] == 1 and qs[1]["index"] == 2
    for q in qs:
        assert q["content"], "题干不能为空"
        assert len(q["options"]) == 4, q["options"]
        assert q["answer"] in ("A", "B", "C", "D")
    assert qs[0]["answer"] == "C"
    assert stats.total == 2
    print("✅ test_parse_with_blank_lines_between_number_and_stem")


def test_parse_multiline_stem_and_analysis():
    """解析跨多段、题干续行、案例题参考答案"""
    text = (
        "2024年真题\n"
        "一、单项选择题\n"
        "1.某工程的双代号网络计划中，计算工期为 20 天，\n"
        "关键线路为 1-2-4-6。下列说法正确的是（）。A. 甲 B. 乙 C. 丙 D. 丁\n"
        "【答案】A\n"
        "【解析】第一段解析。\n"
        "第二段解析续写。\n"
    )
    qs = parse_questions_from_text(text, "管理", "yijian", "management", "t.docx")
    assert len(qs) == 1, qs
    q = qs[0]
    assert "计算工期为 20 天" in q["content"]
    assert len(q["options"]) == 4
    assert q["answer"] == "A"
    print("✅ test_parse_multiline_stem_and_analysis")


def test_question_type_switch_only_on_heading():
    """题干里出现"案例"二字不得把整套题误判成案例题"""
    text = (
        "2025年真题\n"
        "一、单项选择题\n"
        "1.关于工程案例分析方法的说法，正确的是（）。A. 甲 B. 乙 C. 丙 D. 丁\n"
        "【答案】A\n"
    )
    qs = parse_questions_from_text(text, "管理", "yijian", "management", "t.docx")
    assert len(qs) == 1
    assert qs[0]["type"] == "单选题", qs[0]["type"]
    print("✅ test_question_type_switch_only_on_heading")


def test_certificate_id_recorded():
    """每道题都要带证书/科目维度（多证书分层的基础）"""
    text = "2025年真题\n一、单项选择题\n1.题干（）。A. 甲 B. 乙\n【答案】A\n"
    qs = parse_questions_from_text(text, "机电", "yijian", "mechanics", "t.docx")
    assert qs[0]["certificate_id"] == "yijian"
    assert qs[0]["subject_id"] == "mechanics"
    assert qs[0]["subject"] == "机电"
    print("✅ test_certificate_id_recorded")


# ======================================================================
# 4. 大模型 JSON 解析
# ======================================================================
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('好的，结果如下：\n{"a": [1,2]}\n以上。') == {"a": [1, 2]}
    assert extract_json('[{"x": 1}]') == [{"x": 1}]
    assert extract_json("不是 JSON") is None
    assert extract_json("") is None
    # 截断修复
    got = extract_json('{"a": 1, "b": [1, 2')
    assert isinstance(got, dict) and got.get("a") == 1, got
    print("✅ test_extract_json_variants")


# ======================================================================
# 5. 时间分配
# ======================================================================
def test_allocation_weights_weak_and_hot_chapters():
    from src.agents.planner import compute_allocation

    prediction = {
        "predictions": [
            {"chapter": "高频章", "share": 0.5},
            {"chapter": "冷门章", "share": 0.05},
        ]
    }
    # 高频章掌握度 0（薄弱），冷门章掌握度 1.0（已掌握）
    evaluation = {
        "details": [
            {"chapter": "高频章", "is_correct": False},
            {"chapter": "高频章", "is_correct": False},
            {"chapter": "冷门章", "is_correct": True},
        ],
        "weak_points": [{"chapter": "高频章", "wrong": 2}],
    }
    alloc = compute_allocation(prediction, evaluation, total_hours=100)
    hours = {a.chapter: a.hours for a in alloc}
    assert hours["高频章"] > hours["冷门章"], hours
    hot = next(a for a in alloc if a.chapter == "高频章")
    assert hot.mastery == 0.0
    assert hot.priority == "高"
    assert abs(sum(hours.values()) - 100) < 1.0, sum(hours.values())
    print("✅ test_allocation_weights_weak_and_hot_chapters")


def test_allocation_without_prediction_still_works():
    from src.agents.planner import compute_allocation

    alloc = compute_allocation(None, None, total_hours=60,
                               candidate_chapters=["第一章", "第二章"])
    assert len(alloc) == 2
    assert abs(sum(a.hours for a in alloc) - 60) < 1.0
    print("✅ test_allocation_without_prediction_still_works")


# ======================================================================
# 6. 渠道/检索工具
# ======================================================================
def test_retriever_tokenizer_handles_chinese_without_jieba():
    """
    无 jieba 时必须退化为 bigram/trigram，而不是把整句当一个 token。
    旧实现 `re.findall(r'[\\u4e00-\\u9fa5a-zA-Z]+', q)` 就是后者，
    导致关键词检索形同虚设。
    """
    from src.loaders.rag.retriever import tokenize

    toks = tokenize("网络计划关键线路")
    assert len(toks) > 3, toks
    assert any(len(t) == 2 for t in toks)
    print("✅ test_retriever_tokenizer_handles_chinese_without_jieba")


def test_bm25_ranks_relevant_first():
    from src.loaders.rag.retriever import BM25Index

    idx = BM25Index()
    idx.add("d1", "关键线路是网络计划中总持续时间最长的线路，其总时差为零。",
            title_text="网络计划")
    idx.add("d2", "混凝土强度等级应按立方体抗压强度标准值确定。",
            title_text="混凝土")
    idx.add("d3", "施工成本偏差分析可采用挣值法，计算费用偏差与进度偏差。",
            title_text="成本控制")
    idx.finalize()
    hits = idx.search("网络计划关键线路总时差", top_k=3)
    assert hits, "BM25 应能召回结果"
    assert hits[0][0] == "d1", hits
    print("✅ test_bm25_ranks_relevant_first")


def test_certificate_registry_and_inference():
    from src.certificates import get_certificate, infer_from_filename, resolve

    cert, subj = resolve("一建", "管理")
    assert cert.id == "yijian" and subj.id == "management"
    cert2, subj2 = resolve("二级建造师", "法规")
    assert cert2.id == "erjian"
    # 不同证书的同名科目必须落在不同目录（数据库隔离的关键）
    from config import Config

    p1 = Config.textbook_chunks_path("yijian", "management")
    p2 = Config.textbook_chunks_path("erjian", "management")
    assert p1 != p2, "不同证书的同名科目不能共用数据路径"
    c, s = infer_from_filename("一建机电历年真题.docx")
    assert c.id == "yijian" and s.id == "mechanics"
    c, s = infer_from_filename("造价管理教材.docx")
    assert c.id == "zaojia"
    assert get_certificate("一消").id == "xiaofang"
    print("✅ test_certificate_registry_and_inference")


def test_unknown_certificate_raises_with_hint():
    from src.certificates import get_certificate

    try:
        get_certificate("不存在的证书")
    except ValueError as exc:
        assert "可用" in str(exc)
    else:
        raise AssertionError("未知证书应抛出 ValueError")
    print("✅ test_unknown_certificate_raises_with_hint")


# ======================================================================
def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    print("=" * 70)
    print(f"运行 {len(tests)} 个测试")
    print("=" * 70)
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    print("=" * 70)
    print(f"通过 {passed} / {len(tests)}，失败 {failed}")
    print("=" * 70)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
