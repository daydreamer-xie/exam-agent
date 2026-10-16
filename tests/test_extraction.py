"""
文档提取质量测试：结构保留、去噪、OCR 判定、分块完整性

这些是"数据库内容相关性"的回归防线：
表格与图片若在提取/分块中被破坏，检索与回答都会失去上下文，
但这类问题不会报错，只会静默降低质量 —— 因此必须有硬断言。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loaders.doc_cleaner import (  # noqa: E402
    clean_document_text,
    despace_cjk,
    detect_repeated_watermarks,
    garbage_score,
    is_garbage,
    is_navigation_line,
    is_watermark_line,
    strip_page_numbers,
    summarize_stats,
)


# ======================================================================
# 1. 段落内联标注拆分（问题3 的根因）
# ======================================================================
def test_split_inline_tags_keeps_question_number():
    from src.loaders.docx_parser import split_inline_tags

    raw = "1.题干内容（）。 A. 甲 B. 乙 C. 丙 D. 丁【答案】B【解析】因为…"
    out = split_inline_tags(raw)
    lines = [l for l in out.split("\n") if l.strip()]
    assert lines[0].startswith("1."), lines
    assert any(l.startswith("【答案】") for l in lines), lines
    assert any(l.startswith("【解析】") for l in lines), lines

    # 端到端：内联答案的原始排版必须能解析出完整题目
    from src.loaders.exam_loader import parse_questions_from_text

    qs = parse_questions_from_text(out, "管理", "yijian", "management", "t.docx")
    assert len(qs) == 1, f"应解析出 1 道题，实际 {len(qs)}"
    assert len(qs[0]["options"]) == 4, qs[0]["options"]
    assert qs[0]["answer"] == "B", qs[0]["answer"]
    print("✅ test_split_inline_tags_keeps_question_number")


def test_many_inline_answered_questions_all_parsed():
    """500 道内联答案的题不能只解析出 3 道（旧实现的实际表现）"""
    from src.loaders.exam_loader import parse_questions_from_text

    blocks = []
    for i in range(1, 51):
        blocks.append(
            f"{i}.第{i}题题干正确的是（）。 A. 甲{i} B. 乙{i} C. 丙{i} D. 丁{i}"
            f"【答案】{'ABCD'[i % 4]} 【解析】解析{i}。"
        )
    text = "2025年真题\n一、单项选择题\n" + "\n".join(blocks)
    from src.loaders.docx_parser import split_inline_tags

    qs = parse_questions_from_text(
        split_inline_tags(text), "管理", "yijian", "management", "t.docx"
    )
    assert len(qs) == 50, f"应解析出 50 道题，实际 {len(qs)}"
    assert all(q["options"] for q in qs), "每题都应有选项"
    assert all(q["answer"] for q in qs), "每题都应有答案"
    print("✅ test_many_inline_answered_questions_all_parsed")


# ======================================================================
# 2. 合并单元格表格
# ======================================================================
def test_table_merged_cells_width_consistent():
    """横向合并的表头不能比数据行少列（否则表格错位）"""
    from src.loaders.docx_parser import table_to_markdown

    # 用真实的教材表格验证（若数据存在）
    p = Path("data/raw/教材/一建管理教材.docx")
    if not p.exists():
        print("⏭️  跳过（无教材文件）")
        return
    from docx import Document

    d = Document(str(p))
    assert d.tables, "教材应含表格"
    checked = 0
    for t in d.tables[:8]:
        md = table_to_markdown(t)
        if not md:
            continue
        rows = [l for l in md.split("\n") if l.startswith("|")]
        widths = {l.count("|") for l in rows}
        assert len(widths) == 1, f"表格各行分隔符数不一致（列错位）: {widths}"
        checked += 1
    assert checked > 0, "应至少校验到一个表格"
    print(f"✅ test_table_merged_cells_width_consistent（校验 {checked} 个表格）")


def test_table_kept_intact_in_chunk():
    """表格必须整体落在同一个块里，不能被切开"""
    from src.loaders.textbook_loader import chunk_paragraphs

    big_table = "[表格] 表1.1-1 测试表\n" + "\n".join(
        f"| {i} | 项目{i} | {i*10}% |" for i in range(60)
    )
    paras = ["前置说明文字。" * 20, big_table, "后续说明文字。" * 20]
    chunks = chunk_paragraphs(
        paras, chunk_size=300, overlap=50, kinds=["text", "table", "text"]
    )
    assert chunks, "应产生分块"
    # 表格首行与末行必须落在同一个块里（整体不被切开）
    found = [
        c for c in chunks
        if "| 59 | 项目59 | 590% |" in c["text"] and "[表格]" in c["text"]
    ]
    assert found, "表格必须在同一块内保持完整"
    assert any("table" in c["block_types"] for c in chunks), chunks
    print("✅ test_table_kept_intact_in_chunk")


def test_image_marker_preserved_in_chunk():
    """图片占位必须是不可分单元，且块类型被标记"""
    from src.loaders.textbook_loader import chunk_paragraphs

    paras = ["正文。" * 50, "[图片] 图4.3-7 双代号网络计划", "正文。" * 50]
    chunks = chunk_paragraphs(paras, chunk_size=200, overlap=40,
                              kinds=["text", "image", "text"])
    assert any("image" in c["block_types"] for c in chunks), chunks
    assert any("[图片]" in c["text"] for c in chunks)
    print("✅ test_image_marker_preserved_in_chunk")


# ======================================================================
# 3. 去噪
# ======================================================================
def test_watermark_removed():
    for s in ["扫描全能王", "第1页 共20页", "关注公众号获取更多资料",
              "版权所有 侵权必究", "www.example.com", "- 12 -"]:
        assert is_watermark_line(s), f"未识别为水印: {s!r}"
    # 正文不能误判
    for s in ["工程网络计划技术是一种动态控制方法。", "水泥项目最低资本金比例为35%。"]:
        assert not is_watermark_line(s), f"正文被误判为水印: {s!r}"
    print("✅ test_watermark_removed")


def test_navigation_line_only_removes_page_headers():
    # 篇级页眉与续页标记应删
    assert is_navigation_line("第1篇 机电工程技术")
    assert is_navigation_line("第 1 篇 机电 工程技术")
    assert is_navigation_line("续表")
    # 真正的章标题必须保留
    assert not is_navigation_line("第3章 建设工程进度管理")
    assert not is_navigation_line("第1章 建设工程基本法律知识")
    assert not is_navigation_line("本章小结")
    print("✅ test_navigation_line_only_removes_page_headers")


def test_numeric_content_not_damaged():
    """行尾数字是正文内容，绝不能被当页码删掉"""
    for s in ["水泥项目最低资本金比例为 35%", "成本降低率 3% 3.5%",
              "| 1 | 城市轨道交通项目 | 20% |", "持续时间为 20 天"]:
        assert strip_page_numbers(s) == s, f"正文数字被删: {s!r} -> {strip_page_numbers(s)!r}"
    # 行首与篇名绑定的页码应被去掉
    assert strip_page_numbers("50 第1篇 机电工程技术") == "第1篇 机电工程技术"
    print("✅ test_numeric_content_not_damaged")


def test_garbage_detection():
    assert is_garbage("．，，))(( ！！！ ??????")
    assert is_garbage("\ufffd\ufffd\ufffd\ufffd")
    assert is_garbage("QWERTYUIOPASDFGHJKLZXCVBNMqwertyuiop1234567890abcd+/=")
    # 正常中文与英文不能误判
    assert not is_garbage("工程网络计划技术是一种动态控制方法。")
    assert not is_garbage("GB/T 5185—2005 焊接方法标准号")
    assert garbage_score("工程网络计划技术") < 0.3
    print("✅ test_garbage_detection")


def test_document_level_clean_is_auditable():
    demo = """扫描全能王
50 第1篇 机电工程技术
第3章 成本管理
    成本计划是开展成本控制和分析的基础。
．，，))(( ！！！ ??????
第1页 共20页
    成本计划是开展成本控制和分析的基础。
关注公众号获取更多资料
延续表
成本降低率 3% 3.5%
"""
    out = clean_document_text(demo)
    text = out["text"]
    assert "扫描全能王" not in text
    assert "关注公众号" not in text
    assert "第1篇" not in text
    assert "第3章 成本管理" in text, "章标题被误删"
    assert "3.5%" in text, "正文数字被误删"
    # 统计可审计
    st = out["stats"]
    assert st["input_lines"] > st["output_lines"]
    assert st["watermark_removed"] >= 2
    assert "行" in summarize_stats(st)
    print("✅ test_document_level_clean_is_auditable")


def test_repeated_watermark_detection():
    """
    反复出现在页首/页尾的同一行应被识别为水印。

    构造：每 11 行一个循环，首行都是"扫描全能王"（水印关键词），
    文档足够长（>20 行）以触发"全篇重复"判定。
    """
    lines = []
    for _ in range(5):
        lines.append("扫描全能王")
        lines.extend(f"正文内容{i}" for i in range(10))
    wm = detect_repeated_watermarks(lines, min_repeats=3, min_ratio=0.05)
    assert "扫描全能王" in wm, wm
    assert not any("正文内容" in w for w in wm), wm

    # 纯边窗检测：短文档里首尾重复且无关键词的行也应识别
    short = ["页眉文字"] + [f"内容{i}" for i in range(40)] + ["页眉文字"]
    wm2 = detect_repeated_watermarks(short, min_repeats=2, min_ratio=0.02)
    assert "页眉文字" in wm2, wm2
    print("✅ test_repeated_watermark_detection")


# ======================================================================
# 4. OCR 相关（不实际调用 OCR，只验证判定与文本归一化）
# ======================================================================
def test_ocr_despace_cjk():
    assert despace_cjk("机 电工 程 常 用 材料") == "机电工程常用材料"
    assert despace_cjk("第 1 篇 机电 工程 技术") == "第1篇机电工程技术"
    # 英文缩写与数值不能被粘连
    assert despace_cjk("抗拉强度 Rm 为 400 MPa") == "抗拉强度 Rm 为 400 MPa"
    assert despace_cjk("") == ""
    print("✅ test_ocr_despace_cjk")


def test_ocr_availability_check_returns_actionable_message():
    from src.loaders.ocr_loader import find_poppler, find_tesseract, ocr_available

    ok, msg = ocr_available()
    assert isinstance(ok, bool)
    assert msg, "必须给出说明"
    if not ok:
        # 不可用时必须告诉用户怎么修
        assert ("pip install" in msg) or ("TESSERACT_CMD" in msg) or ("POPPLER_PATH" in msg)
    else:
        assert find_tesseract()
    print(f"✅ test_ocr_availability_check_returns_actionable_message（{ok}）")


def test_scanned_pdf_decision_threshold():
    """无文本层的 PDF 必须被判定为扫描件"""
    from src.loaders.universal_loader import _load_pdf_text_layer

    p = Path("_ocr_fixture/scanned.pdf")
    if not p.exists():
        print("⏭️  跳过（无扫描件样本）")
        return
    text, pages = _load_pdf_text_layer(str(p))
    assert pages >= 1
    assert len(text.strip()) < 40, "图片型 PDF 不应有文本层"
    print("✅ test_scanned_pdf_decision_threshold")


def test_probe_document_reports_scanned():
    from src.loaders.universal_loader import probe_document

    p = Path("_ocr_fixture/scanned.pdf")
    if not p.exists():
        print("⏭️  跳过（无扫描件样本）")
        return
    info = probe_document(str(p))
    assert info["kind"] == "pdf"
    assert info["is_scanned"] is True, info
    assert "ocr_available" in info
    print("✅ test_probe_document_reports_scanned")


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
    print(f"\n提取测试：通过 {passed} / {len(tests)}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
