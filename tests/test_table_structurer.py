"""
扫描件表格结构还原测试

为什么需要这组测试
------------------
扫描版 PDF 没有文本层，pdfplumber 在它上面**什么都取不到**
（实测 extract_text 为空、find_tables 为 0、lines/rects/curves 全为 0）。
若不专门做结构还原，OCR 出来的表格会变成
    "指标 符号 单位 抗拉强度 Rm MPa 屈服强度 ReL MPa"
这样一串无法区分行列的文字，模型回答"抗拉强度的单位"时必然串行。

因此这里对**行列归位**做硬断言，而不只是"能跑出文字"。

样本由 tests/make_ocr_fixture.py 生成（图片型 PDF，无文本层）。
缺失样本时相关用例会跳过，不影响其余测试。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.loaders.table_structurer import (  # noqa: E402
    INK_THRESHOLD,
    TableStructure,
    Word,
    _boundaries_from_gaps,
    _cluster_line_segments,
    _solid_run,
    _to_gray_array,
    detect_table_region,
    detect_whitespace_gaps,
    detect_h_lines,
    detect_v_lines,
    structure_table,
    words_to_grid,
)

FIX = Path("_ocr_fixture")


def _skip(name: str) -> bool:
    if not (FIX / name).exists():
        print(f"⏭️  跳过（缺少 _ocr_fixture/{name}，先运行 tests/make_ocr_fixture.py）")
        return True
    return False


# ======================================================================
# 1. 纯算法单元（不依赖 OCR）
# ======================================================================
def test_solid_run_ignores_text_glyph_gaps():
    """
    `_solid_run` 必须能区分"实心表格线"与"由文字连成的假长线"。

    构造：一段中间有 8px 缺口的墨迹（模拟字距），
    常规"最长连续段"会把它切断，而允许小缺口的 `_solid_run` 能跨越；
    但缺口超过阈值时又必须断开，否则正文会被误判为表格线。
    """
    # 小缺口（<=3）：应视为连续
    small = np.array([1] * 100 + [0] * 3 + [1] * 100, dtype=np.uint8)
    s, e = _solid_run(small, max_gap=3, min_len=50)
    assert (s, e) == (0, 202), (s, e)

    # 大缺口（>=8，模拟字距）：必须断开
    big = np.array([1] * 100 + [0] * 8 + [1] * 100, dtype=np.uint8)
    s2, e2 = _solid_run(big, max_gap=3, min_len=50)
    assert (e2 - s2 + 1) == 100, (s2, e2)

    # 过短：返回空
    tiny = np.array([1] * 10, dtype=np.uint8)
    assert _solid_run(tiny, max_gap=3, min_len=20) == (0, -1)
    print("✅ test_solid_run_ignores_text_glyph_gaps")


def test_line_cluster_merges_nearby_and_unions_span():
    """相近的线应合并，跨度取并集（粗线会让同一根线产生多行墨迹）"""
    segs = [(100, 10, 200), (102, 12, 198), (300, 10, 200)]
    out = _cluster_line_segments(segs, tol=6)
    assert len(out) == 2, out
    assert out[0][0] == 101 and out[0][1] == 10 and out[0][2] == 200, out[0]
    print("✅ test_line_cluster_merges_nearby_and_unions_span")


def test_boundaries_from_gaps():
    gaps = [(100, 120), (300, 320)]
    out = _boundaries_from_gaps(gaps, (0, 400))
    assert out[0] == 0 and out[-1] == 400, out
    assert 110 in out and 310 in out, out
    print("✅ test_boundaries_from_gaps")


def test_words_to_grid_places_by_center_and_rejects_outside():
    """
    词按中心归位；**线框外的词必须被排除**。

    这是一个真实踩过的坑：早先 `find_band` 对越界坐标兜底成 0，
    于是表格上方整页正文都被塞进第 1 行，输出的第一格变成整页文字。
    """
    h_lines = [100, 200, 300]
    v_lines = [0, 100, 200]
    words = [
        Word("表头1", 10, 110, 30, 20),
        Word("表头2", 110, 110, 30, 20),
        Word("行2A", 10, 210, 30, 20),
        Word("行2B", 110, 210, 30, 20),
        Word("表格上方正文", 10, 10, 40, 20),   # 必须被排除
        Word("表格下方正文", 10, 400, 40, 20),  # 必须被排除
    ]
    rows = words_to_grid(words, h_lines, v_lines)
    assert rows[0][0] == "表头1" and rows[0][1] == "表头2", rows
    assert rows[1][0] == "行2A" and rows[1][1] == "行2B", rows
    flat = " ".join(" ".join(r) for r in rows)
    assert "表格上方正文" not in flat, flat
    assert "表格下方正文" not in flat, flat
    print("✅ test_words_to_grid_places_by_center_and_rejects_outside")


def test_detect_whitespace_gaps_finds_column_channels():
    """空白通道检测：两列文字之间的空隙应被识别为列分隔"""
    words = [
        Word("AAA", 0, 0, 30, 10),
        Word("BBB", 0, 20, 30, 10),
        Word("CCC", 100, 0, 30, 10),
        Word("DDD", 100, 20, 30, 10),
    ]
    gaps = detect_whitespace_gaps(words, 200, "x", min_gap=10)
    assert gaps, "应能找到列间空白通道"
    assert any(s >= 30 and e <= 100 for s, e in gaps), gaps
    print("✅ test_detect_whitespace_gaps_finds_column_channels")


def test_table_structure_ok_and_markdown():
    st = TableStructure(
        rows=[["指标", "单位"], ["抗拉强度", "MPa"]], n_rows=2, n_cols=2
    )
    assert st.ok
    md = st.to_markdown()
    assert md.startswith("| 指标 | 单位 |")
    assert "|---|---|" in md, md
    assert "| 抗拉强度 | MPa |" in md

    empty = TableStructure()
    assert not empty.ok
    assert empty.to_markdown() == ""
    print("✅ test_table_structure_ok_and_markdown")


# ======================================================================
# 2. 线检测 / 区域定位（依赖生成的样本图）
# ======================================================================
def test_detect_table_region_excludes_body_text():
    """
    表格区域定位必须**只框住表格**，不能把上方正文一起框进来。

    判据是"横线跨度一致"：正文行的长墨迹段跨度互不相同，
    不会与表格边框归为一组。
    """
    if _skip("page1.png"):
        return
    arr = _to_gray_array(FIX / "page1.png")
    binary = (arr < INK_THRESHOLD).astype(np.uint8)
    region = detect_table_region(binary)
    assert region is not None, "应能定位到表格区域"
    # 样本中表格在 y≈706-890；正文在其上方
    assert region["top"] >= 600, region
    assert region["bottom"] <= 1000, region
    # 左右界应接近表格实际宽度（80~1280），而不是整页 0~1654
    assert region["left"] >= 40 and region["right"] <= 1350, region
    print(f"✅ test_detect_table_region_excludes_body_text（{region}）")


def test_detect_lines_on_bordered_table():
    if _skip("bordered.png"):
        return
    arr = _to_gray_array(FIX / "bordered.png")
    binary = (arr < INK_THRESHOLD).astype(np.uint8)
    h = detect_h_lines(binary)
    v = detect_v_lines(binary)
    # 样本为 4 行 3 列的带边框表格 -> 5 条横线、4 条竖线
    assert len(h) >= 5, h
    assert len(v) >= 4, v
    print(f"✅ test_detect_lines_on_bordered_table（h={len(h)} v={len(v)}）")


# ======================================================================
# 3. 端到端结构还原（含真实 OCR）
# ======================================================================
def _assert_quality_table(st: TableStructure) -> None:
    """校验还原出的表格在行列上是对的"""
    assert st.ok, f"未识别出表格: method={st.method}"
    assert st.n_rows == 4 and st.n_cols == 3, (st.n_rows, st.n_cols)
    header = st.rows[0]
    # 表头三列的语义必须正确且顺序不变
    assert "指标" in header[0], header
    assert "符号" in header[1], header
    assert "单位" in header[2], header
    # 每一行都必须是"名称 | 符号 | 单位"的对应关系，不能串行
    units = {r[2].strip() for r in st.rows[1:]}
    assert "MPa" in units and "%" in units, st.rows
    symbols = {r[1].strip() for r in st.rows[1:]}
    assert any("Rm" in s for s in symbols), st.rows
    assert any("ReL" in s for s in symbols), st.rows


def test_bordered_table_structure_end_to_end():
    """有边框表格：默认 cells 模式应完整还原行列"""
    if _skip("bordered.png"):
        return
    st = structure_table(FIX / "bordered.png")
    assert st.method.startswith("lines"), st.method
    _assert_quality_table(st)
    md = st.to_markdown()
    assert md.count("|") >= 4 * 4, md
    print("✅ test_bordered_table_structure_end_to_end")
    print("    " + md.replace("\n", "\n    "))


def test_borderless_table_structure_end_to_end():
    """无边框表格：空白通道检测也应还原出行列"""
    if _skip("borderless.png"):
        return
    st = structure_table(FIX / "borderless.png")
    assert st.ok, f"无边框表格未识别: method={st.method}"
    assert st.n_cols >= 2, (st.n_rows, st.n_cols)
    # 第一列应是工作名称，不能把"持续时间"混进第一列
    first_col = " ".join(r[0] for r in st.rows)
    assert "场地平整" in first_col, st.rows
    assert "持续时间" not in first_col, first_col
    print(f"✅ test_borderless_table_structure_end_to_end（{st.method} "
          f"{st.n_rows}x{st.n_cols}）")


def test_words_mode_is_faster_than_cells_mode():
    """两种模式都应能出结果；cells 更准但更慢（这里只验证都可用）"""
    if _skip("bordered.png"):
        return
    st_words = structure_table(FIX / "bordered.png", mode="words")
    st_cells = structure_table(FIX / "bordered.png", mode="cells")
    assert st_words.ok and st_cells.ok, (st_words.method, st_cells.method)
    # cells 模式对中文更准：它应能完整识别表头
    assert "指标" in st_cells.rows[0][0], st_cells.rows[0]
    print("✅ test_words_mode_is_faster_than_cells_mode")


# ======================================================================
# 4. 与 OCR 链路集成
# ======================================================================
def test_scanned_pdf_pipeline_emits_markdown_tables():
    """扫描件全链路：应输出 [表格] 标记，且表格含分隔行"""
    if _skip("scanned.pdf"):
        return
    from src.loaders.ocr_loader import ocr_available, ocr_pdf

    ok, why = ocr_available()
    if not ok:
        print(f"⏭️  跳过（OCR 不可用：{why}）")
        return

    r = ocr_pdf(FIX / "scanned.pdf", use_cache=False)
    assert r.get("text"), "OCR 应产出文本"
    assert "[表格]" in r["text"], r["text"][:200]
    # Markdown 表格的分隔行必须存在，否则表格结构不成立。
    # 曾经被"乱码判定"误删（分隔行只由 | 和 - 组成）。
    assert "|---|---|" in r["text"], "表格分隔行缺失"
    tables = r.get("tables") or []
    assert tables, "应记录表格元信息"
    assert all(t["n_rows"] >= 2 and t["n_cols"] >= 2 for t in tables), tables
    print(f"✅ test_scanned_pdf_pipeline_emits_markdown_tables（{len(tables)} 个表格）")


def test_full_width_half_width_page_downscaled():
    """
    鲁棒性：把样本缩小到 50% 仍应识别出表格结构。

    扫描件的实际分辨率差异很大（150–600dpi），
    用相对比例与相对坐标的设计应当对这些变化不敏感。
    """
    if _skip("bordered.png"):
        return
    from PIL import Image

    img = Image.open(FIX / "bordered.png")
    small = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    st = structure_table(small, mode="cells")
    assert st.ok, f"降采样后未识别出表格: method={st.method}"
    assert st.n_rows == 4, st.n_rows
    print("✅ test_full_width_half_width_page_downscaled")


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
    print(f"\n表格结构测试：通过 {passed} / {len(tests)}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
