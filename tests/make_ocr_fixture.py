r"""
生成 OCR 测试样本（图片型 PDF，模拟扫描件）

用途：`tests/test_extraction.py` 中与扫描件判定、OCR 链路、
以及**扫描件表格结构还原**相关的用例需要真实图像输入。
该文件按需生成，不纳入版本库。

用法：
    .\.venv\Scripts\python.exe tests\make_ocr_fixture.py

生成物（均在 _ocr_fixture/ 下）：
    page1.png        有边框表格页（含页眉/页码/噪点）
    page2.png        无边框表格页（考察空白通道检测）
    scanned.pdf      由上面两页合成的 PDF（无文本层）
    bordered.png     仅表格区域（含边框），便于快速单测
    borderless.png   仅无边框表格区域
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_ocr_fixture"

BODY_LINES = [
    "金属材料分为黑色金属和有色金属两大类。",
    "黑色金属主要是指铁和铁的合金，如钢、生铁等。",
    "有色金属是指除黑色金属以外的金属及其合金。",
    "",
    "常用金属材料的性能包括：",
    "（1）力学性能：强度、塑性、硬度、韧性等；",
    "（2）工艺性能：铸造性、锻压性、焊接性、切削加工性；",
    "（3）物理性能与化学性能。",
]
TABLE_ROWS = [
    ["指标", "符号", "单位"],
    ["抗拉强度", "Rm", "MPa"],
    ["屈服强度", "ReL", "MPa"],
    ["断后伸长率", "A", "%"],
]


def find_cjk_font() -> str:
    for p in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(p).exists():
            return p
    raise FileNotFoundError(
        "未找到中文字体。请安装中文字体，或把字体路径加入 find_cjk_font()。"
    )


def _fonts():
    from PIL import ImageFont

    fp = find_cjk_font()
    return (
        ImageFont.truetype(fp, 40),
        ImageFont.truetype(fp, 30),
        ImageFont.truetype(fp, 24),
    )


def _noise(img, count: int = 4000, seed: int = 7):
    """加轻微噪点，模拟扫描质量"""
    random.seed(seed)
    w, h = img.size
    px = img.load()
    for _ in range(count):
        x, y = random.randrange(w), random.randrange(h)
        px[x, y] = (random.randrange(120, 200),) * 3
    return img


def build_page1():
    """有边框表格 + 页眉 + 页码"""
    from PIL import Image, ImageDraw

    f_title, f_body, f_small = _fonts()
    width, height = 1654, 2339  # A4 @200dpi
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    y = 60
    draw.text((80, y), "50  第1篇  机电工程技术", font=f_small, fill="black")
    y += 70
    draw.text((80, y), "第1章  机电工程常用材料与设备", font=f_title, fill="black")
    y += 90
    for line in BODY_LINES:
        draw.text((80, y), line, font=f_body, fill="black")
        y += 52

    y += 20
    draw.text((80, y), "表1.1-1  常用金属材料的力学性能指标", font=f_small, fill="black")
    y += 50
    col_x, row_h = [80, 480, 880], 46
    for r, row in enumerate(TABLE_ROWS):
        for c, cell in enumerate(row):
            draw.rectangle(
                [col_x[c], y + r * row_h, col_x[c] + 400, y + (r + 1) * row_h],
                outline="black",
            )
            draw.text((col_x[c] + 12, y + r * row_h + 8), cell, font=f_small, fill="black")

    draw.text((width // 2 - 40, height - 90), "- 50 -", font=f_small, fill="black")
    return _noise(img)


def build_page2():
    """无边框表格（仅靠空白分隔），检验空白通道检测"""
    from PIL import Image, ImageDraw

    _f_title, f_body, f_small = _fonts()
    width, height = 1654, 2339
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    y = 80
    draw.text((80, y), "表2.1-1  施工进度计划主要参数", font=f_small, fill="black")
    y += 70
    # 无边框：只靠列间距分隔
    col_x = [80, 560, 1040]
    rows = [
        ["工作名称", "持续时间", "紧后工作"],
        ["场地平整", "3天", "基础施工"],
        ["基础施工", "5天", "主体施工"],
        ["主体施工", "12天", "砌筑施工"],
        ["砌筑施工", "4天", "屋面施工"],
    ]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            draw.text((col_x[c], y + r * 60), cell, font=f_body, fill="black")

    draw.text((width // 2 - 40, height - 90), "- 51 -", font=f_small, fill="black")
    return _noise(img, count=3000, seed=11)


def build_bordered_only():
    """仅表格区域（含边框），便于快速单测"""
    from PIL import Image, ImageDraw

    _f_title, _f_body, f_small = _fonts()
    img = Image.new("RGB", (1300, 260), "white")
    draw = ImageDraw.Draw(img)
    col_x, row_h = [10, 410, 810], 50
    for r, row in enumerate(TABLE_ROWS):
        for c, cell in enumerate(row):
            draw.rectangle(
                [col_x[c], 10 + r * row_h, col_x[c] + 400, 10 + (r + 1) * row_h],
                outline="black",
            )
            draw.text(
                (col_x[c] + 12, 10 + r * row_h + 10), cell, font=f_small, fill="black"
            )
    return img


def build_borderless_only():
    """仅无边框表格区域"""
    from PIL import Image, ImageDraw

    _f_title, f_body, _f_small = _fonts()
    img = Image.new("RGB", (1300, 320), "white")
    draw = ImageDraw.Draw(img)
    col_x = [10, 500, 950]
    rows = [
        ["工作名称", "持续时间", "紧后工作"],
        ["场地平整", "3天", "基础施工"],
        ["基础施工", "5天", "主体施工"],
        ["主体施工", "12天", "砌筑施工"],
    ]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            draw.text((col_x[c], 20 + r * 60), cell, font=f_body, fill="black")
    return img


def main() -> int:
    OUT.mkdir(exist_ok=True)
    pages = []

    for name, builder in (
        ("page1.png", build_page1),
        ("page2.png", build_page2),
        ("bordered.png", build_bordered_only),
        ("borderless.png", build_borderless_only),
    ):
        img = builder()
        path = OUT / name
        img.save(path)
        print(f"✅ {name:16s} {img.size}  {path.stat().st_size} bytes")
        if name.startswith("page"):
            pages.append(img)

    pdf = OUT / "scanned.pdf"
    first, rest = pages[0], pages[1:]
    first.convert("RGB").save(
        pdf,
        "PDF",
        resolution=200,
        save_all=True,
        append_images=[p.convert("RGB") for p in rest],
    )
    print(
        f"✅ {'scanned.pdf':16s} {len(pages)} 页  {pdf.stat().st_size} bytes（无文本层）"
    )

    # 真实链路自检
    sys.path.insert(0, str(ROOT))
    from src.loaders.ocr_loader import ocr_available
    from src.loaders.table_structurer import structure_table
    from src.loaders.universal_loader import load_document, probe_document

    ok, why = ocr_available()
    print(f"\nOCR 可用：{ok} — {why}")
    info = probe_document(str(pdf))
    print(
        f"预检：kind={info.get('kind')} pages={info.get('pages')} "
        f"is_scanned={info.get('is_scanned')}"
    )

    for name in ("bordered.png", "borderless.png"):
        st = structure_table(OUT / name)
        print(f"\n【{name}】method={st.method} {st.n_rows}x{st.n_cols}")
        print(st.to_markdown() or "（未识别出表格）")

    if ok:
        text = load_document(str(pdf))
        print(f"\n完整 OCR 文本 {len(text)} 字符，识别到 {text.count('[表格]')} 个表格")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
