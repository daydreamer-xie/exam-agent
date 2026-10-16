# src/loaders/docx_parser.py
"""
结构化 docx 解析（按正文顺序保留段落 / 表格 / 图片）

为什么必须"按顺序"：旧实现先遍历所有段落、再把所有表格拼到文末，
导致表格与它的说明文字、以及"见下表"这类指代完全脱节 ——
检索时命中的是孤立表格，回答时无法与题干关联。

本模块：
  1. 遍历 body 的 XML 子元素，严格按文档顺序产出 段落/表格/图片；
  2. 表格转成可读的 Markdown 风格，并合并 docx 因合并单元格产生的重复列；
  3. 图片以 `[图片]` 占位并**锚定在它所在段落**，
     同时抓取相邻的图题（"图4.3-7 …"）作为图片描述，
     这样"看图题"在库中仍可被检索到、并在回答时提示需结合原图；
  4. 段落内的 `【答案】/【解析】` 等标签在**文本层面**先按标记拆行，
     因为原始文档常把它们内联在同一段：
        "1.题干（）。 A. 甲 B. 乙【答案】B 【解析】…"
     不拆行的话，解析器会先命中"答案行"分支而丢弃该题号，
     实测导致 500 道题只剩 3 道。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from docx import Document
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 需要在段落内单独成行的标记
_INLINE_SPLIT_TAGS = (
    "【答案】", "【参考答案】", "【正确答案】",
    "【解析】", "【答案解析】", "【答案解析】",
    "【问题】", "【背景资料】", "【案例",
)

_W_DRAWING = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
_A_BLIP = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
_V_IMAGEDATA = "{urn:schemas-microsoft-com:vml}imagedata"
_W_OBJECT = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}object"
# 文本框内容：里面的"图形"是文本框自己的装饰，不是正文插图
_TXBX_CONTENT = (
    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}txbxContent"
)

# 图题：图4.3-7 / 表1.1-1 / 图 4-1
_CAPTION_RE = re.compile(r"^\s*(图|表)\s*\d+(?:[.\-]\d+)*\s*\S*")
_TABLE_MARKER_RE = re.compile(r"^\s*表\s*\d+(?:[.\-]\d+)*")

# 小于该字节数的图片视为装饰性图标/项目符号，不生成 [图片] 标记，
# 否则库里会塞满无意义的占位（实测教材里最小图片仅 108B）。
_MIN_IMAGE_BYTES = 3000


def split_inline_tags(text: str) -> str:
    """
    把段落内联的标注拆成独立行。

        "1.题干（）。A. 甲 B. 乙【答案】B【解析】因为…"
      -> "1.题干（）。A. 甲 B. 乙\n【答案】B\n【解析】因为…"

    这样解析器的"答案/解析"分支不会吞掉题号。
    """
    if not text:
        return ""
    s = text
    for tag in _INLINE_SPLIT_TAGS:
        # 只在标记出现且其前面已有内容时才拆行，避免行首标记产生空行
        s = re.sub(r"(?<=\S)\s*" + re.escape(tag), "\n" + tag, s)
    return s


def _has_textbox_ancestor(el) -> bool:
    """元素是否位于文本框内部"""
    parent = el.getparent()
    while parent is not None:
        if parent.tag == _TXBX_CONTENT:
            return True
        parent = parent.getparent()
    return False


def _paragraph_images(para: DocxParagraph, doc: Document) -> List[Tuple[str, int]]:
    """
    取段落中的**顶层**插图，返回 [(rel_id, 字节数)]。

    必须排除文本框内部的 blip：文本框常承载大量细小图形，
    实测某教材 blip 总数 189 而实际媒体文件仅 187，
    且文本框内多是 "5"、"_ _ _" 这类碎片，作为"图片"入库毫无意义。
    """
    out: List[Tuple[str, int]] = []
    seen: set = set()
    p = para._p
    candidates = (
        p.findall(f".//{_A_BLIP}")
        + p.findall(f".//{_V_IMAGEDATA}")
        + p.findall(f".//{_W_OBJECT}")
    )
    for el in candidates:
        if _has_textbox_ancestor(el):
            continue
        # blip 用 embed 属性，imagedata 用 r:id，object 用 imagedata 子元素
        rel_id = (
            el.get(f"{{http://schemas.openxmlformats.org/officeDocument/2006/relationships}}embed")
            or el.get(f"{{http://schemas.openxmlformats.org/officeDocument/2006/relationships}}id")
            or el.get("r:id")
        )
        if not rel_id and el.tag == _W_OBJECT:
            inner = el.findall(f".//{_V_IMAGEDATA}")
            if inner:
                rel_id = inner[0].get(
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                )
        if not rel_id or rel_id in seen:
            continue
        seen.add(rel_id)
        size = 0
        try:
            part = doc.part.related_parts.get(rel_id)
            if part is not None:
                size = len(part.blob)
        except Exception:  # noqa: BLE001
            size = 0
        out.append((rel_id, size))
    return out


def _paragraph_has_image(para: DocxParagraph) -> bool:
    """段落是否含任何顶层插图（含小图标）"""
    p = para._p
    for el in p.findall(f".//{_A_BLIP}") + p.findall(f".//{_V_IMAGEDATA}"):
        if not _has_textbox_ancestor(el):
            return True
    return bool(p.findall(f".//{_W_DRAWING}inline") or p.findall(f".//{_W_DRAWING}anchor"))


def _clean_cell(text: str) -> str:
    """
    归一化单元格文本。

    必须把单元格内的换行压成空格：Word 里一个单元格可以有多段文本，
    若原样带入 Markdown，会把一行拆成多行，
    破坏 "|" 的行结构（实测某组织结构表因此出现分隔符数不一致）。
    同时转义 "|"，避免它被当成列分隔符。
    """
    if not text:
        return ""
    s = " ".join(str(text).split())
    return s.replace("|", "／")


def _row_cells(row) -> List[str]:
    """
    取一行的**真实**单元格文本，正确处理横向/纵向合并。

    依据实测的 docx 结构：
      - 横向合并（gridSpan=n）会让 row.cells 返回 n 个**共享同一个 tc 元素**
        的单元格（`c1._tc is c2._tc`），必须按 tc 身份去重，
        否则表头会多出一列、与数据行的列数不一致；
      - gridSpan 占位要用空串补齐，保证列对齐（表头跨列时后面留空）；
      - 纵向合并（vMerge=continue）在渲染阶段折叠。

    注意：不能简单"折叠相邻重复文本"，那样会误删真实重复值
    （例如两列都写 "20%"）。
    """
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    out: List[str] = []
    prev_tc = None
    for cell in row.cells:
        tc = cell._tc
        if tc is prev_tc:
            continue  # 同一 tc = 横向合并的重复返回
        prev_tc = tc
        out.append(_clean_cell(cell.text))
        # 按 gridSpan 补占位，使该行与其它行的列数一致
        tc_pr = tc.find(f"{W}tcPr")
        span = 1
        if tc_pr is not None:
            gs = tc_pr.find(f"{W}gridSpan")
            if gs is not None:
                try:
                    span = int(gs.get(f"{W}val") or 1)
                except (TypeError, ValueError):
                    span = 1
        out.extend([""] * (span - 1))
    return out


def table_to_markdown(table: DocxTable, max_rows: int = 200) -> str:
    """
    把 Word 表格转成 Markdown 风格文本（便于检索与阅读）。

    ⚠️ 这里**刻意不折叠**"与上一行相同的值"。
    实测教材里的 vMerge 标记并不可靠：同一个序号"1"在第 1–4 行
    每行都被标成 vMerge=restart（没有 continue），
    而"最低资本金比例 20%"在第 1–3 行也各自独立标注。
    若按"值相同就留空"折叠，这些真实数据会变成空单元格，
    模型读表时会丢失数值 —— 对考证场景而言，
    **数据完整性远比表格紧凑重要**，因此保留每个单元格的值。
    """
    rows: List[List[str]] = []
    for ri, row in enumerate(table.rows):
        if ri >= max_rows:
            rows.append(["…"])
            break
        rows.append(_row_cells(row))
    if not rows:
        return ""

    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""

    # 列宽取所有行的最大值（表头合并后可能比数据行窄）
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    lines = ["| " + " | ".join(rows[0]) + " |"]
    lines.append("|" + "---|" * width)
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def iter_docx_blocks(
    path: str | Path,
    min_image_bytes: int = _MIN_IMAGE_BYTES,
) -> Iterator[Tuple[str, str]]:
    """
    按文档顺序产出 (kind, text)，kind ∈ {text, table, image}。

    - text : 段落文本（已拆内联标注）
    - table: Markdown 化表格
    - image: 图片占位（含就近图题）；小于 min_image_bytes 的装饰图标不产出
    """
    doc = Document(str(path))
    body = doc.element.body
    pending_caption: Optional[str] = None
    last_emitted: Optional[str] = None

    def emit(kind: str, text: str) -> Iterator[Tuple[str, str]]:
        """
        产出块，并抑制"紧邻的完全相同图片标记"。

        实测教材里同一张结构图会连续占两个段落（正文版 + 备用版），
        图题相同，保留两行占位只会稀释检索信号。
        """
        nonlocal last_emitted
        if kind == "image" and text == last_emitted:
            return
        last_emitted = text
        yield kind, text

    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]

        if tag == "p":
            para = DocxParagraph(child, doc)
            text = para.text.strip()
            images = _paragraph_images(para, doc)

            if images:
                meaningful = [i for i in images if i[1] == 0 or i[1] >= min_image_bytes]
                caption = pending_caption or ""
                if text and _CAPTION_RE.match(text):
                    caption = text
                # 同一段落里可能有多个插图元素指向同一张图（内联+定位），
                # 按 rel_id 去重后再产出，避免同一条图题重复多行占位。
                seen_rels: set = set()
                for rel_id, _size in meaningful:
                    if rel_id in seen_rels:
                        continue
                    seen_rels.add(rel_id)
                    label = f"[图片] {caption}".strip() if caption else "[图片]"
                    yield from emit("image", label)
                if seen_rels:
                    pending_caption = None
                # 图片段若还有非图题的正文，继续保留
                if text and not _CAPTION_RE.match(text):
                    for part in split_inline_tags(text).split("\n"):
                        part = part.strip()
                        if part:
                            yield from emit("text", part)
                continue

            if not text:
                continue

            # 图题缓存：供紧随其后的图片使用（图题常在图片上方）
            if _CAPTION_RE.match(text) and len(text) <= 60:
                pending_caption = text

            for part in split_inline_tags(text).split("\n"):
                part = part.strip()
                if part:
                    yield from emit("text", part)

        elif tag == "tbl":
            table = DocxTable(child, doc)
            md = table_to_markdown(table)
            if md:
                header = pending_caption or ""
                caption = f" {header}" if header and _TABLE_MARKER_RE.match(header) else ""
                yield from emit("table", f"[表格]{caption}\n{md}")
                pending_caption = None


def extract_structured_text(
    path: str | Path,
    keep_tables: bool = True,
    keep_images: bool = True,
) -> str:
    """
    把 docx 提取为保留结构的纯文本。

    dedupe_blocks=True 时对**相邻完全相同**的文本块去重
    （docx 分页会把同一段落重复输出）。

    ⚠️ 这里刻意**不做全局去重**，只做"相邻完全相同块"去重：
       真题里 "【答案】B"、"【答案】C" 这类行会在不同题目中大量重复出现，
       全局去重会直接删掉这些答案行 —— 实测会让答案覆盖率从 100% 掉到 ~90%。
    """
    parts: List[str] = []
    prev: Optional[str] = None
    for kind, text in iter_docx_blocks(path):
        if kind == "table" and not keep_tables:
            continue
        if kind == "image" and not keep_images:
            continue
        # 只跳过与上一块完全相同的重复块
        if text == prev:
            continue
        parts.append(text)
        prev = text
    return "\n".join(parts)


def docx_stats(path: str | Path) -> Dict[str, int]:
    """统计文档结构，便于入库审计"""
    stats = {"paragraphs": 0, "tables": 0, "images": 0, "chars": 0}
    for kind, text in iter_docx_blocks(path):
        if kind == "text":
            stats["paragraphs"] += 1
        elif kind == "table":
            stats["tables"] += 1
        elif kind == "image":
            stats["images"] += 1
        stats["chars"] += len(text)
    return stats


if __name__ == "__main__":  # pragma: no cover
    import json

    for name in ("一建管理教材.docx", "一建管理历年真题.docx"):
        p = Path("data/raw/教材") / name
        if not p.exists():
            p = Path("data/raw/真题") / name
        if not p.exists():
            continue
        print(f"\n=== {name} ===")
        print(json.dumps(docx_stats(p), ensure_ascii=False))
