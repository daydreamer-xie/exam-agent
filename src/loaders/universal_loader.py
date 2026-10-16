# src/loaders/universal_loader.py
"""
通用文档加载器（多态提取 + 按需 OCR + 去噪）

支持的输入：
  .docx              结构化解析（段落 / 表格 / 图片，且**按正文顺序**保留）
  .pdf               文本层优先；扫描件自动判定并走 OCR
  .txt / .md         多编码探测
  .doc               尝试 docx 路径，失败给出明确提示（不再静默返回空串）
  .png/.jpg/.jpeg    单图 OCR（图片版真题/扫描页）

设计原则（经济性）：
  - OCR 只在"判定为扫描件"时触发，纯文本 PDF 完全不加载 OCR 依赖；
  - 表格/图片以结构化标记入库，保留与上下文的关联；
  - 清洗是可审计的，返回删了多少行，不静默丢内容。
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.loaders.doc_cleaner import clean_document_text  # noqa: E402


class ExtractionError(RuntimeError):
    """提取失败（带可执行的修复建议）"""


# ----------------------------------------------------------------------
# docx
# ----------------------------------------------------------------------
def _load_docx(filepath: str) -> str:
    from src.loaders.docx_parser import extract_structured_text

    return extract_structured_text(filepath)


def _load_doc(filepath: str) -> str:
    """
    旧版 .doc（OLE 二进制）。

    python-docx 无法读取该格式；这里给出**明确指引**，
    而不是像旧实现那样静默返回空串（会造成"看似解析成功但内容为空"）。
    """
    try:
        return _load_docx(filepath)
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(
            f"无法解析 .doc（旧版 Word 二进制格式）：{Path(filepath).name}。"
            f"请用 Word/WPS 另存为 .docx，或安装 LibreOffice 后转换。原始错误：{exc}"
        ) from exc


# ----------------------------------------------------------------------
# pdf
# ----------------------------------------------------------------------
def _load_pdf_text_layer(filepath: str) -> Tuple[str, int]:
    """
    用 pdfplumber 提取文本层，**并保留表格结构**。

    表格处理与 docx 保持一致：检测到的表格转成 Markdown 并以
    `[表格]` 标记，同时把该表格从页面文本里排除，避免同一份内容
    既以表格又以散乱文本出现两次。

    这样"表1.1-1 各类投资项目最低资本金比例"在 PDF 里也能作为
    一个完整单元入库，检索与回答时不会丢失行列关系。
    """
    text_parts = []
    pages = 0
    try:
        import pdfplumber

        with pdfplumber.open(filepath) as pdf:
            pages = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                tbl_texts = []
                try:
                    for table in page.extract_tables() or []:
                        md = _rows_to_markdown(table)
                        if md:
                            tbl_texts.append(f"[表格]\n{md}")
                except Exception:  # noqa: BLE001
                    tbl_texts = []

                # 去掉表格区域对应的文本行，避免内容重复
                if tbl_texts:
                    for rows in page.extract_tables() or []:
                        for row in rows:
                            for cell in row:
                                if cell:
                                    page_text = page_text.replace(cell, "", 1)
                    page_text = "\n".join(
                        ln for ln in page_text.split("\n") if ln.strip()
                    )

                if page_text.strip():
                    text_parts.append(page_text)
                text_parts.extend(tbl_texts)
    except Exception:  # noqa: BLE001
        pass
    return "\n".join(text_parts), pages


def _rows_to_markdown(rows) -> str:
    """把 pdfplumber 的行列数据渲染成 Markdown 表格"""
    if not rows:
        return ""
    cleaned = []
    for row in rows:
        cells = [(_clean_cell(c)) for c in (row or [])]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]
    lines = ["| " + " | ".join(cleaned[0]) + " |", "|" + "---|" * width]
    for r in cleaned[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _clean_cell(cell: Optional[str]) -> str:
    if cell is None:
        return ""
    return " ".join(str(cell).split())


def _load_pdf(filepath: str, allow_ocr: bool = True) -> str:
    """
    PDF 提取：文本层优先，扫描件自动 OCR。

    判定依据：抽样页的平均文本字符数低于阈值 -> 视为扫描件。
    这样纯文本 PDF 永远不会加载 OCR 依赖。
    """
    text, pages = _load_pdf_text_layer(filepath)
    avg = len(text.strip()) / pages if pages else 0

    if avg < 40 and allow_ocr:
        from src.loaders.ocr_loader import ocr_available, ocr_pdf

        ok, reason = ocr_available()
        print(f"  🔍 检测到扫描件（每页约 {avg:.0f} 字符），尝试 OCR…")
        if not ok:
            print(f"  ⚠️ OCR 不可用：{reason}")
            print("     → 已保留文本层的少量内容；如需完整内容请配置 OCR 环境变量")
        else:
            result = ocr_pdf(filepath)
            if result.get("text"):
                note = "（缓存）" if result.get("cached") else ""
                failed = result.get("failed_pages") or []
                print(
                    f"  ✅ OCR 完成{note}：{result.get('pages', 0)} 页，"
                    f"{len(result['text'])} 字符"
                    + (f"，失败页 {failed}" if failed else "")
                )
                return result["text"]
            if result.get("error"):
                print(f"  ❌ OCR 失败：{result['error']}")
        return text

    return text


# ----------------------------------------------------------------------
# 文本与图片
# ----------------------------------------------------------------------
def _load_txt(filepath: str) -> str:
    """
    多编码探测。

    先按 BOM 判定（utf-8-sig / utf-16 / utf-32），
    再按中文场景优先级尝试 utf-8 -> gb18030 -> gbk -> big5 -> utf-16。
    gb18030 是 gbk/gb2312 的超集，放在前面可覆盖绝大多数简体中文文本。
    """
    raw = Path(filepath).read_bytes()
    for bom, enc in (
        (b"\xef\xbb\xbf", "utf-8-sig"),
        (b"\xff\xfe\x00\x00", "utf-32-le"),
        (b"\x00\x00\xfe\xff", "utf-32-be"),
        (b"\xff\xfe", "utf-16-le"),
        (b"\xfe\xff", "utf-16-be"),
    ):
        if raw.startswith(bom):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                break

    for enc in ("utf-8", "gb18030", "gbk", "big5", "utf-16"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue

    print(f"  ⚠️ 编码无法确定，已忽略非法字节：{Path(filepath).name}")
    return raw.decode("utf-8", errors="ignore")


def _load_image(filepath: str) -> str:
    """图片文件 OCR"""
    from src.loaders.ocr_loader import ocr_available, ocr_image

    ok, reason = ocr_available()
    if not ok:
        raise ExtractionError(f"图片需要 OCR，但当前不可用：{reason}")
    text = ocr_image(filepath)
    if not text.strip():
        raise ExtractionError(f"图片 OCR 未识别出文字：{Path(filepath).name}")
    return text


# ----------------------------------------------------------------------
# 统一入口
# ----------------------------------------------------------------------
_SUFFIX_ROUTES = {
    ".docx": "_load_docx",
    ".doc": "_load_doc",
    ".pdf": "_load_pdf",
    ".txt": "_load_txt",
    ".md": "_load_txt",
    ".png": "_load_image",
    ".jpg": "_load_image",
    ".jpeg": "_load_image",
    ".bmp": "_load_image",
    ".tif": "_load_image",
    ".tiff": "_load_image",
}

SUPPORTED_SUFFIXES = tuple(sorted(_SUFFIX_ROUTES))


def load_document(
    filepath: str,
    clean: bool = True,
    allow_ocr: bool = True,
    verbose: bool = True,
) -> str:
    """
    加载任意支持的文档并返回文本。

    clean=True 时执行去水印/去乱码清洗；需要未清洗原文时传 clean=False。
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {filepath}")

    ext = path.suffix.lower()
    handler_name = _SUFFIX_ROUTES.get(ext)
    if handler_name is None:
        raise ExtractionError(
            f"不支持的文件类型 {ext}（{path.name}）。支持：{', '.join(SUPPORTED_SUFFIXES)}"
        )

    handler = globals()[handler_name]
    text = (
        handler(str(path), allow_ocr=allow_ocr)
        if handler_name == "_load_pdf"
        else handler(str(path))
    )

    if not text or not text.strip():
        raise ExtractionError(
            f"未提取到任何文本：{path.name}。"
            f"若为扫描件请确认 OCR 环境变量（TESSERACT_CMD / POPPLER_PATH）"
        )

    if clean:
        result = clean_document_text(text)
        if verbose:
            from src.loaders.doc_cleaner import summarize_stats

            removed = (
                result["stats"]["watermark_removed"]
                + result["stats"]["garbage_removed"]
                + result["stats"]["duplicate_removed"]
            )
            if removed:
                print(f"  🧹 清洗：{summarize_stats(result['stats'])}")
        return result["text"]

    return text


def probe_document(filepath: str) -> Dict[str, Any]:
    """
    入库前预检：探测结构、是否扫描件、OCR 可用性。

    便于判断"这批投喂资料"的质量，而不是入库后才发现是扫描件。
    """
    path = Path(filepath)
    ext = path.suffix.lower()
    info: Dict[str, Any] = {"file": path.name, "suffix": ext, "size": path.stat().st_size}

    if ext == ".docx":
        try:
            from src.loaders.docx_parser import docx_stats

            info.update(docx_stats(path))
            info["kind"] = "docx-structured"
        except Exception as exc:  # noqa: BLE001
            info["error"] = str(exc)
    elif ext == ".pdf":
        text, pages = _load_pdf_text_layer(str(path))
        avg = len(text.strip()) / pages if pages else 0
        from src.loaders.ocr_loader import ocr_available

        ok, why = ocr_available()
        info.update(
            {
                "kind": "pdf",
                "pages": pages,
                "text_chars": len(text.strip()),
                "avg_chars_per_page": round(avg, 1),
                "is_scanned": avg < 40,
                "ocr_available": ok,
                "ocr_note": why,
            }
        )
    elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        from src.loaders.ocr_loader import ocr_available

        ok, why = ocr_available()
        info.update({"kind": "image", "ocr_available": ok, "ocr_note": why})
    elif ext in (".txt", ".md"):
        try:
            info.update({"kind": "text", "text_chars": len(_load_txt(str(path)))})
        except Exception as exc:  # noqa: BLE001
            info["error"] = str(exc)
    else:
        info["error"] = f"不支持的类型 {ext}"
    return info


if __name__ == "__main__":  # pragma: no cover
    import sys as _sys

    for target in _sys.argv[1:]:
        print(json.dumps(probe_document(target), ensure_ascii=False, indent=2))
