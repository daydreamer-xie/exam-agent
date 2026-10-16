# src/loaders/ocr_loader.py
"""
扫描件 OCR（按需触发，不默认开启）

经济性设计（关键）：
  1. **只在必要时 OCR**：先试文本层，只有"每页平均文本少于阈值"才判定为
     扫描件并转 OCR。纯文本 PDF 从不加载 OCR 依赖，也不花时间。
  2. **依赖惰性导入**：pytesseract / pdf2image / PIL 在真正要用时才 import，
     未安装时给出可执行的安装提示，不影响其它格式。
  3. **结果缓存**：OCR 很慢，按 (文件路径, 大小, mtime, dpi, lang) 计算缓存键，
     结果落到 data/.cache/ocr/，重复解析直接复用。
  4. **路径可配置**：Tesseract/Poppler 路径走环境变量，不再写死本机绝对路径。
  5. **页级容错**：单页失败不影响整篇，记录失败页号，结果里可审计。

OCR 质量增强（提升扫描件提取准确性）：
  - 中文场景默认 `--psm 6`（整块统一文本），比默认 psm 3 对书籍版式更稳；
  - 可选 `--oem 1`（LSTM）并保留 `chi_sim+eng`；
  - 灰度 + 自适应二值化 + 去噪（Pillow 内置即可，无需 OpenCV）；
  - 放大到 ~300 DPI 再识别，小字更准。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.loaders.doc_cleaner import clean_document_text  # noqa: E402

# 判定"是否扫描件"的阈值：平均每页可提取字符数低于此值就认为没有文本层
SCANNED_PAGE_CHAR_THRESHOLD = 40


# ----------------------------------------------------------------------
# 工具链定位
# ----------------------------------------------------------------------
def find_tesseract() -> Optional[str]:
    """定位 tesseract 可执行文件（环境变量优先，其次 PATH，最后常见安装路径）"""
    env = os.getenv("TESSERACT_CMD")
    if env and Path(env).exists():
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    for cand in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",
    ):
        if Path(cand).exists():
            return cand
    return None


def find_poppler() -> Optional[str]:
    """定位 poppler 的 bin 目录（pdf2image 需要）"""
    env = os.getenv("POPPLER_PATH")
    if env and Path(env).exists():
        return env
    for cand in (
        r"D:\tools\poppler-26.02.0\Library\bin",
        r"C:\Program Files\poppler\Library\bin",
        r"C:\Program Files\poppler\bin",
        "/usr/bin",
        "/usr/local/bin",
        "/opt/homebrew/bin",
    ):
        if Path(cand).exists():
            return cand
    return None


def ocr_available() -> Tuple[bool, str]:
    """
    检查 OCR 是否可用。

    返回 (是否可用, 说明)。说明文字会直接展示给用户，
    因此必须包含**可执行的下一步**，而不是只说"不可用"。
    """
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False, "缺少 pytesseract：pip install pytesseract"
    try:
        import pdf2image  # noqa: F401
    except ImportError:
        return False, "缺少 pdf2image：pip install pdf2image"

    tesseract = find_tesseract()
    if not tesseract:
        return False, (
            "未找到 tesseract 可执行文件。请安装 Tesseract-OCR 并设置环境变量 "
            "TESSERACT_CMD（同时需要中文语言包 chi_sim）"
        )
    poppler = find_poppler()
    if not poppler:
        return False, (
            "未找到 poppler（pdf2image 依赖）。请安装 poppler 并设置环境变量 "
            "POPPLER_PATH 指向其 bin 目录"
        )
    return True, f"可用（tesseract={tesseract}）"


# ----------------------------------------------------------------------
# 图片预处理
# ----------------------------------------------------------------------
def preprocess_image(image, grayscale: bool = True, binarize: bool = True):
    """
    图像增强：灰度化 + 自适应阈值二值化 + 轻度锐化。

    只用 Pillow（已随环境可用），不引入 OpenCV。
    二值化用全局 Otsu 近似（Pillow 的 point + 直方图），
    对"白底黑字的书页"效果稳定。
    """
    try:
        from PIL import Image, ImageFilter, ImageOps
    except ImportError:
        return image

    if grayscale:
        image = image.convert("L")
    if binarize:
        # 用直方图估计 Otsu 阈值
        hist = image.histogram()
        total = sum(hist)
        if total:
            sum_all = sum(i * h for i, h in enumerate(hist))
            sum_b = 0.0
            w_b = 0
            best_thr = 160
            max_var = -1.0
            for i in range(256):
                w_b += hist[i]
                if w_b == 0:
                    continue
                w_f = total - w_b
                if w_f == 0:
                    break
                sum_b += i * hist[i]
                m_b = sum_b / w_b
                m_f = (sum_all - sum_b) / w_f
                var = w_b * w_f * (m_b - m_f) ** 2
                if var > max_var:
                    max_var = var
                    best_thr = i
            image = image.point(lambda p, t=best_thr: 255 if p > t else 0)
        image = image.filter(ImageFilter.MedianFilter(size=3))
    return image


# ----------------------------------------------------------------------
# 缓存
# ----------------------------------------------------------------------
def _ocr_cache_dir() -> Path:
    """
    返回 OCR 缓存目录并确保可用。

    这里用递归建目录：当 data/ 目录尚不存在时（例如首次在受限环境或
    全新克隆上运行、且数据根被 EXAM_AGENT_DATA 指向别处），
    非递归 mkdir 会直接抛 FileNotFoundError。
    """
    d = Path(Config.CACHE_DIR) / "ocr"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        # 缓存不可写不应影响 OCR 主流程：退化为不缓存
        return d
    return d


def _ocr_cache_key(path: Path, dpi: int, lang: str, psm: int) -> str:
    st = path.stat()
    blob = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{dpi}|{lang}|{psm}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# OCR 主流程
# ----------------------------------------------------------------------
def has_text_layer(pdf_path: str | Path, page_limit: int = 5) -> bool:
    """
    判断 PDF 是否有可用文本层。

    只抽样前 page_limit 页（扫描件通常整本一致），避免整本解析浪费时间。
    """
    try:
        import pdfplumber
    except ImportError:
        return True
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            pages = pdf.pages[:page_limit]
            if not pages:
                return False
            total = 0
            for page in pages:
                total += len((page.extract_text() or "").strip())
            return (total / len(pages)) >= SCANNED_PAGE_CHAR_THRESHOLD
    except Exception:  # noqa: BLE001
        # 打不开就当有文本层，交给调用方按常规流程报告错误
        return True


def ocr_pdf(
    pdf_path: str | Path,
    dpi: int = 300,
    lang: Optional[str] = None,
    psm: int = 6,
    use_cache: bool = True,
    preprocess: bool = False,
    start_page: int = 1,
    end_page: Optional[int] = None,
    structure_tables: bool = True,
) -> Dict[str, Any]:
    """
    对 PDF 逐页 OCR。

    返回 {text, pages, failed_pages, cached, engine, tables}。
    单页失败会记录在 failed_pages 里，不中断整篇。

    `preprocess` 默认 **False**：实测对"白底黑字"的扫描件，
    二值化+中值滤波会破坏细笔画、拉低识别率（详见
    `table_structurer.extract_words` 的对比数据）。仅在低对比/高噪点时开启。

    `structure_tables=True` 时，每页额外尝试还原表格结构并输出 Markdown，
    使扫描件表格与 docx/pdfplumber 路径的产物保持一致。
    """
    pdf_path = Path(pdf_path)
    lang = lang or os.getenv("OCR_LANG", "chi_sim+eng")

    ok, reason = ocr_available()
    if not ok:
        return {"text": "", "pages": 0, "failed_pages": [], "cached": False,
                "engine": "none", "error": reason}

    cache_path = _ocr_cache_dir() / f"{_ocr_cache_key(pdf_path, dpi, lang, psm)}.json"
    if use_cache and cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["cached"] = True
            return data
        except (json.JSONDecodeError, OSError):
            pass

    import pytesseract
    from pdf2image import convert_from_path

    tesseract = find_tesseract()
    if tesseract:
        pytesseract.pytesseract.tesseract_cmd = tesseract

    poppler = find_poppler()
    texts: List[str] = []
    failed: List[int] = []

    try:
        images = convert_from_path(
            str(pdf_path),
            dpi=dpi,
            poppler_path=poppler,
            first_page=start_page,
            last_page=end_page,
        )
    except Exception as exc:  # noqa: BLE001
        return {"text": "", "pages": 0, "failed_pages": [], "cached": False,
                "engine": "tesseract", "error": f"PDF 转图片失败：{exc}"}

    config = f"--oem 1 --psm {psm}"
    tables: List[Dict[str, Any]] = []
    for idx, image in enumerate(images):
        page_no = start_page + idx
        try:
            page_img = preprocess_image(image) if preprocess else image
            text = pytesseract.image_to_string(page_img, lang=lang, config=config)
            texts.append(text or "")
            # 表格结构化：把"整页纯文本"升级为 Markdown 表格，
            # 否则 OCR 出来的表格会变成无法区分行列的一串文字。
            if structure_tables:
                st = _try_structure_table(image, lang=lang)
                if st is not None:
                    texts.append(f"[表格]\n{st.to_markdown()}")
                    tables.append({"page": page_no, **st.as_dict()})
        except Exception:  # noqa: BLE001
            failed.append(page_no)
            texts.append("")

    raw = "\n".join(texts)
    cleaned = clean_document_text(raw, is_ocr=True)
    result: Dict[str, Any] = {
        "text": cleaned["text"],
        "pages": len(images),
        "failed_pages": failed,
        "cached": False,
        "engine": "tesseract",
        "lang": lang,
        "dpi": dpi,
        "tables": tables,
        "clean_stats": cleaned["stats"],
    }
    if use_cache:
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
        except OSError:
            pass
    return result


def _try_structure_table(image, lang: str = "chi_sim+eng"):
    """
    尝试对一页图像做表格结构还原。

    失败不应影响 OCR 主流程，因此这里吞掉异常并返回 None。
    表格还原用 cells 模式（逐格 OCR），比整页识别更准，
    代价是每格一次 Tesseract 调用 —— 表格是"慢路径"，正确性优先。
    """
    try:
        from src.loaders.table_structurer import structure_table

        st = structure_table(image, lang=lang, mode="cells")
        return st if st.ok else None
    except Exception:  # noqa: BLE001
        return None


def ocr_image(image_path: str | Path, lang: Optional[str] = None, psm: int = 6) -> str:
    """单张图片 OCR（供 docx 内嵌图片按需使用）"""
    ok, _ = ocr_available()
    if not ok:
        return ""
    import pytesseract
    from PIL import Image

    tesseract = find_tesseract()
    if tesseract:
        pytesseract.pytesseract.tesseract_cmd = tesseract
    lang = lang or os.getenv("OCR_LANG", "chi_sim+eng")
    try:
        img = preprocess_image(Image.open(str(image_path)))
        return pytesseract.image_to_string(img, lang=lang, config=f"--oem 1 --psm {psm}")
    except Exception:  # noqa: BLE001
        return ""


if __name__ == "__main__":  # pragma: no cover
    ok, why = ocr_available()
    print(f"OCR 可用: {ok} — {why}")
