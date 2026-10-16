# src/loaders/textbook_loader.py
"""
教材加载与结构感知分块（重写版）

旧实现的问题：
  1. `index_dir` 默认值写错（"data/raw" 而索引实际在 "data/raw/教材"），
     导致每本教材都被"跳过"，产出为空；
  2. 只在**章**级别切割，管理第 1 章一个块就 46,326 字符。
     章节过大 → 检索粒度太粗、向量语义被稀释、生成时塞不进上下文；
  3. 分块结果只有 {title, content}，没有科目/证书/章节路径等元数据，
     科目靠文件名反推，改个文件名就会静默串科目。

本版本：
  - 用 Word 的 Heading 样式建立「章 → 节 → 小节」层级（学科教材结构可复用）；
  - 章节索引文件与正文标题做容错对齐（含全角/半角、空格差异）；
  - 在层级内做定长 + 段落边界对齐的分块，块间重叠，保持语义连续；
  - 每块带完整元数据（certificate_id / subject_id / chapter / section /
    breadcrumb / chunk_index），支撑按证书+科目+章节的精确过滤检索。
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from docx import Document
from docx.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.certificates import Certificate, Subject  # noqa: E402
from src.utils.text_cleaner import clean_for_indexing, normalize_text  # noqa: E402

# Heading N -> 层级序号
_HEADING_RE = re.compile(r"^Heading\s+(\d+)$", re.I)
_CHAPTER_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十百零〇\d]+)\s*[章节课]")

# 宣传性/导航性标题：教材里反复出现的营销话术，不是知识结构，需从层级中剔除
_PROMO_HEADING_RE = re.compile(
    r"(看本章精讲课|做本章自测题|本章自测|精讲课|自测题|扫码|关注微信公众号|"
    r"免费|加群|QQ\s*群|微信|抖音|网校|课程咨询|全书|前言|目录)"
)
# 纯符号/纯数字/异常短标题
_NOISE_HEADING_RE = re.compile(r"^[\W_]+$")

# 页码/页眉噪声："工程项目投资管理与实施\t3" 或 "…  12"
_TRAILING_PAGE_RE = re.compile(r"[\t\s]+\d{1,4}\s*$")


def _is_meaningful_heading(title: str) -> bool:
    """
    判断标题是否承载知识结构。

    教材正文里混有大量营销/导航标题（如"看本章精讲课做本章自测题"）与
    公式转写垃圾（如 "。(j) 0 (j)"），若纳入层级会污染 breadcrumb 与检索加权
    （实测会把这类文字推到结果最前面），因此在此剔除。
    """
    t = (title or "").strip()
    if len(t) < 2 or len(t) > 60:
        return False
    if _NOISE_HEADING_RE.match(t):
        return False
    if _PROMO_HEADING_RE.search(t):
        return False
    # 纯编号（如 "1." "（一）"）单独出现无信息量
    if re.fullmatch(r"[（(]?[一二三四五六七八九十百零〇\d]+[）).、．]?", t):
        return False
    # 必须含有足够的中文实义字符，否则是公式/符号噪声
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    if cjk < 2:
        return False
    return True


@dataclass
class Section:
    """一个带有层级信息的教材片段"""

    chapter: str = ""
    section: str = ""
    subsection: str = ""
    paragraphs: List[str] = field(default_factory=list)
    # 与 paragraphs 一一对应的块类型：text / table / image
    kinds: List[str] = field(default_factory=list)

    @property
    def breadcrumb(self) -> str:
        return " > ".join(p for p in (self.chapter, self.section, self.subsection) if p)


def _is_heading(style_name: str) -> Optional[int]:
    m = _HEADING_RE.match(style_name or "")
    if m:
        return int(m.group(1))
    if (style_name or "").lower() in ("title", "subtitle"):
        return 1
    return None


def _clean_line(text: str) -> str:
    """去掉行尾页码，归一化空白"""
    text = normalize_text(text)
    text = _TRAILING_PAGE_RE.sub("", text)
    return text.strip()


def _iter_doc_blocks(path: Path) -> Iterator[Tuple[str, str]]:
    """
    按文档顺序产出 (kind, text)，kind ∈ {heading, text, table, image}。

    与 docx_parser 的区别：这里额外读取段落的 **Heading 样式** 得到标题层级
    （heading 块的文本格式为 "级别\\t标题"），这是建立"章→节→小节"的前提。

    表格与图片复用 docx_parser 的工具，因此同样正确处理：
      - 横向/纵向合并单元格；
      - 图片按大小过滤装饰图标、并按 rel_id 去重。
    """
    from docx import Document as _Document
    from docx.table import Table as _Table
    from docx.text.paragraph import Paragraph as _Paragraph

    from src.loaders.docx_parser import (
        _CAPTION_RE,
        _MIN_IMAGE_BYTES,
        _TABLE_MARKER_RE,
        _paragraph_images,
        split_inline_tags,
        table_to_markdown,
    )

    doc = _Document(str(path))
    body = doc.element.body
    pending_caption: Optional[str] = None
    last_image: Optional[str] = None

    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]

        if tag == "p":
            para = _Paragraph(child, doc)
            style = para.style.name if para.style is not None else ""
            text = para.text.strip()
            images = _paragraph_images(para, doc)

            if images:
                caption = pending_caption or ""
                if text and _CAPTION_RE.match(text):
                    caption = text
                seen: set = set()
                for rel, size in images:
                    if rel in seen:
                        continue
                    if size and size < _MIN_IMAGE_BYTES:
                        continue  # 装饰性小图标
                    seen.add(rel)
                    label = f"[图片] {caption}".strip() if caption else "[图片]"
                    if label == last_image:
                        continue  # 相邻重复图题（同一图占两个段落）
                    last_image = label
                    yield "image", label
                if seen:
                    pending_caption = None
                if text and not _CAPTION_RE.match(text):
                    level = _is_heading(style)
                    if level is not None:
                        yield "heading", f"{level}\t{text}"
                    else:
                        yield "text", text
                continue

            if not text:
                continue

            # 图题缓存：图题常在图片上方，供紧随其后的图片使用
            if _CAPTION_RE.match(text) and len(text) <= 60:
                pending_caption = text

            level = _is_heading(style)
            for part in split_inline_tags(text).split("\n"):
                part = part.strip()
                if not part:
                    continue
                if level is not None:
                    yield "heading", f"{level}\t{part}"
                else:
                    yield "text", part

        elif tag == "tbl":
            md = table_to_markdown(_Table(child, doc))
            if md:
                header = pending_caption or ""
                cap = f" {header}" if header and _TABLE_MARKER_RE.match(header) else ""
                yield "table", f"[表格]{cap}\n{md}"
                pending_caption = None


def load_index_titles(index_path: Path) -> List[str]:
    """读取章节索引文件（每行一个标题）"""
    if not index_path.exists():
        return []
    raw = index_path.read_text(encoding="utf-8", errors="ignore")
    titles = []
    for line in raw.splitlines():
        line = _clean_line(line)
        line = line.replace("\t", " ").strip()
        if line:
            # 与正文标题采用同一套归一化，否则"第14 章工程计价依据"这类
            # 索引写法永远对不上正文的"第14章 工程计价依据"。
            titles.append(_canonical_chapter(line))
    return titles


def _norm_title(text: str) -> str:
    """归一化标题用于比较：去空白、序号分隔符，并统一全角标点"""
    t = normalize_text(text or "")
    t = re.sub(r"[\s　·、,，.．]+", "", t)
    return t


# 章标题的关键部分：去掉"第N章"前缀，只留章名
_CHAPTER_PREFIX_RE = re.compile(r"^第\s*[0-9一二三四五六七八九十百零〇]+\s*[章节课]")
_CHAPTER_NO_RE = re.compile(r"^第\s*([0-9一二三四五六七八九十百零〇]+)\s*[章节课]")

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_to_int(token: str) -> Optional[int]:
    """把章号统一成整数：支持 "1"、"一"、"十一"、"二十" 等写法"""
    if not token:
        return None
    token = token.strip()
    if token.isdigit():
        return int(token)
    if "十" in token:
        left, _, right = token.partition("十")
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    total = 0
    for ch in token:
        if ch not in _CN_DIGITS:
            return None
        total = total * 10 + _CN_DIGITS[ch]
    return total


def _chapter_number(title: str) -> Optional[int]:
    """取章号；非"N章"形式返回 None"""
    m = _CHAPTER_NO_RE.match(_norm_title(title))
    return _cn_to_int(m.group(1)) if m else None


def _chapter_core(title: str) -> str:
    """取出章名主干（去掉"第N章"），用于跨文档对齐"""
    return _CHAPTER_PREFIX_RE.sub("", _norm_title(title)).strip()


def _match_index(title: str, index_titles: List[str]) -> Optional[str]:
    """
    把正文标题对齐到索引里的标准标题。

    必须严格，否则会张冠李戴：曾出现法规教材的"第1章 …"被宽松的子串规则
    匹配成经济教材的"第1章 资金时间价值计算及应用"。
    因此除非完全相等，否则一律要求**章号一致**才允许对齐。
    """
    key = _norm_title(title)
    if not key or not index_titles:
        return None

    # 1) 完全相等（去掉空格/标点后）——不受章号约束
    for cand in index_titles:
        if _norm_title(cand) == key:
            return cand

    my_no = _chapter_number(title)

    # 2) 章名主干完全一致，且章号一致
    core = _chapter_core(title)
    if core:
        for cand in index_titles:
            if _chapter_core(cand) != core:
                continue
            if my_no is not None and _chapter_number(cand) not in (None, my_no):
                continue
            return cand

    # 3) 章号一致，且章名主干高度相似（应对 OCR 错字，如"工程项自资源"->"工程项目资源"）
    if my_no is not None and core and len(core) >= 4:
        from difflib import SequenceMatcher

        for cand in index_titles:
            if _chapter_number(cand) != my_no:
                continue
            cand_core = _chapter_core(cand)
            if not cand_core:
                continue
            if SequenceMatcher(None, core, cand_core).ratio() >= 0.75:
                return cand
    return None


def _canonical_chapter(title: str) -> str:
    """
    统一章标题写法，消除排版差异造成的"同一章被拆成多个 / 对不上索引"。

    实测索引与正文里同一章有多种写法：
        "第15 章机电工程试运行…" / "第15章 机电工程试运行…" / "第15章机电工程试运行…"
        "第1 章 施工成本管理"     / "第1章 施工成本管理"
    若不归一，"第N 章"、"第N章"、"第N章xxx"（章后无空格）会被当成不同章，
    导致章节统计重复、且无法对齐索引目录。
    """
    t = re.sub(r"\s+", " ", (title or "").strip())
    # 允许"章/节/课"后有空格或无空格，统一成"第N章 章名"
    t = re.sub(
        r"^第\s*([0-9一二三四五六七八九十百零〇]+)\s*([章节课])\s*",
        r"第\1\2 ",
        t,
    )
    return re.sub(r"\s+", " ", t).strip()


def _is_chapter_title(text: str, index_titles: List[str]) -> bool:
    """
    判断一段文本是否是「章」标题。

    实测教材的排版事实：
      - 章标题（"第1章 建设工程项目组织、规划与控制"）用的是 **Body Text** 样式，
        并不是 Heading；
      - 真正的层级标题（Heading 3/5/6/8）是节/小节，如"工程项目投资管理与实施"。

    因此不能"把 Heading 3 当章"，否则每章会被切成几十个假章、
    章节分布完全错乱。这里只把"第N章"且能对齐索引目录的文本认定为章。
    """
    if not _CHAPTER_RE.match(text):
        return False
    if not _is_meaningful_heading(text):
        return False
    if _match_index(text, index_titles):
        return True
    # 无索引时：要求形如"第N章 <标题>"（章字后确有标题词）
    return bool(re.match(r"^\s*第\s*[^\s]{1,3}\s*章\s+\S", text))


def iter_sections(
    path: Path,
    index_titles: Optional[List[str]] = None,
    default_chapter: str = "正文",
) -> Iterator[Section]:
    """
    遍历文档，按「章（正文第N章）→ 节（Heading 3-5）→ 小节（Heading 6+）」
    切出 Section。

    章用正文里的"第N章"标题界定；节/小节用 Heading 样式界定。
    无法归入任何章的段落归到 default_chapter。
    """
    index_titles = index_titles or []
    current = Section(chapter=default_chapter)

    for kind, payload in _iter_doc_blocks(path):
        if kind == "heading":
            level_str, title = payload.split("\t", 1)
            level = int(level_str)
            title = _clean_line(title)
            # 营销/导航类标题不参与层级，避免污染 breadcrumb 与检索加权
            if not _is_meaningful_heading(title):
                continue
            # Heading 层里的"第N章"也算章（部分教材两种样式混用）
            if _is_chapter_title(title, index_titles):
                if current.paragraphs or current.breadcrumb:
                    yield current
                current = Section(
                    chapter=_canonical_chapter(_match_index(title, index_titles) or title)
                )
                continue
            if level <= 5:
                if current.paragraphs:
                    yield current
                current = Section(chapter=current.chapter, section=title)
            else:
                if current.paragraphs:
                    yield current
                current = Section(
                    chapter=current.chapter,
                    section=current.section,
                    subsection=title,
                )
            continue

        # 表格与图片是**不可分割的整体**：直接按原样保留，且不能套用
        # _clean_line —— 它会把表格最后一行以数字结尾的内容误删
        # （如 "| 1 | 项目 | 20% |" 会因 `\s+\d+$` 规则被截断）。
        if kind in ("table", "image"):
            current.paragraphs.append(payload)
            current.kinds.append(kind)
            continue

        text = _clean_line(payload)
        if kind == "text" and _is_chapter_title(text, index_titles):
            new_chapter = _canonical_chapter(_match_index(text, index_titles) or text)
            if new_chapter != current.chapter:
                if current.paragraphs or current.breadcrumb:
                    yield current
                current = Section(chapter=new_chapter)
                continue

        current.paragraphs.append(text)
        current.kinds.append("text")

    if current.paragraphs or current.breadcrumb:
        yield current


# ============================================================
# 分块
# ============================================================
@dataclass
class Chunk:
    text: str
    chapter: str
    section: str
    subsection: str
    chunk_index: int
    # 该章名是否与目录索引一致。源教材存在章标题错误
    # （如法规教材第 1 章标题被写成"资金时间价值计算及应用"），
    # 对齐不上时置 False 并计入质量报告，避免缺陷被无声带进数据库。
    chapter_aligned: bool = True
    # 该块包含的内容类型：text / table / image
    # 用于检索时的类型感知（如查询含"表"时优先表格块）
    # 以及回答时提示"本题需结合原图/原表"
    block_types: List[str] = field(default_factory=lambda: ["text"])

    def to_record(
        self, certificate: Certificate, subject: Subject, source: str
    ) -> Dict[str, Any]:
        breadcrumb = " > ".join(
            p for p in (self.chapter, self.section, self.subsection) if p
        )
        # 供检索时叠加的"标题上下文"，帮助短查询命中
        header = breadcrumb or self.chapter
        types = self.block_types or ["text"]
        return {
            "certificate_id": certificate.id,
            "subject_id": subject.id,
            "certificate": certificate.name,
            "subject": subject.name,
            "chapter": self.chapter,
            "section": self.section,
            "subsection": self.subsection,
            "breadcrumb": breadcrumb,
            "chapter_aligned": self.chapter_aligned,
            "block_types": types,
            "has_table": "table" in types,
            "has_image": "image" in types,
            "chunk_index": self.chunk_index,
            "source": source,
            "char_len": len(self.text),
            "content": self.text,
            "index_text": f"{header}\n{self.text}" if header else self.text,
        }


def chunk_paragraphs(
    paragraphs: List[str],
    chunk_size: int = 700,
    overlap: int = 120,
    kinds: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    按段落边界累积成 ~chunk_size 字符的块，块间保留 overlap 字符重叠。

    为什么按段落而不是硬切：中文教材一个自然段是一个完整论述，
    硬切会把"（1）…（2）…"这类并列条款从中间截断，破坏语义与检索命中率。

    ★ 表格与图片作为**最小不可分单元**：
      - 表格整体放进一个块（即使超过 chunk_size 也不切），
        否则表头与数据行分离会导致表格内容完全不可用；
      - 表格前后相邻的正文会与表格合并进同一个块，
        这样"见表1.1-1"这类指代在检索时能与表格一起被召回；
      - 图片同样不被切分。

    返回 [{text, block_types}]，block_types 记录该块含哪些类型
    （text/table/image），用于检索时的类型感知与回答时的"需结合原图"提示。
    """
    if not paragraphs:
        return []
    if kinds is None or len(kinds) != len(paragraphs):
        kinds = ["text"] * len(paragraphs)

    chunks: List[Dict[str, Any]] = []
    buf: List[str] = []
    buf_kinds: List[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_kinds, buf_len
        if buf:
            chunks.append(
                {
                    "text": "\n".join(buf),
                    "block_types": sorted(set(buf_kinds)),
                }
            )
        buf, buf_kinds, buf_len = [], [], 0

    for para, kind in zip(paragraphs, kinds):
        para = (para or "").strip()
        if not para:
            continue
        para_len = len(para)

        # ---- 表格 / 图片：不可切分 ----
        if kind in ("table", "image"):
            # 超长表格（>2 倍块大小）单独成块，避免挤爆上下文；
            # 否则与相邻正文合并，保持"表格—说明文字"的关联。
            if para_len > chunk_size * 2:
                flush()
                chunks.append({"text": para, "block_types": [kind]})
                continue
            if buf_len + para_len + 1 > chunk_size and buf:
                flush()
            buf.append(para)
            buf_kinds.append(kind)
            buf_len += para_len + 1
            continue

        # ---- 普通正文 ----
        if para_len >= chunk_size:
            flush()
            pieces = _split_long_paragraph(para, chunk_size, overlap)
            # 切分后的片段：除最后一片外立即成块，最后一片留在缓冲里
            for piece in pieces[:-1]:
                chunks.append({"text": piece, "block_types": ["text"]})
            if pieces:
                buf.append(pieces[-1])
                buf_kinds.append("text")
                buf_len = len(pieces[-1])
            continue

        if buf_len + para_len + 1 > chunk_size and buf:
            flush()
            # 构造重叠：从上一块尾部取若干段
            prev = chunks[-1]["text"].split("\n") if chunks else []
            tail: List[str] = []
            tail_len = 0
            for p in reversed(prev):
                if tail_len + len(p) > overlap:
                    break
                tail.insert(0, p)
                tail_len += len(p) + 1
            buf = list(tail)
            buf_kinds = ["text"] * len(tail)
            buf_len = tail_len

        buf.append(para)
        buf_kinds.append("text")
        buf_len += para_len + 1

    flush()
    return [c for c in chunks if c["text"].strip()]


def _split_long_paragraph(para: str, chunk_size: int, overlap: int) -> List[str]:
    """超长段落按句末标点切分，避免硬切中文句子"""
    sentences = re.split(r"(?<=[。！？；])", para)
    out: List[str] = []
    buf = ""
    for s in sentences:
        if not s:
            continue
        if len(buf) + len(s) > chunk_size and buf:
            out.append(buf)
            buf = buf[-overlap:] if overlap > 0 else ""
        buf += s
    if buf.strip():
        out.append(buf)
    return out


def build_textbook_chunks(
    certificate: Certificate,
    subject: Subject,
    raw_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """为某证书某科目构建教材分块并落盘"""
    raw_dir = Path(raw_dir or Config.textbook_raw_dir(certificate.id, subject.id))
    output_path = Path(
        output_path or Config.textbook_chunks_path(certificate.id, subject.id)
    )

    if not raw_dir.exists():
        print(f"⚠️ 教材目录不存在：{raw_dir}")
        return []

    files = sorted(
        p
        for p in raw_dir.iterdir()
        if p.suffix.lower() in (".docx", ".doc", ".pdf", ".txt", ".md")
        and not p.name.startswith("~$")
        # 目录索引文件（一建管理教材_index.txt）是章节大纲，不是教材正文，
        # 必须排除，否则会被当成一本书解析、污染分块库。
        and not p.stem.endswith("_index")
    )
    if not files:
        print(f"⚠️ 教材目录内无支持文档：{raw_dir}")
        return []

    records: List[Dict[str, Any]] = []
    for path in files:
        index_candidates = [
            path.with_name(f"{path.stem}_index.txt"),
            raw_dir / f"{path.stem}_index.txt",
        ]
        index_titles: List[str] = []
        for cand in index_candidates:
            index_titles = load_index_titles(cand)
            if index_titles:
                break

        print(
            f"\n📖 处理教材 {path.name}"
            + (f"（索引 {len(index_titles)} 章）" if index_titles else "（无索引，按标题层级切分）")
        )

        if path.suffix.lower() != ".docx":
            # 非 docx（pdf/txt）：先取文本（扫描件会自动 OCR + 表格结构化），
            # 再按 `[表格]`/`[图片]` 标记切成块。
            #
            # 关键：**不能整篇当成普通文本分块**。表格在文本里是一段以
            # `[表格]` 开头的 Markdown；若不单独切出来，会被分块器从中间切开、
            # 行列关系丢失，且检索结果无法标记 `has_table`，
            # 回答时也就不会提示"结合原表核对"。
            from src.loaders.doc_cleaner import split_text_blocks
            from src.loaders.universal_loader import load_document

            text = load_document(str(path), verbose=True)
            idx = 0
            for kind, body in split_text_blocks(text):
                if kind in ("table", "image"):
                    # 表格/图片保持整体，不参与长度过滤
                    records.append(
                        Chunk(
                            text=body,
                            chapter=path.stem,
                            section="",
                            subsection="",
                            chunk_index=idx,
                            block_types=[kind],
                        ).to_record(certificate, subject, path.name)
                    )
                    idx += 1
                    continue
                for ch in chunk_paragraphs(
                    body.split("\n"), Config.CHUNK_SIZE, Config.CHUNK_OVERLAP
                ):
                    records.append(
                        Chunk(
                            text=ch["text"],
                            chapter=path.stem,
                            section="",
                            subsection="",
                            chunk_index=idx,
                            block_types=ch["block_types"],
                        ).to_record(certificate, subject, path.name)
                    )
                    idx += 1
            print(f"  ✅ 切分为 {idx} 块（已保留表格/图片结构）")
            continue

        idx = 0
        chapter_count = 0
        misaligned: Dict[str, int] = {}
        for sec in iter_sections(path, index_titles):
            chapter_count += 1
            if not sec.paragraphs:
                continue
            aligned = (not index_titles) or (sec.chapter in index_titles)
            if not aligned:
                misaligned[sec.chapter] = misaligned.get(sec.chapter, 0) + len(
                    sec.paragraphs
                )
            for ch in chunk_paragraphs(
                sec.paragraphs,
                Config.CHUNK_SIZE,
                Config.CHUNK_OVERLAP,
                kinds=sec.kinds,
            ):
                if len(ch["text"]) < Config.MIN_CHUNK_LENGTH:
                    continue
                records.append(
                    Chunk(
                        text=ch["text"],
                        chapter=sec.chapter,
                        section=sec.section,
                        subsection=sec.subsection,
                        chunk_index=idx,
                        chapter_aligned=aligned,
                        block_types=ch["block_types"],
                    ).to_record(certificate, subject, path.name)
                )
                idx += 1
        print(f"  ✅ {chapter_count} 个小节 → {idx} 块")
        if misaligned:
            # 源文档缺陷：章标题与目录索引不一致。不静默修改，只报告。
            print("  ⚠️ 以下章标题与目录索引不一致（源文档问题，已标记 chapter_aligned=false）：")
            for name, n in sorted(misaligned.items(), key=lambda x: -x[1]):
                print(f"      {name}（{n} 段）")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    if records:
        lens = [r["char_len"] for r in records]
        print(
            f"\n✅ 共 {len(records)} 块（平均 {sum(lens)/len(lens):.0f} 字符，"
            f"最长 {max(lens)}）→ {output_path}"
        )
    return records


def load_chunks(certificate_id: str, subject_id: str) -> List[Dict[str, Any]]:
    """读取已构建的教材分块"""
    path = Config.textbook_chunks_path(certificate_id, subject_id)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_index_method():  # pragma: no cover
    """向后兼容旧入口"""
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    build_textbook_chunks(cert, subj)


if __name__ == "__main__":  # pragma: no cover
    test_index_method()
