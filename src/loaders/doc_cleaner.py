# src/loaders/doc_cleaner.py
"""
文档去噪与水印/乱码清洗

目标（对应"去除无关水印、乱码等数据"）：
  1. **重复水印/页眉页脚**：扫描件与盗版教材常每页重复同一行
     （"扫描全能王"、"第X页 共Y页"、"XX教育"、"禁止转载"…）。
     这类文本在**行首/行尾**位置高频重复，用"位置加权的重复度"识别，
     只删重复项，不误删正文（正文里的高频词不会被整行命中）。
  2. **乱码**：OCR 与字体缺失会产出 U+FFFD、私用区字符、连续符号、
     过高的非中文字符占比等。按行打分剔除。
  3. **重复段落**：同一段因分页/表格跨页重复出现，去重。

与 `text_cleaner.normalize_text` 的分工：
  - `normalize_text`：字符级归一化，**不删内容**，供解析使用；
  - 本模块：文档级去噪，会删行；仅用于"入库/检索"的文本，
    绝不用于真题解析（真题的题号/答案行可能很短，不能按长度删）。
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.text_cleaner import normalize_text  # noqa: E402

# ----------------------------------------------------------------------
# 规则型噪声
# ----------------------------------------------------------------------
_WATERMARK_KEYWORDS = re.compile(
    r"(扫描全能王|全能扫描|CS\s*CamScanner|扫描王|"
    r"微信扫一扫|扫码关注|关注公众号|公众号|微信公众号|"
    r"QQ\s*群|加群|交流群|学习群|"
    r"禁止转载|版权所有|侵权|翻版必究|盗版|"
    r"第\s*\d+\s*页\s*[/共]\s*\d+\s*页|共\s*\d+\s*页|"
    r"Page\s*\d+\s*(of|/)\s*\d+|"
    r"网校|课程咨询|免费试听|报名热线|咨询电话|客服电话|"
    r"本资料.*(整理|提供)|由.*(整理|提供|制作)|"
    r"内部资料|仅供参考|请勿外传|"
    r"更多.*(资料|课程)|点击.*(链接|查看)|"
    r"www\.[a-z0-9\-]+\.(com|cn|net)|https?://)",
    re.I,
)

# 图像/表格占位标记，清洗时必须保留
STRUCTURAL_MARKERS = ("[表格", "[图片", "[图形", "[公式]")
# Markdown 表格行（含分隔行 "|---|---|"）。
# 分隔行只由 | 和 - 组成，会被乱码判定误杀 —— 实测清洗后
# `output_lines` 少 1，Markdown 表格失去分隔行、不再成立。
_MD_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")

# 纯页码/分隔符行
_PAGE_NUMBER_RE = re.compile(r"^\s*[-—–_=·.、\s]*\d{1,4}\s*[-—–_=·.、\s]*$")
_ROMAN_PAGE_RE = re.compile(r"^\s*[-—–_=\s]*[ivxlcIVXLC]{1,6}\s*[-—–_=\s]*$")
# 纯符号行（含装饰线）
_SYMBOL_ONLY_RE = re.compile(r"^[\W_]+$")

# 导航性/版式性文本：**篇**级页眉与印刷续页标记。
#
# 为什么不能简单写成 `第N篇 .{0,30}`：
#   OCR 常把页眉与章标题识别到同一行
#       "50 第1篇 机电工程技术第1章 机电工程常用材料与设备"
#   若无限制地吃 30 个字符，会把真正的章标题一起吃掉。
#   这里把篇名限制为"不含'第N章'起始边界"的短前缀，
#   从而只剥掉页眉本身。
#
# 也不能把 "第N章 XXX" 纳入：那是真正的章标题，删掉会破坏章节结构。
_NAVIGATION_RE = re.compile(
    r"^\s*("
    r"第\s*[0-9一二三四五六七八九十百零〇]+\s*[篇部分]\s*"
    r"[^\n]{0,30}?(?=\s*第\s*[0-9一二三四五六七八九十百零〇]+\s*[章节]|$)"
    r"|续表|接下页|转下页|下转第\s*\d+\s*页|上接第\s*\d+\s*页"
    r")\s*"
)
# 行首残留页码："50 第1篇 机电工程技术"
_LEADING_PAGE_RE = re.compile(r"^\s*\d{1,4}\s+(?=第\s*\d)")


def strip_page_numbers(line: str) -> str:
    """
    只去掉**行首**与页眉特征绑定的页码。

    例："50 第1篇 机电工程技术" -> "第1篇 机电工程技术"

    刻意**不**处理行尾数字：中文教材里 "… 35%"、"… 220 万元" 等
    行尾数字是正文内容，按行尾数字删除会误伤数据。
    行尾页码由"重复行检测"（detect_repeated_watermarks）统一处理，
    因为真正的页眉会在文档中反复出现，可以安全识别。
    """
    if _LEADING_PAGE_RE.match(line):
        return re.sub(r"^\s*\d{1,4}\s+", "", line)
    return line


# 这些是**正文结构标题**，绝不能当页眉删掉
_KEEP_TITLE_RE = re.compile(
    r"^\s*(本章小结|本章习题|复习思考题|思考题|习题)\s*$"
)


def is_navigation_line(line: str) -> bool:
    """
    整行是否**只是**页眉/版式导航文字（"第1篇 机电工程技术"、"续表"）。

    注意："第3章 建设工程进度管理" 是真正的章标题，必须保留 ——
    所以这里只把"篇/部分"级页眉与印刷续页标记视为噪声。
    """
    s = strip_page_numbers(line).strip()
    if not s or _is_structural(s):
        return False
    if _KEEP_TITLE_RE.match(s):
        return False
    m = _NAVIGATION_RE.match(s)
    if not m:
        return False
    # 整行匹配完才算"这一行就是页眉"；否则只是行首前缀，交给
    # strip_leading_navigation 处理，不能整行丢弃。
    return not s[m.end():].strip()


def strip_leading_navigation(line: str) -> str:
    """
    去掉行**开头**的页眉残留，保留其后的正文。

    OCR 常把页眉与章标题识别到同一行：
        "50 第1篇 机电工程技术第1章 机电工程常用材料与设备"
    只按"整行是否等于页眉"判断无法剔除，因此这里在行首做前缀剥离。
    仅在 **以页码开头** 时才执行，避免误删正文中的正常表述。
    """
    s = line.lstrip()
    m = re.match(r"^\d{1,4}\s+", s)
    if not m:
        return line
    rest = s[m.end():]
    nav = _NAVIGATION_RE.match(rest)
    if not nav:
        return line
    return rest[nav.end():].strip()


# 纯粹的中文字符（**不含**全角标点与数字），用于 CJK 去空格
_HAN = r"\u4e00-\u9fff"
_CJK_SPACE_RE = re.compile(rf"(?<=[{_HAN}])\s+(?=[{_HAN}])")
# 数字与汉字之间的空格归一化。
#
# 两个方向都要处理，因为 Tesseract 的插空格位置并不固定：
#   汉字 -> 数字："第 1 篇" -> "第1篇"
#   数字 -> 汉字："第1 篇" -> "第1篇"
#
# ⚠️ 实现要点：分支里**不能**把 \d 写进消费部分。
#   曾经写成 `(?<![0-9])\d\s+(?=[汉字])`，结果空格**和它前面的那个数字**
#   一起被删除，"第1 篇" 变成 "第篇"。
#   正确写法是让 \d 只出现在后顾断言里，消费部分只包含 \s+。
#
# 右侧只针对单个数字（`(?![0-9])`），所以 "50 第1篇" 里
# "50" 与 "第" 之间的空格会被删掉 —— 这在 `strip_leading_navigation`
# 之后执行，不影响页眉识别（剥离依赖的正是行首那个独立数字）。
_HAN_SINGLE_DIGIT_RE = re.compile(
    rf"(?<=[{_HAN}])\s+(?=\d(?![0-9]))"
    rf"|(?<=\d)\s+(?=[{_HAN}])"
)


def despace_cjk(text: str) -> str:
    """
    归一化中文 OCR 文本中的空格。

    Tesseract 识别中文时会按字符边界插空格，产生
    "机 电工 程 常 用 材料"、"第 1 篇 机电工程技术" 这类文本。
    不处理会导致：
      - BM25 分词被空格切碎，检索命中率大幅下降；
      - 页眉/页脚规则匹配失败（"第 1 篇"匹配不到"第1篇"模式）。

    规则：
      1. 删除**汉字与汉字之间**的空格；
      2. 删除汉字与**单个数字**之间的空格（"第 1 篇" -> "第1篇"）；
      3. 保留数字/字母与汉字之间的空格，作为"页码—标题"的边界
         （"50 第1篇" 保持可被页眉规则识别）；
      4. 保留英文缩写与多字符数值 token 两侧的空格（"GB/T 5185—2005"）。
    """
    if not text:
        return ""
    cur = text
    # 固定迭代 3 次即可收敛（"a b c" 需 2 次），
    # 不用 while 循环是为了避免在长文本上出现意料之外的连锁合并。
    for _ in range(3):
        new = _CJK_SPACE_RE.sub("", cur)
        new = _HAN_SINGLE_DIGIT_RE.sub("", new)
        if new == cur:
            break
        cur = new
    return cur

# 允许的中文/常用字符
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MEANINGFUL_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
# 替换符与私用区/控制符
_GARBAGE_CHARS_RE = re.compile(
    r"[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f\ue000-\uf8ff]"
)
# Base64/二进制残留（连续无意义字母数字混排）
_BASE64_NOISE_RE = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


def _is_structural(line: str) -> bool:
    """是否为必须保留的结构化内容（标记行或 Markdown 表格行）"""
    if any(m in line for m in STRUCTURAL_MARKERS):
        return True
    # Markdown 表格行：包括只由 | 与 - 组成的分隔行
    return bool(_MD_TABLE_ROW_RE.match(line))


# ----------------------------------------------------------------------
# 乱码判定
# ----------------------------------------------------------------------
def garbage_score(line: str) -> float:
    """
    给一行打"乱码分"（0~1，越高越像乱码）。

    判据：
      - 替换符/私用区/控制符占比；
      - 有效字符（中英文数字）占比过低；
      - 连续符号堆叠（如 "．，，")))(("）；
      - 非中文的"类字母"符号占比异常（字体缺失会把汉字映成拉丁生僻字母）。
    """
    s = line.strip()
    if not s:
        return 0.0
    if _is_structural(s):
        return 0.0

    total = len(s)
    garbage = len(_GARBAGE_CHARS_RE.findall(s))
    meaningful = len(_MEANINGFUL_RE.findall(s))
    score = 0.0

    if garbage:
        score += min(garbage / total * 2.0, 1.0)
    # 有效字符太少
    if meaningful / total < 0.5:
        score += (0.5 - meaningful / total) * 1.4
    # 连续符号
    if re.search(r"[\W_]{6,}", s, re.U) and not _CJK_RE.search(s):
        score += 0.4
    # base64 残留
    if _BASE64_NOISE_RE.search(s):
        score += 0.6
    # 生僻拉丁/希腊字母堆叠且无中文（字体缺失典型特征）
    if not _CJK_RE.search(s):
        odd = len(re.findall(r"[\u0250-\u036f\u0370-\u03ff\u0400-\u04ff]", s))
        if odd >= 3:
            score += 0.4
    return min(score, 1.0)


def is_garbage(line: str, threshold: float = 0.6) -> bool:
    return garbage_score(line) >= threshold


def is_watermark_line(line: str) -> bool:
    """规则型水印/页眉页脚"""
    s = line.strip()
    if not s:
        return False
    if _is_structural(s):
        return False
    if _WATERMARK_KEYWORDS.search(s):
        return True
    if len(s) <= 12 and (_PAGE_NUMBER_RE.match(s) or _ROMAN_PAGE_RE.match(s)):
        return True
    # 极短的纯符号装饰
    if len(s) <= 6 and _SYMBOL_ONLY_RE.match(s):
        return True
    return False


# ----------------------------------------------------------------------
# 重复度水印检测
# ----------------------------------------------------------------------
def detect_repeated_watermarks(
    lines: Sequence[str],
    min_repeats: int = 3,
    min_ratio: float = 0.15,
    edge_window: int = 3,
) -> Set[str]:
    """
    找出"在行首/行尾高频重复"的文本，视为水印/页眉页脚。

    关键设计：只统计每行在**文档流中的位置**（开头 edge_window 行 /
    结尾 edge_window 行），因为页眉页脚必然出现在这些位置；
    正文里的高频词不会整体占据这些位置，从而避免误删。

    另外也处理"同一长行在文档中重复出现"（分页导致）的情形。
    """
    n = len(lines)
    if n < min_repeats * 2:
        return set()

    counter: Counter = Counter()
    for i, line in enumerate(lines):
        s = line.strip()
        if len(s) < 2 or len(s) > 80:
            continue
        if _is_structural(s):
            continue
        # 位置加权：文档首尾（页眉页脚位置）才计数
        if i < edge_window or i >= n - edge_window:
            counter[s] += 1

    threshold = max(min_repeats, int(n * min_ratio))
    watermarks = {s for s, c in counter.items() if c >= threshold and c >= min_repeats}

    # 再补两轮：
    #  (a) 全篇重复出现、且命中水印关键词的行（如"扫描全能王"出现在每页中部）；
    #  (b) 全篇重复出现且**很短**的行（页眉/页脚通常很短），
    #      限制长度是为了不误删正文里正常重复的段落。
    if n >= 20:
        full = Counter(
            s.strip()
            for s in lines
            if 2 <= len(s.strip()) <= 80 and not _is_structural(s.strip())
        )
        for s, c in full.items():
            if c < max(4, int(n * 0.05)):
                continue
            if _WATERMARK_KEYWORDS.search(s) or _NAVIGATION_RE.match(s):
                watermarks.add(s)
    return watermarks


# ----------------------------------------------------------------------
# 主清洗入口
# ----------------------------------------------------------------------
def clean_document_text(
    text: str,
    drop_garbage: bool = True,
    drop_watermarks: bool = True,
    dedupe_paragraphs: bool = True,
    keep_short_lines: bool = False,
    min_line_len: int = 2,
    is_ocr: bool = False,
) -> Dict[str, object]:
    """
    对整篇文档做去噪。

    返回 {text, stats}；stats 记录各环节删了多少，便于审计
    （"删了什么"必须可解释，不能静默丢内容）。

    is_ocr=True 时额外做 CJK 去空格（Tesseract 中文识别会在字间插空格）。
    """
    text = normalize_text(text or "")
    # 顺序很重要：先按"行首页码 + 页眉"剥离，再做 CJK 去空格。
    # 反过来的话，"50 第1篇 机电工程技术" 会先被去空格成
    # "50第1篇机电工程技术"，页码与篇名粘在一起，页眉规则就失效了
    # （实测会把整行页眉留在正文里）。
    raw_lines = [
        strip_leading_navigation(strip_page_numbers(ln)) for ln in text.split("\n")
    ]
    if is_ocr:
        raw_lines = [despace_cjk(ln) for ln in raw_lines]
    stats = {
        "input_lines": len(raw_lines),
        "garbage_removed": 0,
        "watermark_removed": 0,
        "duplicate_removed": 0,
        "short_removed": 0,
        "navigation_removed": 0,
    }

    watermarks: Set[str] = set()
    if drop_watermarks:
        watermarks = detect_repeated_watermarks(raw_lines)

    kept: List[str] = []
    seen: Set[str] = set()

    for line in raw_lines:
        s = line.strip()
        if not s:
            if kept and kept[-1] != "":
                kept.append("")
            continue

        # 结构化标记（表格/图片）无条件保留
        if _is_structural(s):
            kept.append(s)
            continue

        # 页眉/版式导航文字（"第1篇 机电工程技术"、"续表"…）
        if drop_watermarks and is_navigation_line(s):
            stats["navigation_removed"] += 1
            continue

        if drop_watermarks and (is_watermark_line(s) or s in watermarks):
            stats["watermark_removed"] += 1
            continue

        if drop_garbage and is_garbage(s):
            stats["garbage_removed"] += 1
            continue

        if not keep_short_lines and not _CJK_RE.search(s) and len(s) < min_line_len:
            stats["short_removed"] += 1
            continue

        if dedupe_paragraphs and len(s) >= 8:
            if s in seen:
                stats["duplicate_removed"] += 1
                continue
            seen.add(s)

        kept.append(s)

    while kept and kept[0] == "":
        kept.pop(0)
    while kept and kept[-1] == "":
        kept.pop()

    stats["output_lines"] = len(kept)
    return {"text": "\n".join(kept), "stats": stats}


def summarize_stats(stats: Dict[str, int]) -> str:
    return (
        f"共 {stats.get('input_lines', 0)} 行 → {stats.get('output_lines', 0)} 行"
        f"（水印/页眉 {stats.get('watermark_removed', 0)}，"
        f"版式导航 {stats.get('navigation_removed', 0)}，"
        f"乱码 {stats.get('garbage_removed', 0)}，"
        f"重复 {stats.get('duplicate_removed', 0)}，"
        f"过短 {stats.get('short_removed', 0)}）"
    )


def split_text_blocks(text: str) -> List[Tuple[str, str]]:
    """
    把纯文本切成块，识别 `[表格]` / `[图片]` 标记并保持其完整性。

    为什么需要它：PDF/OCR 路径拿到的是**纯文本**，表格在其中只是一段
    以 `[表格]` 开头、后接 Markdown 行的文本。若不单独切出来：
      - 表格会被当成普通段落，被分块器从中间切开，行列关系丢失；
      - 检索结果无法标记 `has_table`，回答时也就不会提示"结合原表核对"。

    返回 [(kind, text)]，kind ∈ {text, table, image}。
    表格块会连同其 Markdown 正文一起返回。
    """
    blocks: List[Tuple[str, str]] = []
    current_table: List[str] = []
    current_text: List[str] = []

    def flush_table():
        nonlocal current_table
        if current_table:
            blocks.append(("table", "\n".join(current_table).strip()))
            current_table = []

    def flush_text():
        nonlocal current_text
        if current_text:
            body = "\n".join(current_text).strip()
            if body:
                blocks.append(("text", body))
            current_text = []

    for raw in (text or "").split("\n"):
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("[表格"):
            flush_text()
            current_table = [stripped]
            continue
        if stripped.startswith("[图片"):
            flush_text()
            flush_table()
            blocks.append(("image", stripped))
            continue
        # Markdown 表格行属于当前表格
        if current_table and _MD_TABLE_ROW_RE.match(stripped):
            current_table.append(stripped)
            continue
        if current_table:
            flush_table()
        if stripped:
            current_text.append(stripped)

    flush_table()
    flush_text()
    return blocks


if __name__ == "__main__":  # pragma: no cover
    demo = """扫描全能王
第一章 工程管理
　　工程网络计划技术既是一种计划方法，也是一种动态控制方法。
．，，))(( ！！！ ??????
第1页 共20页
　　工程网络计划技术既是一种计划方法，也是一种动态控制方法。
关注公众号获取更多资料
[表格] 序号 | 项目 | 比例
1 | 水泥 | 35%
扫描全能王
"""
    out = clean_document_text(demo)
    print(out["text"])
    print("---")
    print(summarize_stats(out["stats"]))
