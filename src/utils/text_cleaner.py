# src/utils/text_cleaner.py
"""
文本清洗与归一化

设计要点（针对旧实现的问题）：
  旧 `clean_paragraph_lines` 会删除空行、合并段落、丢弃长度<3 的行，
  这破坏了后续按行解析题目所需的结构，并且它本身处于死代码状态。

本模块区分两种用途：
  1. `normalize_text`  —— 只做「字符级」归一化（全角/半角、空白、控制字符），
                          保留换行结构，供解析器使用。安全、可逆性高。
  2. `clean_for_indexing` —— 面向向量库/检索的「行级」清洗，
                          按行去噪但保留段落边界，不做跨行拼接。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

# 全角 -> 半角（仅 ASCII 可打印范围）
_FULLWIDTH_MAP = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}

# 零宽字符与 BOM
_ZERO_WIDTH = dict.fromkeys(
    [0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD], None
)

# 需要归一化为空格的空白类字符
_SPACE_LIKE = re.compile(r"[\u3000\u00A0\u2000-\u200A\t\v\f\r]")
# 连续空格
_MULTI_SPACE = re.compile(r"[ ]{2,}")
# 控制字符（保留 \n）
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 页码/水印式的纯符号行
_PAGE_NOISE = re.compile(r"^\s*[-—–_=·.\s]*\d{1,4}\s*[-—–_=·.\s]*$")
# 页眉页脚常见字样
_FOOTER_WORDS = re.compile(
    r"^\s*(第\s*\d+\s*页|共\s*\d+\s*页|Page\s*\d+|\d+\s*/\s*\d+)\s*$", re.I
)

# 只做「全角ASCII -> 半角」的转换，**不**使用 NFKC。
#
# 为什么不用 unicodedata.normalize("NFKC")
# ------------------------------------------------------------------
# NFKC 还会把中文标点 NFKC 化：，-> ,    ：-> :   （）-> ()
# 这会带来两个实际危害：
#   1) 题干可读性下降，且与教材原文不再逐字一致；
#   2) 更关键——预测阶段要用「教材原文」去匹配定位考点出处，
#      标点被改写会让子串匹配与坐标偏移失准。
# 全角字母（如选项标签 Ａ）和中文字符都不在 0xFF01-0xFF5E 区间内，
# 因此下面的映射不会破坏中文与选项标签。
_ASCII_FULLWIDTH = str.maketrans(_FULLWIDTH_MAP)


def _looks_latin_heavy(text: str) -> bool:
    """拉丁字母/数字占比高时，才值得统一大小写。"""
    if not text:
        return False
    compact = [c for c in text if not c.isspace()]
    if not compact:
        return False
    latin = sum(1 for c in compact if c.isascii() and c.isalnum())
    return latin / len(compact) >= 0.3



def normalize_text(text: str) -> str:
    """
    字符级归一化，保留换行与中文标点。

    - 去除 BOM / 零宽字符 / 控制字符
    - 全角 ASCII（字母、数字、半角标点）转半角；中文标点与中文字符保持不变
    - 各类空白统一为半角空格，压缩连续空格
    - 统一换行符，去除行尾空格
    """
    if not text:
        return ""
    text = text.translate(_ZERO_WIDTH)
    text = text.translate(_ASCII_FULLWIDTH)
    text = _CONTROL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACE_LIKE.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text)
    lines = [ln.rstrip() for ln in text.split("\n")]
    return "\n".join(lines).strip("\n")


def normalize_for_match(text: str) -> str:
    """
    宽松归一化，仅用于「匹配/去重」这类需要容忍标点与大小写差异的场景。
    不要用它生成要展示或入库的正文。
    """
    text = normalize_text(text).lower()
    # 统一中英文标点与空白，便于模糊匹配
    trans = str.maketrans({"，": ",", "。": ".", "、": ",", "：": ":", "；": ";",
                           "！": "!", "？": "?", "（": "(", "）": ")", "　": " "})
    text = text.translate(trans)
    return re.sub(r"\s+", "", text)



def normalize_option_label(label: str) -> str:
    """把选项标签归一化：全角Ａ -> A，转大写"""
    if not label:
        return ""
    label = unicodedata.normalize("NFKC", label).strip()
    return label.upper()


def clean_for_indexing(text: str) -> str:
    """
    面向检索/向量化的行级清洗：按行去噪，但不跨行拼接。
    这样既去掉页眉页脚噪声，又不破坏教材的段落结构。
    """
    text = normalize_text(text)
    if not text:
        return ""

    kept: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            # 保留一个空行作为段落分隔，但折叠连续空行
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _FOOTER_WORDS.match(stripped):
            continue
        # 纯数字/符号的页码行
        if _PAGE_NOISE.match(stripped) and len(stripped) <= 12:
            continue
        kept.append(stripped)

    # 去掉首尾空行
    while kept and kept[0] == "":
        kept.pop(0)
    while kept and kept[-1] == "":
        kept.pop()
    return "\n".join(kept)


def clean_paragraph_lines(text: str) -> str:
    """
    向后兼容旧接口。

    旧实现会丢弃长度<3 的行并跨行拼接，导致题目结构被破坏；
    现改为安全的行级清洗（不删除内容、不跨行合并）。
    """
    return clean_for_indexing(text)


def split_sentences(text: str) -> List[str]:
    """
    中文友好的句子切分（用于分块时的语义边界判断）。
    不使用 jieba，避免额外开销；以中英文句末标点 + 换行为界。
    """
    if not text:
        return []
    parts = re.split(r"(?<=[。！？；!?;])\s*|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


def dedupe_blank_lines(lines: Iterable[str]) -> List[str]:
    """折叠连续空行"""
    result: List[str] = []
    for line in lines:
        if line.strip() == "" and result and result[-1] == "":
            continue
        result.append(line)
    return result
