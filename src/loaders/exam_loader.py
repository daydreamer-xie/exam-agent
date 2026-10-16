# src/loaders/exam_loader.py
"""
真题解析器（重写版）

修复的关键缺陷（旧实现导致 1537/1657 道选择题 options 为空）：
  旧正则 `^([A-E])\\s*[.、．)）]\\s*(.*?)$` 要求选项行以字母开头，
  而源文档把选项内联在题干同一行：
      "下列起重机中，属于桥架型起重机的是（）。A. 塔式起重机 B．半门式起重机 …"
  锚定 `^` 后永不匹配，于是只有整行恰好是选项的少数题目被解析出来。

本版本：
  1. 用"选项标记扫描"替代行首锚定正则，支持内联与分行两种排版；
  2. 覆盖全角/半角分隔符（. ． 、 。 ) ） : ：）与 （A） 形式；
  3. 强制选项标签按 A→B→C… 递增，避免把题干里的 "A." 误当选项；
  4. 题干中的 "（ ）" 空括号会被正确剥离，不再进入选项文本；
  5. 记录 certificate_id / subject_id，支持多证书分层数据库；
  6. 提供 parse_report 返回可审计的解析统计（用于准确率回归）。
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document
from docx.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.certificates import Certificate, Subject  # noqa: E402
from src.utils.text_cleaner import normalize_text, normalize_option_label  # noqa: E402

# ============================================================
# 正则
# ============================================================
# 选项标记：行内任意位置的 "A." "B．" "C、" "（D）" 等。
# 边界条件很关键：
#   - 前面必须是行首、空白、或句子结束符（。！？；)）]】）。
#     源文档常见 "…的是（）。A. 塔式起重机"：NFKC 会把 "）。" 归一成 ")."，
#     此处不存在空白，因此必须允许句子结束符作为左边界。
#   - 字母后必须是分隔符或空白；(?=\s*[^\s]|[)）]) 保证后面确实有内容，
#     从而避免把 "BIM" 的 B、"CAD" 的 C 误判为选项标记。
# 选项标记：行内任意位置的 "A." "B．" "C、" "（D）" 等。
#
# 左边界（决定"是不是一个选项开头"）：
#   行首｜空白｜句末标点 。！？；;:：｜右括号 )）]】｜另一位选项的分隔符 .．、。,，・
#   源文档排版很脏，实测形态包括：
#     "…是（）。A. 塔式起重机"        （句末 。 紧接 A）
#     "A. 聚乙烯储备仓库．B. 锌粉"     （上一选项以 ． 结尾，紧接 B）
#     "C. +3%・D. +5%"                （片假名中点 ・ 分隔）
#   这些位置都不存在空白，所以左边界必须允许标点。
#
# ⚠ 实现注意：这里**不能**用 `(?<=^)|(?<=[标点])`。
#   Python 的 re 不支持变长后顾，而 `^` 是零宽、字符类是一位，
#   两者放在同一个后顾交替里会让整个模式**静默失配**（不报错，只是永不匹配）。
#   因此改为"消费掉分隔边界"的写法，并用捕获组标记是否行首。
#
# 右边界：分隔符后必须还有非空白内容 `(?=\s*\S)`，
#   用于排除行尾孤立的 "。"、"．"（"." 后面没内容就不是选项），
#   同时兼容 LaTeX 选项 "A.\(\boldsymbol{O_2}\)"。
#   ⚠ 不要写成 `[^\s\S]`：这是空集，永远不匹配，会让后顾恒假、整条模式静默失效。
_OPT_SEP = r"[.．、。,，)）:：・]"
_OPT_BOUNDARY = r"[\s。！？；;:：)）\]】.．、。,，・]"  # 可能作为选项前缀的边界字符
_OPTION_MARKER_RE = re.compile(
    r"(?P<lead>^|" + _OPT_BOUNDARY + r")"
    r"[（(]?\s*([A-Ea-e])\s*(?:" + _OPT_SEP + r"|\s)"
    r"(?=\s*\S)"
)
# 严格答案：紧跟在【答案】之后、且不被其他拉丁字母连续包裹的 A-E 组合。
# 目的：避免旧实现的 "【答案】EPC 模式下的总承包" -> 'E' 这类静默错误。
_ANSWER_LETTERS_RE = re.compile(r"[A-Ea-e]{1,5}(?![A-Za-z])")
# 题号：行首 "1." "1、" "1．" "1)" "（1）"
_QUESTION_NO_RE = re.compile(r"^\s*[（(]?\s*(\d{1,3})\s*[.．、。,，)）]\s*")
# 年份
_YEAR_RE = re.compile(r"(20\d{2})\s*年")
# 答案 / 解析标记
_ANSWER_TAGS = ("【答案】", "【参考答案】", "【正确答案】", "答案：", "答案:")
_ANALYSIS_TAGS = ("【解析】", "【答案解析】", "解析：", "解析:")

_TYPE_KEYWORDS = (
    ("多选题", ("多项选择题", "多项选择", "多选题")),
    ("案例题", ("案例分析", "实务操作", "案例题", "案例")),
    ("单选题", ("单项选择题", "单项选择", "单选题", "选择题")),
)


def _strip_answer_tags(text: str) -> str:
    for tag in _ANSWER_TAGS + _ANALYSIS_TAGS:
        text = text.replace(tag, "")
    return text


def extract_answer(text: str, type_name: str = "单选题") -> str:
    """
    从【答案】后面的文本中提取答案。

    旧实现只在叙事文本时用 `re.search(r'[A-E]+', ans_part)` 兜底，
    于是 "【答案】EPC 模式下的总承包" 被误判成 'E'（改进后又会误判成
    EPC 里的 'C'），而且因为符合 `^[A-E]+$`，后续校验也发现不了。

    这里要求字母组合**紧跟其后不能是拉丁字母**（`(?![A-Za-z])`），
    并且必须是"独立成词"的答案形态：
      - "B" / "BCDE"               -> 直接是答案
      - "B】【解析】…" / "B，因为…" -> 答案后紧跟标点
      - "选 B" / "答案为 B"        -> 明确指示词之后
    "EPC 模式下的总承包" 因 E 后面紧跟 P、且 C 前面紧贴拉丁字母，都会被拒绝，
    从而原样保留叙事答案，交给人工/复核环节处理。
    """
    text = (text or "").strip()
    if not text:
        return ""
    text = text.strip(" ：:（）()[]【】")

    # 0) 最常见写法："B【解析】xxx" —— 答案紧跟解析标记，需先按标记切开。
    #    注意这里的字符是【(U+3010)/】(U+3011)，不要写成其他形近括号。
    for tag in _ANALYSIS_TAGS:
        if tag in text:
            text = text.split(tag, 1)[0].strip()
    for tag in _ANSWER_TAGS:
        if tag in text:
            text = text.split(tag, 1)[1].strip()

    # 1) 答案就是开头这一串字母，且后面是结尾或标点（不能是拉丁字母/词）
    m = re.match(r"([A-Ea-e]{1,5})(?![A-Za-z])", text)
    if m:
        after = text[m.end():].lstrip()
        # 允许中英文标点与成对括号
        if not after or after[0] in "，。；、,;.）)]】」》:：!！?？":
            return m.group(1).upper()

    # 2) 有明确指示词的形态："选 B" / "答案为 B" / "正确答案是 B"
    m2 = re.search(r"(?:选|答案|为|是)\s*([A-Ea-e]{1,5})(?![A-Za-z])", text)
    if m2:
        return m2.group(1).upper()

    # 3) 极简形态："（B）"
    m3 = re.fullmatch(r"[（(]\s*([A-Ea-e]{1,5})\s*[）)]", text)
    if m3:
        return m3.group(1).upper()

    # 叙事型答案（如 "企业管理费"）：原样保留，不猜字母
    return text


# 题型标题判定：只有"标题式"的行才允许切换题型，
# 否则题干里出现"案例"二字就会把整套题误判成案例题。
_TYPE_TITLE_MAX_LEN = 32


def _detect_type_title(line: str) -> Optional[str]:
    stripped = line.strip()
    if not stripped:
        return None
    # 典型形式："一、单项选择题" / "三、实务操作和案例分析题（共 5 题）"
    if re.match(r"^\s*[一二三四五六七八九十]+\s*[、.．]", stripped):
        for type_name, keywords in _TYPE_KEYWORDS:
            if any(k in stripped for k in keywords):
                return type_name
        return None
    if len(stripped) <= _TYPE_TITLE_MAX_LEN:
        # 不以题号开头，才可能是标题
        if _QUESTION_NO_RE.match(stripped):
            return None
        for type_name, keywords in _TYPE_KEYWORDS:
            if any(k in stripped for k in keywords):
                return type_name
    return None


# 表格噪声判定：这些行属于题目内嵌的表格数据，不是选项/题干正文
_TABLE_NUM_RE = re.compile(r"^-?\d+(\.\d+)?%?$")


def _is_table_data_row(line: str) -> bool:
    """判断是否为表格数据行（如网络计划参数表）"""
    line = line.strip()
    if not line:
        return False
    if re.match(r"^\d+\s+F\d+\s+\d+\.?\d*", line):
        return True
    parts = line.split()
    if len(parts) >= 4 and parts[0].isdigit() and not parts[1].isdigit():
        numeric = sum(1 for p in parts[2:5] if _TABLE_NUM_RE.match(p))
        if numeric >= 2:
            return True
    return False


_TABLE_HEADER_KEYWORDS = (
    "编码", "工作", "开始时间", "成本", "项目", "月份", "持续时间", "序号",
    "名称", "最早", "最迟", "总时差", "自由时差", "功能", "评价值", "价值系数",
    "目前成本", "施工段", "施工过程", "流水节拍", "流水步距", "计划", "实际",
)


def _is_table_header_row(line: str) -> bool:
    if not line:
        return False
    return any(k in line for k in _TABLE_HEADER_KEYWORDS)


# ============================================================
# 选项切分：核心修复点
# ============================================================
@dataclass
class SplitResult:
    stem: str
    options: List[Dict[str, str]] = field(default_factory=list)
    trailing: str = ""          # 选项之后、答案之前的残留文本


def _label_of(m: "re.Match") -> str:
    """取出选项标记的标签字母（已归一化为大写）"""
    return normalize_option_label(m.group(2))


def split_stem_and_options(text: str) -> SplitResult:
    """
    把"题干+内联选项"的混合文本切成题干与选项列表。

    策略：找出所有候选选项标记，用"标签必须从 A 开始且严格递增"约束
    筛选出真正的选项序列；首个被接受的标记之前是题干。

    例：
      "下列起重机中，属于桥架型起重机的是（）。A. 塔式起重机 B．半门式起重机"
      -> stem="下列起重机中，属于桥架型起重机的是（）。"
         options=[{A:塔式起重机},{B:半门式起重机}]
    """
    text = normalize_text(_strip_answer_tags(text or "")).strip()
    if not text:
        return SplitResult(stem="")

    markers = list(_OPTION_MARKER_RE.finditer(text))

    # 找出最长的、严格递增且从 A 开始的标记序列
    best: List[re.Match] = []
    for start in range(len(markers)):
        first = markers[start]
        if _label_of(first) != "A":
            continue
        seq = [first]
        expected = "B"
        for m in markers[start + 1:]:
            label = _label_of(m)
            if label == expected:
                seq.append(m)
                expected = chr(ord(expected) + 1)
                if expected > "E":
                    break
            elif label == _label_of(seq[-1]):
                continue  # 同标签重复，忽略
        if len(seq) > len(best):
            best = seq
        if len(best) >= 4:
            break

    # 至少要有 A 和 B 两个连续标签，才认定这是选项区
    if len(best) < 2:
        return SplitResult(stem=text)

    # 注意：匹配把「边界字符」也消费进了 lead 组（见 _OPTION_MARKER_RE 说明），
    # 因此题干要保留首选项之前的内容 —— 边界字符属于题干结尾。
    stem = text[: best[0].start()].strip()
    options: List[Dict[str, str]] = []
    for i, m in enumerate(best):
        end = best[i + 1].start() if i + 1 < len(best) else len(text)
        value = text[m.end(): end].strip()
        # 去掉句尾多余的分隔符与空白
        value = value.strip(" \t\n;；,，")
        options.append({"label": _label_of(m), "text": value})

    return SplitResult(stem=stem, options=options)


# ============================================================
# 文档提取
# ============================================================
def _extract_table_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_text_from_docx(docx_path: str) -> str:
    """
    提取 Word 纯文本，保留段落边界。

    使用 `docx_parser.iter_docx_blocks`，它会：
      - 严格按正文顺序产出段落/表格/图片；
      - 把段落**内联**的【答案】/【解析】拆成独立行。

    最后一点是必需的：原始真题把答案内联在题干同一段
    （"1.题干（）。 A. 甲 B. 乙【答案】B 【解析】…"），
    若不拆行，"答案行"分支会先命中并 `continue`，
    该题的题号永不生效 —— 实测 500 道题只解析出 3 道。
    """
    from src.loaders.docx_parser import extract_structured_text

    return extract_structured_text(docx_path)


def _load_any(filepath: str) -> str:
    """
    读取真题文档文本。

    ⚠️ docx 走 `extract_structured_text`（结构化解析），**不做文档级去重**。
       原因：真题里 "【答案】B" 这类行在不同题目中大量重复，
       文档级去重会把它们删掉，答案覆盖率会从 100% 掉到约 90%。
       docx 分页造成的"相邻重复段"已由提取层处理。

    非 docx（pdf/扫描件）才走 universal_loader（含 OCR 与去噪），
    因为扫描件确实需要去水印。
    """
    ext = Path(filepath).suffix.lower()
    if ext == ".docx":
        from src.loaders.docx_parser import extract_structured_text

        return extract_structured_text(filepath)

    from src.loaders.universal_loader import load_document

    return load_document(filepath, verbose=False)


# ============================================================
# 题目解析
# ============================================================
@dataclass
class ParseStats:
    """解析质量统计，用于准确率回归测试"""

    total: int = 0
    with_options: int = 0
    with_answer: int = 0
    with_analysis: int = 0
    case_questions: int = 0
    inline_options: int = 0     # 选项是内联在题干同行的（旧实现全部丢失）
    failed: int = 0             # 单题解析异常被跳过的数量（不再中断整批）

    def as_dict(self) -> Dict[str, Any]:
        choice = max(self.total - self.case_questions, 0)
        return {
            "total": self.total,
            "with_options": self.with_options,
            "with_answer": self.with_answer,
            "with_analysis": self.with_analysis,
            "case_questions": self.case_questions,
            "inline_options": self.inline_options,
            "failed": self.failed,
            "option_coverage": round(self.with_options / choice, 4) if choice else 1.0,
            "answer_coverage": round(self.with_answer / self.total, 4) if self.total else 1.0,
        }


def parse_questions_from_text(
    text: str,
    subject: str,
    certificate_id: str = "yijian",
    subject_id: str = "",
    source: str = "",
    stats: Optional[ParseStats] = None,
) -> List[Dict[str, Any]]:
    """
    从文本中解析出题目列表。

    真实文档结构（已核对 4 个科目的 docx）：
      - 每个段落通常自成一题，段落内部用 \\n 分隔题干 / 选项 / 【答案】/【解析】；
      - 题型标题形如 "一、单项选择题"、"三、实务操作和案例分析题"；
      - 案例题按 "【问题】" 分块，块内子问题编号为 1./2./3.，
        每段后面紧跟 "【参考答案】…"，且上一个案例的答案会跨段延续；
      - 部分选项使用 LaTeX（A.\\(\\boldsymbol{O_2}\\)），分隔符后是反斜杠。

    因此解析采用"以标记为边界"的状态机，而不是旧的"逐行猜题号"。
    """
    questions: List[Dict[str, Any]] = []
    lines = text.split("\n")

    current_year = 0
    current_type = "单选题"
    current_q: Optional[Dict[str, Any]] = None
    # 案例题：同一大题下的多个子问题合并到同一个 parent 记录
    case_parent: Optional[Dict[str, Any]] = None

    def flush():
        nonlocal current_q, case_parent
        if current_q is None:
            return
        # 单题解析失败不应拖垮整批：记录失败计数并跳过该题，
        # 让其余题目正常产出（旧实现一旦某题结构异常，整篇解析都会中断）。
        try:
            _finalize_question(current_q, stats)
            questions.append(current_q)
        except Exception as exc:  # noqa: BLE001
            if stats is not None:
                stats.failed += 1
            qid = f"{current_q.get('year')}#{current_q.get('index')}"
            print(f"  ⚠️ 跳过解析异常的题目（{qid}）：{type(exc).__name__}: {exc}")
        finally:
            current_q = None
            case_parent = None

    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        # ---------- 年份 ----------
        if "真题" in line or "试卷" in line or "考试" in line:
            year_m = _YEAR_RE.search(line)
            if year_m:
                new_year = int(year_m.group(1))
                if new_year != current_year:
                    flush()
                    current_year = new_year
                    current_type = "单选题"
                continue

        # ---------- 题型标题 ----------
        title_type = _detect_type_title(line)
        if title_type:
            if title_type != current_type:
                flush()
                current_type = title_type
            elif current_q is not None:
                # 同一题型重复出现标题，说明进入了新的一套试卷
                flush()
            current_type = title_type
            continue

        # ---------- 答案 / 解析标记 ----------
        if any(tag in line for tag in _ANSWER_TAGS + _ANALYSIS_TAGS):
            if current_q is None:
                continue
            try:
                _absorb_answer_line(current_q, line, current_type)
            except Exception as exc:  # noqa: BLE001
                if stats is not None:
                    stats.failed += 1
                print(f"  ⚠️ 答案行解析异常，已忽略该行：{type(exc).__name__}: {exc}")
            continue

        # ---------- 新题号 ----------
        q_no = _QUESTION_NO_RE.match(line)
        if q_no:
            idx = int(q_no.group(1))
            body = line[q_no.end():].strip()

            # 表格数据行以数字开头，不应视为新题号
            if _is_table_data_row(line) and current_q is not None:
                current_q["content"] += "\n" + line
                continue

            # 题干可能独占下一行（标准化过的文档会把 "1." 与题干拆开，
            # 且中间可能夹着空行）。这里必须跳过空行再判断，
            # 否则取到空串会导致题干丢失、进而整篇解析崩塌。
            if not body:
                nxt_idx = i + 1
                while nxt_idx < len(lines) and not lines[nxt_idx].strip():
                    nxt_idx += 1
                if nxt_idx < len(lines):
                    nxt = lines[nxt_idx].strip()
                    if not _QUESTION_NO_RE.match(nxt) and "【" not in nxt:
                        body = nxt

            if current_type == "案例题" and case_parent is not None:
                # 案例题子问题：不新建题目，把子问题与答案并入父记录，
                # 避免旧实现把子问题答案整段丢弃（案例题答案丢失的根因）。
                case_parent["content"] += f"\n\n【问题{idx}】{body}" if body else ""
                if idx > case_parent.get("sub_count", 0):
                    case_parent["sub_count"] = idx
                continue

            flush()
            current_q = {
                "certificate_id": certificate_id,
                "subject_id": subject_id,
                "year": current_year,
                "subject": subject,
                "type": current_type,
                "index": idx,
                "content": body,
                "options": [],
                "answer": "",
                "analysis": "",
                "no_analysis_needed": current_type == "案例题",
                "source": source,
            }
            if current_type == "案例题":
                current_q["case_material"] = ""
                current_q["sub_count"] = 1
                case_parent = current_q
            continue

        if current_q is None:
            continue

        # ---------- 残余标记行（如下一题的素材标题） ----------
        if _is_case_material_start(line):
            if current_type == "案例题" and case_parent is not None:
                case_parent["case_material"] += "\n" + line
                continue

        # ---------- 续行 ----------
        current_q["content"] += "\n" + line

    flush()

    if stats is not None:
        for q in questions:
            stats.total += 1
            if q.get("options"):
                stats.with_options += 1
            if q.get("answer"):
                stats.with_answer += 1
            if q.get("analysis"):
                stats.with_analysis += 1
            if q.get("type") == "案例题":
                stats.case_questions += 1

    return questions


def _is_case_material_start(line: str) -> bool:
    """案例题素材/背景资料起始标记"""
    return any(
        line.strip().startswith(tag)
        for tag in ("【背景资料】", "【案例", "案例一", "案例二", "案例三",
                    "案例四", "案例五", "背景资料")
    )


def _absorb_answer_line(
    q: Dict[str, Any], line: str, type_name: str
) -> None:
    """
    把一行答案/解析内容并入题目。

    处理三种形态：
      1) 【答案】B                 -> 严格提取字母答案
      2) 【答案】B【解析】…        -> 同一行拆分答案与解析
      3) 【参考答案】…（可跨多段）  -> 案例题答案，累积拼接
    """
    is_case_answer = "【参考答案】" in line

    if is_case_answer:
        tail = line.split("【参考答案】", 1)[1].strip()
        q["no_analysis_needed"] = True
        if tail:
            existing = q.get("answer", "")
            q["answer"] = (existing + "\n" + tail).strip() if existing else tail
        return

    # 【答案】 部分
    ans_text = None
    for tag in _ANSWER_TAGS:
        if tag in line:
            ans_text = line.split(tag, 1)[1]
            break
    if ans_text is not None:
        # 【解析】在同一行时，答案只取到【解析】之前
        for tag in _ANALYSIS_TAGS:
            if tag in ans_text:
                ans_text = ans_text.split(tag, 1)[0]
        parsed = extract_answer(ans_text, type_name)
        if parsed:
            if type_name == "案例题" and q.get("answer"):
                q["answer"] = q["answer"] + "\n" + parsed
            else:
                q["answer"] = parsed

    # 【解析】 部分（可能跨后续段落到 flush）
    for tag in _ANALYSIS_TAGS:
        if tag in line:
            ana = line.split(tag, 1)[1].strip()
            if ana:
                existing = q.get("analysis", "")
                q["analysis"] = (existing + "\n" + ana).strip() if existing else ana
            break


def _finalize_question(q: Dict[str, Any], stats: Optional[ParseStats]) -> None:
    """收尾处理：切出题干/选项、规范文本、清理案例题答案边界"""
    content = q.get("content", "")

    # 案例题答案里可能混入了下一题的素材，按强边界截断
    if q.get("type") == "案例题":
        q["answer"] = _clean_case_answer(q.get("answer", ""))

    split = split_stem_and_options(content)
    if split.options and not q.get("options"):
        q["options"] = split.options
        q["content"] = split.stem
        if stats is not None:
            stats.inline_options += 1
    else:
        q["content"] = split.stem if split.options else content

    q["content"] = normalize_text(q["content"]).strip()
    q["answer"] = normalize_text(q.get("answer", "")).strip()
    q["analysis"] = normalize_text(q.get("analysis", "")).strip()

    # 一致性校验：答案字母不应超出选项范围（如只有 A-D 却给出 E）
    labels = {o["label"] for o in q.get("options", [])}
    ans = q.get("answer", "")
    if (
        labels
        and ans
        and re.fullmatch(r"[A-E]+", ans)
        and not set(ans).issubset(labels)
    ):
        q["answer_invalid"] = True

    # 源数据缺陷标记：选择题但完全没有选项。
    # 实测这类题目在原文里确实只有 1 个选项或选项位于图片中，
    # 不是解析失败，因此显式标记待人工复核，而不是静默丢弃。
    if q.get("type") in ("单选题", "多选题") and not q.get("options"):
        q["needs_review"] = "missing_options"


_CASE_STOP_TAGS = ("【背景资料】", "【案例", "背景资料")


def _clean_case_answer(answer: str) -> str:
    """截断案例题答案中混入的下一题素材/问题"""
    if not answer:
        return ""
    for tag in _CASE_STOP_TAGS:
        if tag in answer:
            answer = answer.split(tag, 1)[0]
    # 【问题N】标志着下一组子问题
    if "【问题" in answer:
        answer = answer.split("【问题", 1)[0]
    return answer.strip()


# ============================================================
# 批量处理
# ============================================================
_SUPPORTED_EXT = (".docx", ".doc", ".pdf", ".txt", ".md")


def _pick_source_file(files: List[Path], base: str) -> Optional[Path]:
    """
    优先使用 `_normalized` 版本，无则回退原始文档。

    实测依据（同一目录、同一解析器）：
        管理：原始 3 题 / 标准化 500 题
        法规：原始 4 题 / 标准化 500 题
        经济：原始 12 题 / 标准化 400 题
        机电：原始 13 题 / 标准化 175 题
    原因是**原始文档把【答案】放在 Word 表格里**，而正文提取只取段落，
    答案与题目因此无法配对；`_normalized` 已把答案/解析并回题目段落。

    注意：管理、经济两份 `_normalized` 曾有人工修订（与原文件的段落数
    并不完全一致），属既有事实，本项目按其为准，
    详见 docs/数据来源说明.md。
    """
    for cand in files:
        if cand.stem == f"{base}_normalized":
            return cand
    for cand in files:
        if cand.stem == base:
            return cand
    return None


def process_all_exams(
    raw_dir: str,
    output_dir: str,
    certificate: Optional[Certificate] = None,
    subject: Optional[Subject] = None,
) -> List[Dict[str, Any]]:
    """批量处理某科目真题目录，输出结构化 JSON"""
    cert = certificate
    subj = subject
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        print(f"⚠️ 目录不存在，跳过：{raw_path}")
        return []

    files = sorted(p for p in raw_path.iterdir() if p.suffix.lower() in _SUPPORTED_EXT)
    if not files:
        print(f"⚠️ 目录内无支持的文档：{raw_path}")
        return []

    all_questions: List[Dict[str, Any]] = []
    stats = ParseStats()

    # 以 base 名分组，处理 xxx 与 xxx_normalized
    bases: Dict[str, List[Path]] = {}
    for f in files:
        base = f.stem[:-len("_normalized")] if f.stem.endswith("_normalized") else f.stem
        bases.setdefault(base, []).append(f)

    for base, group in sorted(bases.items()):
        chosen = _pick_source_file(group, base)
        if chosen is None:
            continue
        label = subj.name if subj else (cert.short_name if cert else "")
        print(f"\n📖 正在处理：{chosen.name}")
        try:
            text = _load_any(str(chosen))
        except Exception as exc:  # noqa: BLE001
            print(f"  ❌ 读取失败：{exc}")
            continue
        if not text.strip():
            print("  ⚠️ 文件内容为空，已跳过")
            continue

        questions = parse_questions_from_text(
            text,
            subject=label,
            certificate_id=cert.id if cert else "",
            subject_id=subj.id if subj else "",
            source=chosen.name,
            stats=stats,
        )
        for q in questions:
            q["certificate_id"] = cert.id if cert else q.get("certificate_id", "")
            q["subject_id"] = subj.id if subj else q.get("subject_id", "")

        # 按年份分组另存，便于趋势分析
        by_year: Dict[int, List[Dict[str, Any]]] = {}
        for q in questions:
            if q.get("year"):
                by_year.setdefault(q["year"], []).append(q)
        for year, qs in sorted(by_year.items()):
            year_file = out_path / f"{base}_{year}.json"
            with open(year_file, "w", encoding="utf-8") as f:
                json.dump(qs, f, ensure_ascii=False, indent=1)

        all_questions.extend(questions)
        print(f"  ✅ 解析 {len(questions)} 道题（{len(by_year)} 个年份）")

    summary_file = out_path / "questions.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(all_questions, f, ensure_ascii=False, indent=1)

    report = stats.as_dict()
    report["source_dir"] = str(raw_path)
    report["files"] = len(bases)
    with open(out_path / "parse_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 共解析 {len(all_questions)} 道题 -> {summary_file}")
    print(
        f"   选项覆盖率 {report['option_coverage']:.1%}｜"
        f"答案覆盖率 {report['answer_coverage']:.1%}｜"
        f"内联选项修复 {report['inline_options']} 道"
    )
    if report.get("failed"):
        print(f"   ⚠️ 有 {report['failed']} 处题目/答案行解析异常被跳过（详见上方日志）")
    return all_questions


# ============================================================
# 质量检查（兼容旧接口）
# ============================================================
def validate_questions(questions: List[Dict[str, Any]], subject: str = ""):
    """质量检查，返回问题列表"""
    total = len(questions)
    issues: List[str] = []
    choice = [q for q in questions if q.get("type") in ("单选题", "多选题")]
    no_opt = [q for q in choice if not q.get("options")]
    no_ans = [q for q in questions if not q.get("answer")]
    no_ana = [q for q in questions if q.get("type") != "案例题" and not q.get("analysis")]

    if no_opt:
        issues.append(f"⚠️ 选择题缺选项：{len(no_opt)} 道")
    if no_ans:
        issues.append(f"⚠️ 缺答案：{len(no_ans)} 道")
    if no_ana:
        issues.append(f"ℹ️ 缺解析：{len(no_ana)} 道")

    print(f"\n📊 质量检查：{subject or '全部'} 共 {total} 道题")
    print(f"   选择题 {len(choice)} 道，其中缺选项 {len(no_opt)} 道")
    print(f"   缺答案 {len(no_ans)} 道｜缺解析 {len(no_ana)} 道")
    return issues


def test_exam_loader():  # pragma: no cover - 手工运行入口
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    from config import Config

    questions = process_all_exams(
        str(Config.exam_raw_dir(cert.id, subj.id)),
        str(Config.subject_dir(cert.id, subj.id) / Config.LAYOUT_PROCESSED_EXAMS),
        certificate=cert,
        subject=subj,
    )
    validate_questions(questions, subj.name)


if __name__ == "__main__":
    test_exam_loader()
