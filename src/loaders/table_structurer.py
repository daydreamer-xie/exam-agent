# src/loaders/table_structurer.py
"""
扫描件表格结构还原（无需 OpenCV / img2table）

问题背景
--------
扫描版 PDF 没有文本层，pdfplumber 在它上面**什么都取不到**（实测：
`extract_text` 为空、`find_tables` 为 0、`lines/rects/curves` 全为 0）。
Tesseract 默认只输出纯文本，表格的行列关系会彻底丢失，于是：

    指标  符号  单位  抗拉强度 Rm  MPa  屈服强度 ReL  MPa

模型看到这串文字无法区分哪一列是什么，回答"抗拉强度的单位"时极易串行。

本模块做什么
------------
把「整页 OCR 纯文本」升级为「结构化表格」：

    1. 用行/列投影 + 连续段聚类做**表格线检测**；
    2. 线检测失败时退化为**空白通道检测**（无边框表格也常见）；
    3. 用 Tesseract 的**词级坐标**（image_to_data）把词装回单元格；
    4. 输出 Markdown 表格，与可选中 PDF / docx 路径的产物保持一致。

关键技术选择
------------
- 不引入 OpenCV：形态学用 numpy 的一维连续段分析代替，
  `scipy.ndimage` 可选加速，缺失也能跑；
- 单元格文字按**词框中心**归属，而不是简单按行切分 ——
  后者在列宽不均、文字右对齐时会串列；
- 低置信度词（conf < 阈值）仍保留但计数，便于判断表格质量。
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 允许脚本方式直接运行（python src/loaders/table_structurer.py）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ----------------------------------------------------------------------
# 阈值（按 A4@200-300dpi 标定）
# ----------------------------------------------------------------------
INK_THRESHOLD = 128          # 固定阈值（仅在无法计算自适应阈值时兜底）
# 自适应二值化阈值的允许范围。
# 为什么需要自适应：把图像降采样（或遇到低对比扫描）后，表格细线会被
# 抗锯齿成灰值。实测同一张表缩到 50% 后，竖线的灰度约 141，
# 用固定阈值 128 会把墨迹从 101px 削到 8px，整表检不出来；
# 而 Otsu 会算出 ~150，恢复正常。
INK_MIN_THRESHOLD = 110
INK_MAX_THRESHOLD = 205
# 表格线判定 —— 使用**相对于表格区域**的比例，而不是整页比例。
# 实测教训：某页表格宽 1200px 而页面宽 1654px，竖线只延伸 185px（占页高 5%），
# 若用整页比例判定，竖线永远检不出来。
H_LINE_MIN_RATIO = 0.30      # 横线至少占表格宽度比例
V_LINE_MIN_RATIO = 0.45      # 竖线至少占表格高度比例
LINE_BAND_GAP = 2            # 相邻墨迹行/列合并成一条线的间隔
LINE_CLUSTER_TOL = 6         # 认为两条线是同一条线的容差
MAX_LINE_THICKNESS = 30      # 超过此厚度的墨迹带视为图片块而非表格线
# 表格区域检测
TABLE_MIN_H_LINES = 2        # 至少 2 条横线才可能是表格
TABLE_MIN_GAP_PX = 18        # 横线间最小间距（过滤同一根线的断裂）
# 空白通道判定（无边框表格）
MIN_COL_GAP_PX = 12          # 列间空白通道最小宽度
MIN_ROW_GAP_PX = 8           # 行间空白通道最小高度
# 单元格文字
MIN_WORD_CONF = 20           # 低于此置信度的词丢弃


@dataclass
class Word:
    """OCR 词及其位置"""

    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float = 0.0

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def cx(self) -> float:
        return self.left + self.width / 2

    @property
    def cy(self) -> float:
        return self.top + self.height / 2


@dataclass
class TableStructure:
    """还原出的表格"""

    rows: List[List[str]] = field(default_factory=list)
    n_rows: int = 0
    n_cols: int = 0
    method: str = "none"          # lines / whitespace / none
    h_lines: List[int] = field(default_factory=list)
    v_lines: List[int] = field(default_factory=list)
    low_conf_words: int = 0
    total_words: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.rows) and self.n_rows >= 2 and self.n_cols >= 2

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        width = max(len(r) for r in self.rows)
        norm = [list(r) + [""] * (width - len(r)) for r in self.rows]
        out = ["| " + " | ".join(norm[0]) + " |", "|" + "---|" * width]
        for r in norm[1:]:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "method": self.method,
            "low_conf_words": self.low_conf_words,
            "total_words": self.total_words,
        }


# ----------------------------------------------------------------------
# 基础工具：一维连续段
# ----------------------------------------------------------------------
def _runs(mask: np.ndarray, gap: int = 0) -> List[Tuple[int, int]]:
    """
    找出一维布尔数组中为 True 的连续段，返回 [(start, end)]（含端点）。

    gap: 允许把间隔不超过 gap 的段合并（用于把粗线的多行墨迹并成一条线）。
    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs: List[Tuple[int, int]] = []
    start = prev = int(idx[0])
    for v in idx[1:]:
        v = int(v)
        if v - prev <= gap + 1:
            prev = v
            continue
        runs.append((start, prev))
        start = prev = v
    runs.append((start, prev))
    return runs


# ----------------------------------------------------------------------
# 线检测
# ----------------------------------------------------------------------
def _cluster_line_segments(
    segments: Sequence[Tuple[int, int, int]], tol: int = LINE_CLUSTER_TOL
) -> List[Tuple[int, int, int]]:
    """把位置相近的线段合并成一条，跨度取并集（应取中心而非边界）"""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda x: x[0])
    clusters: List[List[Tuple[int, int, int]]] = [[ordered[0]]]
    for seg in ordered[1:]:
        if seg[0] - clusters[-1][-1][0] <= tol:
            clusters[-1].append(seg)
        else:
            clusters.append([seg])
    out: List[Tuple[int, int, int]] = []
    for cl in clusters:
        pos = int(round(sum(c[0] for c in cl) / len(cl)))
        s = min(c[1] for c in cl)
        e = max(c[2] for c in cl)
        out.append((pos, s, e))
    return out


def _solid_run(vec: np.ndarray, max_gap: int = 3, min_len: int = 20) -> Tuple[int, int]:
    """
    找出最长的一段"**基本连续**"的墨迹：允许内部有不超过 max_gap 的小缺口。

    为什么需要它：单纯求"最长连续 1"会把正文行里首尾相连的字形也算成一条长线。
    实测某页正文行的最长连续段达 1201px（占页宽 73%），
    与真正的表格边框无法区分。而表格线是**实心**笔画、缺口极小，
    正文字形之间则有明显的字距缺口 —— 用"缺口大小"就能把两者分开。
    """
    if not vec.any():
        return (0, -1)
    runs = _runs(vec, gap=max_gap)
    if not runs:
        return (0, -1)
    best = max(runs, key=lambda r: r[1] - r[0])
    if best[1] - best[0] + 1 < min_len:
        return (0, -1)
    return best


def _line_spans(
    binary: np.ndarray,
    axis: str,
    min_ratio: float,
    row_range: Optional[Tuple[int, int]] = None,
    col_range: Optional[Tuple[int, int]] = None,
    max_inner_gap: int = 3,
) -> List[Tuple[int, int, int]]:
    """
    通用线段检测，返回 [(line_pos, seg_start, seg_end)]。

    axis="h"：逐行找"基本连续"的墨迹段，得到 (行号, 起始列, 结束列)
    axis="v"：逐列同理

    使用 `_solid_run` 而不是"最长连续段"，以排除由文字连成的假长线
    （详见 `_solid_run` 的说明）。
    """
    h, w = binary.shape
    r0, r1 = row_range or (0, h)
    c0, c1 = col_range or (0, w)
    r0, r1 = max(r0, 0), min(r1, h)
    c0, c1 = max(c0, 0), min(c1, w)
    region = binary[r0:r1, c0:c1]
    if region.size == 0:
        return []

    if axis == "h":
        n_lines, n_along = region.shape
        offset_line, offset_along = r0, c0
    else:
        region = np.ascontiguousarray(region.T)
        n_lines, n_along = region.shape
        offset_line, offset_along = c0, r0

    # 最小长度下限：按**区域内长度**的比例取，而不是固定像素值。
    # 固定值 20px 在低分辨率图上会失效：实测把一张 5 行表格缩到 50% 后，
    # 竖线只剩约 11px，低于 20px 下限，整表检不出来。
    # 这里取比例值的 60%，并保留一个很小的绝对下限（4px）以抑制噪声。
    need = max(int(n_along * min_ratio * 0.6), 4)
    flags: List[bool] = []
    spans: List[Tuple[int, int]] = []
    for i in range(n_lines):
        vec = region[i]
        s, e = _solid_run(vec, max_gap=max_inner_gap, min_len=need)
        if e < 0:
            flags.append(False)
            spans.append((0, 0))
        else:
            flags.append(True)
            spans.append((s, e))

    if not any(flags):
        return []

    bands = _runs(np.array(flags, dtype=bool), gap=LINE_BAND_GAP)
    out: List[Tuple[int, int, int]] = []
    for bs, be in bands:
        if (be - bs + 1) > MAX_LINE_THICKNESS:
            continue  # 疑似图片块
        valid = [spans[i] for i in range(bs, be + 1) if flags[i]]
        if not valid:
            continue
        mid = (bs + be) // 2
        seg_start = min(v[0] for v in valid)
        seg_end = max(v[1] for v in valid)
        out.append(
            (mid + offset_line, seg_start + offset_along, seg_end + offset_along)
        )
    return out


def detect_h_lines(
    binary: np.ndarray,
    min_ratio: float = H_LINE_MIN_RATIO,
    row_range: Optional[Tuple[int, int]] = None,
    col_range: Optional[Tuple[int, int]] = None,
) -> List[int]:
    """检测横线位置"""
    segs = _line_spans(binary, "h", min_ratio, row_range, col_range)
    return [p for p, _s, _e in _cluster_line_segments(segs)]


def detect_v_lines(
    binary: np.ndarray,
    min_ratio: float = V_LINE_MIN_RATIO,
    row_range: Optional[Tuple[int, int]] = None,
    col_range: Optional[Tuple[int, int]] = None,
) -> List[int]:
    """检测竖线位置"""
    segs = _line_spans(binary, "v", min_ratio, row_range, col_range)
    return [p for p, _s, _e in _cluster_line_segments(segs)]


def detect_table_region(binary: np.ndarray) -> Optional[Dict[str, int]]:
    """
    定位表格区域。

    关键判据：**表格的边框线彼此跨度一致**（同一张表的上下边框对齐），
    而正文行的"长墨迹段"即使被误检，跨度也互不相同。
    因此把横线按跨度分组，取最大的、跨度一致的组作为表格。

    配合 `_solid_run` 的连续性判据，正文行基本不会进入候选，
    这样就不会出现"table 区域被正文撑大、把整页当表格"的情况。
    """
    segs = _cluster_line_segments(_line_spans(binary, "h", H_LINE_MIN_RATIO * 0.7))
    if len(segs) < TABLE_MIN_H_LINES:
        return None

    groups: List[List[Tuple[int, int, int]]] = []
    for seg in sorted(segs, key=lambda x: x[0]):
        placed = False
        for g in groups:
            _p, gs, ge = g[-1]
            if abs(seg[1] - gs) <= 30 and abs(seg[2] - ge) <= 60:
                g.append(seg)
                placed = True
                break
        if not placed:
            groups.append([seg])

    best = max(groups, key=len, default=None)
    if best is None or len(best) < TABLE_MIN_H_LINES:
        return None

    top = best[0][0]
    bottom = best[-1][0]
    left = min(s for _p, s, _e in best)
    right = max(e for _p, _s, e in best) + 1
    if bottom - top < TABLE_MIN_GAP_PX:
        return None
    return {"top": top, "bottom": bottom, "left": left, "right": right}


# ----------------------------------------------------------------------
# 空白通道检测（无边框表格）
# ----------------------------------------------------------------------
def _word_intervals(words: Sequence[Word], axis: str, size: int) -> np.ndarray:
    """把词框投影到某一轴，返回每个坐标位置是否被词覆盖"""
    mask = np.zeros(size, dtype=bool)
    for w in words:
        if axis == "x":
            a, b = max(w.left, 0), min(w.right, size)
        else:
            a, b = max(w.top, 0), min(w.bottom, size)
        if b > a:
            mask[a:b] = True
    return mask


def detect_whitespace_gaps(
    words: Sequence[Word], size: int, axis: str, min_gap: int
) -> List[Tuple[int, int]]:
    """
    找出没有任何词覆盖的空白通道。

    用于**无边框表格**：列与列之间、行与行之间必然存在贯通空白。
    只在"词分布区"内寻找，避免把页边距当成表格边界。
    """
    if not words:
        return []
    occ = _word_intervals(words, axis, size)
    if not occ.any():
        return []
    # 限定在词的实际跨度内
    idx = np.flatnonzero(occ)
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    gaps: List[Tuple[int, int]] = []
    for s, e in _runs(~occ[lo:hi], gap=0):
        if (e - s + 1) >= min_gap:
            gaps.append((s + lo, e + lo))
    return gaps


def _boundaries_from_gaps(
    gaps: Sequence[Tuple[int, int]], span: Tuple[int, int]
) -> List[int]:
    """把空白通道转成"分隔线"位置：取通道中心，并补上跨度两端"""
    lo, hi = span
    cuts = [(s + e) // 2 for s, e in gaps]
    lines = [lo] + cuts + [hi]
    # 去重并保持升序
    out: List[int] = []
    for v in sorted(lines):
        if not out or v - out[-1] > 2:
            out.append(v)
    return out


# ----------------------------------------------------------------------
# 无边框表格：先用"行的多列性"找出表格带
# ----------------------------------------------------------------------
def cluster_rows(words: Sequence[Word], tol: int = 12) -> List[List[Word]]:
    """
    把词按纵向位置聚成"文本行"。

    行高差异较大（标题字号大），因此用**词的上边界**配合容差聚类，
    并在聚类内按 x 排序，保证同一行内的列顺序稳定。
    """
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w.top, w.left))
    rows: List[List[Word]] = [[ordered[0]]]
    for w in ordered[1:]:
        cur = rows[-1]
        cur_top = min(x.top for x in cur)
        cur_bottom = max(x.bottom for x in cur)
        # 与当前行的纵向区间重叠即视为同一行
        if w.top <= cur_bottom and w.bottom >= cur_top - tol:
            cur.append(w)
        elif abs(w.top - cur_top) <= tol:
            cur.append(w)
        else:
            rows.append([w])
    for r in rows:
        r.sort(key=lambda x: x.left)
    return rows


def _row_has_columns(row: Sequence[Word], min_gap: int = MIN_COL_GAP_PX) -> bool:
    """该行是否包含"多列"（列间存在足够空白）"""
    if len(row) < 2:
        return False
    for a, b in zip(row, row[1:]):
        if b.left - a.right >= min_gap:
            return True
    return False


def infer_column_centers(
    words: Sequence[Word], min_hits: int = 2, tol: int = 25
) -> List[int]:
    """
    从**整页**词中推断稳定的列中心。

    做法：把所有词的左边界排序后按容差聚类，保留被至少 `min_hits` 个词
    命中的簇。真实表格的列会被"每行一个词"反复命中；而表题、
    页码这类孤立文本只会形成一次性簇，被自动排除。

    这是区分"真表格行"与"居中表题"的关键：
    表题不与其他行共享列位置，因此不会形成稳定簇。
    """
    if not words:
        return []
    positions = sorted(w.left for w in words)
    clusters: List[List[int]] = [[positions[0]]]
    for p in positions[1:]:
        if p - clusters[-1][-1] <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    centers = [
        int(round(sum(c) / len(c))) for c in clusters if len(c) >= min_hits
    ]
    return sorted(centers)


def _row_aligns_to_columns(
    row: Sequence[Word], centers: Sequence[int], tol: int = 30
) -> bool:
    """
    该行是否有足够多的词落在稳定列中心附近。

    用于把"表题/页码"这类整行居中、不与表格列对齐的文本排除出表格带。
    """
    if not centers:
        return False
    hits = 0
    for w in row:
        # 词左边界或中心任一接近某个列中心即算命中
        if any(
            abs(w.left - c) <= tol or abs(w.cx - c) <= tol for c in centers
        ):
            hits += 1
    # 至少要命中 2 列，且命中数占该行词数的多数
    return hits >= 2 and hits >= max(2, int(len(row) * 0.6))


def _find_table_band(
    rows: Sequence[Sequence[Word]],
    centers: Sequence[int],
    min_rows: int = 2,
) -> Optional[Tuple[int, int]]:
    """
    找出"表格带"：连续地**与稳定列对齐**的行的最长区段。

    为什么需要：页码、表题是单列/居中文本，若混入会撑开词分布范围
    并引入伪列。实测某无边框表格页因此退化成 7x5 的乱码（真值 4x3）。
    """
    flags = [_row_aligns_to_columns(r, centers) for r in rows]
    best: Optional[Tuple[int, int]] = None
    start: Optional[int] = None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if best is None or (i - start) > (best[1] - best[0]):
                best = (start, i)
            start = None
    if best is None or (best[1] - best[0]) < min_rows:
        return None
    return best


def _column_boundaries_from_rows(
    rows: Sequence[Sequence[Word]], min_gap: int = MIN_COL_GAP_PX
) -> List[int]:
    """
    由多行数据共同推出列边界。

    做法：把所有词的 x 覆盖情况合并成一条"占用向量"，
    其中的空白通道就是列间分隔；这样比逐行推断更稳健
    （单行可能因某列文字偏左/偏右而误判）。
    """
    xs = [w for row in rows for w in row]
    if not xs:
        return []
    size = max(w.right for w in xs) + 2
    occ = np.zeros(size, dtype=bool)
    for w in xs:
        a, b = max(w.left, 0), min(w.right, size)
        if b > a:
            occ[a:b] = True
    if not occ.any():
        return []
    idx = np.flatnonzero(occ)
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    gaps = [
        (s + lo, e + lo)
        for s, e in _runs(~occ[lo:hi], gap=0)
        if (e - s + 1) >= min_gap
    ]
    return _boundaries_from_gaps(gaps, (lo, hi))


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def extract_words(
    image,
    lang: str = "chi_sim+eng",
    psm: int = 6,
    min_conf: float = MIN_WORD_CONF,
    preprocess: bool = False,
) -> Tuple[List[Word], int]:
    """
    用 Tesseract 取词级坐标。

    返回 (words, low_conf_count)。conf < 0 的词（Tesseract 的"非词"标记）丢弃。

    ⚠️ `preprocess` 默认 **False**。实测对比（表格区域，同一 psm）：

        原图           : 抗 拉 强 度 Rm MPa … 断后 伸 长 率 A %
        预处理(Otsu+中值): aR BS 单位 _ 抗 拉 强度 _Rm MPa BAER Rel. …

    也就是说，对"白底黑字、对比度良好"的扫描件，二值化+中值滤波反而
    破坏了细笔画，准确率明显下降。因此预处理只作为**低对比/高噪点**
    场景的可选项保留。不做预处理同时也省掉了整页卷积的开销。
    """
    import pytesseract

    from src.loaders.ocr_loader import find_tesseract, preprocess_image

    exe = find_tesseract()
    if exe:
        pytesseract.pytesseract.tesseract_cmd = exe

    img = _as_image(image)
    if preprocess:
        img = preprocess_image(img)

    data = pytesseract.image_to_data(
        img,
        lang=lang,
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    words: List[Word] = []
    low = 0
    for i, text in enumerate(data.get("text", [])):
        t = (text or "").strip()
        if not t:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError, KeyError):
            conf = 0.0
        if conf < 0:
            continue
        if conf < min_conf:
            low += 1
            continue
        words.append(
            Word(
                text=t,
                left=int(data["left"][i]),
                top=int(data["top"][i]),
                width=int(data["width"][i]),
                height=int(data["height"][i]),
                conf=conf,
            )
        )
    return words, low


def words_to_grid(
    words: Sequence[Word],
    h_lines: Sequence[int],
    v_lines: Sequence[int],
) -> List[List[str]]:
    """
    把词按"词框中心"装进由线划分出的单元格网格。

    用中心点而不是覆盖面积：面积归属在跨列的长词（如"施工质量管理岗"）
    上容易落到错误列；中心点更稳定。
    """
    if len(h_lines) < 2 or len(v_lines) < 2:
        return []

    n_rows = len(h_lines) - 1
    n_cols = len(v_lines) - 1
    cells: List[List[List[Word]]] = [
        [[] for _ in range(n_cols)] for _ in range(n_rows)
    ]

    def find_band(v: float, lines: Sequence[int]) -> int:
        """
        返回坐标 v 落在第几个带（由相邻两条线围成）。

        ⚠️ 落在所有线之外时返回 **-1**，而不是兜底成 0。
        曾经"越界归到 0"会把表格上方的整页正文都塞进第 1 行，
        输出的第一个单元格变成整页文字。
        """
        for i in range(len(lines) - 1):
            if lines[i] <= v < lines[i + 1]:
                return i
        return -1

    for w in words:
        r = find_band(w.cy, h_lines)
        c = find_band(w.cx, v_lines)
        if 0 <= r < n_rows and 0 <= c < n_cols:
            cells[r][c].append(w)

    rows: List[List[str]] = []
    for r in range(n_rows):
        row: List[str] = []
        for c in range(n_cols):
            cell_words = sorted(cells[r][c], key=lambda x: (x.cy, x.cx))
            # 同一单元格内的词用空格连接；中文之间不留空格以免影响分词
            row.append(_join_cell(cell_words))
        rows.append(row)
    return rows


def _join_cell(words: Sequence[Word]) -> str:
    return " ".join(w.text for w in words).strip()


def ocr_cells(
    image,
    h_lines: Sequence[int],
    v_lines: Sequence[int],
    lang: str = "chi_sim+eng",
    psm: int = 6,
    padding: int = 3,
    min_conf: float = MIN_WORD_CONF,
) -> List[List[str]]:
    """
    逐单元格裁剪后再 OCR。

    为什么值得多花这些调用：
      整页识别时，单元格内的短文本（尤其表格数字与对齐文字）容易与邻格
      连读或被切碎。实测同一张无边框表格：

        words 模式：称 工作 名 | 时 间 持续 | 紧 后 工作
                    场地 平整 | 天 | 基础 施工        ← 文字被拆散、"3天"只剩"天"
        cells 模式：工作名称 | 持续时间 | 紧后工作
                    场地平整 | 3天 | 基础施工         ← 完整

      这是表格 OCR 的标准做法，代价是每格一次调用。

    参数取舍（实测）：
      - `psm` 用 6（整块文本）而非 7（单行）：对含多个词组或带标点的
        单元格更稳；psm 7 在部分单元格上会输出乱码。
      - `padding=3` 内缩，切掉单元格边框线，否则线会被识别成符号；
        实测 padding 加大到 6 反而开始丢字。

    ⚠️ 仍会存在 **OCR 固有误识**（例如"持续时间"被识别为"持组时间"）。
       这属于识别模型的局限，结构化层无法修正；
       可在入库后用 `needs_review` 或人工校对处理。
    """
    import pytesseract

    from src.loaders.ocr_loader import find_tesseract

    exe = find_tesseract()
    if exe:
        pytesseract.pytesseract.tesseract_cmd = exe

    arr = _to_gray_array(image)
    h_px, w_px = arr.shape
    rows: List[List[str]] = []

    for r in range(len(h_lines) - 1):
        y0 = min(max(h_lines[r] + padding, 0), h_px)
        y1 = min(max(h_lines[r + 1] - padding, 0), h_px)
        if y1 <= y0:
            rows.append(["" for _ in range(len(v_lines) - 1)])
            continue
        row: List[str] = []
        for c in range(len(v_lines) - 1):
            x0 = min(max(v_lines[c] + padding, 0), w_px)
            x1 = min(max(v_lines[c + 1] - padding, 0), w_px)
            if x1 <= x0:
                row.append("")
                continue
            cell = arr[y0:y1, x0:x1]
            # 上下各留一点白边，Tesseract 对贴边文字识别更差
            cell = np.pad(cell, ((4, 4), (4, 4)), mode="constant", constant_values=255)
            try:
                text = pytesseract.image_to_string(
                    _to_pil(cell), lang=lang, config=f"--oem 1 --psm {psm}"
                )
            except Exception:  # noqa: BLE001
                text = ""
            row.append(_normalize_cell_text(text))
        rows.append(row)
    return rows


def _normalize_cell_text(text: str) -> str:
    """
    单元格文本归一化。

    Tesseract 识别中文会在字间插空格（"抗 拉 强 度"），
    用与整体 OCR 相同的去空格规则处理，保证入库文本一致、
    且不会被 BM25 分词切碎。
    """
    from src.loaders.doc_cleaner import despace_cjk

    flat = " ".join((text or "").split())
    return despace_cjk(flat)


def _to_pil(arr: np.ndarray):
    from PIL import Image

    return Image.fromarray(arr.astype(np.uint8))


def structure_table(
    image,
    words: Optional[Sequence[Word]] = None,
    lang: str = "chi_sim+eng",
    psm: int = 6,
    min_rows: int = 2,
    min_cols: int = 2,
    mode: str = "cells",
) -> TableStructure:
    """
    从一个页面图像还原表格结构。

    mode（默认 "cells"）：
      - "cells"：先定出线框，再**逐格裁剪 OCR**（`--psm 7` 单行模式）。
        每格一次调用，慢一些，但单元格内的中文与数字明显更准。
        实测同一表格：
            words 模式：| i | | |  /  | 抗 度 拉 强 | Rm | MPa |  / | sa | rel | we |
            cells 模式：| 指标 | 符号 | 单位 | / | 抗 拉 强 度 | Rm | MPa | /
                        | 屈服 强度 | ReL | MPa | / | 断后 伸 长 率 | A | % |
        表格结构还原本身是"慢路径"，正确性优先，因此以 cells 为默认。
      - "words"：整页取词 + 按坐标装格。一次 OCR，快约 3 倍，
        适合只需快速预览、或表格文字非常规整的场景。

    流程：
      1. 取词级坐标（mode="words" 且未提供时）；
      2. **粗定位表格区域**（横线特征），把比例阈值限制在该区域内；
      3. 区域内做**线检测**；
      4. 线不足时用**空白通道**推断行列（无边框表格），限制在区域内，
         并对列数设上限，避免把整页正文当成一张大表。
    """
    words = list(words) if words is not None else None
    low = 0
    image = _as_image(image)
    if words is None:
        words, low = extract_words(image, lang=lang, psm=psm)
    # 页码词会污染空白通道检测（把词分布范围撑到整页），必须先剔除
    words = _filter_words(list(words))

    arr = _to_gray_array(image)
    binary = binarize(arr)
    h_px, w_px = arr.shape

    struct = TableStructure(total_words=len(words), low_conf_words=low)
    if len(words) < 3:
        return struct

    region = detect_table_region(binary)
    if region is None:
        r0, r1, c0, c1 = 0, h_px, 0, w_px
    else:
        r0 = max(region["top"] - 4, 0)
        r1 = min(region["bottom"] + 5, h_px)
        c0 = max(region["left"] - 4, 0)
        c1 = min(region["right"] + 4, w_px)

    # ---- 路线 1：线检测（区域内） ----
    h_lines = detect_h_lines(binary, row_range=(r0, r1), col_range=(c0, c1))
    v_lines = detect_v_lines(binary, row_range=(r0, r1), col_range=(c0, c1))
    if len(h_lines) >= min_rows + 1 and len(v_lines) >= min_cols + 1:
        if mode == "cells":
            rows = ocr_cells(image, h_lines, v_lines, lang=lang)
        else:
            # 只把**落在线框内**的词装格；线框外的正文一律排除。
            box_words = [
                w
                for w in words
                if h_lines[0] <= w.cy < h_lines[-1]
                and v_lines[0] <= w.cx < v_lines[-1]
            ]
            rows = words_to_grid(box_words, h_lines, v_lines)
        if rows:
            struct.rows = rows
            struct.n_rows = len(h_lines) - 1
            struct.n_cols = len(v_lines) - 1
            struct.h_lines = list(h_lines)
            struct.v_lines = list(v_lines)
            struct.method = "lines" if mode == "words" else "lines+cells"
            return _finalize(struct)

    # ---- 路线 2：空白通道（无边框表格） ----
    # 先用"与稳定列对齐的连续行"定位表格带，避免页码/表题等
    # 居中单列文本把范围撑开并引入伪列
    # （实测会使 4x3 的真值退化成 7x5 乱码）。
    all_rows = cluster_rows(words)
    centers = infer_column_centers(words)
    band = _find_table_band(all_rows, centers, min_rows=min_rows)
    if band is None:
        return struct
    band_rows = all_rows[band[0] : band[1]]
    band_words = [w for r in band_rows for w in r]

    x_occ = _word_intervals(band_words, "x", w_px)
    y_occ = _word_intervals(band_words, "y", h_px)
    if not x_occ.any() or not y_occ.any():
        return struct
    x_idx = np.flatnonzero(x_occ)
    y_idx = np.flatnonzero(y_occ)
    x_span = (int(x_idx[0]), int(x_idx[-1]) + 1)
    y_span = (int(y_idx[0]), int(y_idx[-1]) + 1)

    v_lines = _column_boundaries_from_rows(band_rows)
    # 行边界：按"实际文本行"的中心划分，比空白通道更贴合无边框表格
    row_gaps = detect_whitespace_gaps(band_words, h_px, "y", MIN_ROW_GAP_PX)
    h_lines = _boundaries_from_gaps(row_gaps, y_span)
    if len(h_lines) < min_rows + 1 and len(band_rows) >= min_rows:
        # 行间没有明显空白（行距很小）时，退化为按行中心切分
        h_lines = [band_rows[0][0].top]
        h_lines += [
            int((band_rows[i][-1].bottom + band_rows[i + 1][0].top) / 2)
            for i in range(len(band_rows) - 1)
        ]
        h_lines.append(band_rows[-1][-1].bottom + 1)

    # 无边框路线要更保守：列数过多说明是在给正文分段，而不是在还原表格。
    # 教材/真题的表格很少超过 8 列，超过则判定为"未识别出表格"。
    if min_rows + 1 <= len(h_lines) and min_cols + 1 <= len(v_lines) <= 9:
        if mode == "cells":
            rows = ocr_cells(image, h_lines, v_lines, lang=lang)
        else:
            rows = words_to_grid(band_words, h_lines, v_lines)
        if rows:
            struct.rows = rows
            struct.n_rows = len(h_lines) - 1
            struct.n_cols = len(v_lines) - 1
            struct.h_lines = list(h_lines)
            struct.v_lines = list(v_lines)
            struct.method = "whitespace"
            return _finalize(struct)

    return struct


def _is_page_number_word(text: str) -> bool:
    """
    判断一个 OCR 词是否只是页码。

    为什么必须在**词级**过滤：页码位于页面最底部，
    若参与空白通道检测，会把"词分布范围"从表格撑到整页，
    导致行列推断完全错乱（实测无边框表格因此退化成 ASCII 乱码）。
    """
    s = (text or "").strip()
    if not s:
        return False
    # 纯数字（1~4 位）或带装饰的页码
    if re.fullmatch(r"[-—–_=·.\s]*\d{1,4}[-—–_=·.\s]*", s):
        return True
    if re.fullmatch(r"[-—–_=\s]*[ivxlcIVXLC]{1,6}[-—–_=\s]*", s):
        return True
    return False


def _filter_words(
    words: Sequence[Word],
    drop_page_numbers: bool = True,
    drop_low_conf: bool = True,
) -> List[Word]:
    """剔除页码词与（已在提取阶段过滤过的）低置信词"""
    out: List[Word] = []
    for w in words:
        if drop_page_numbers and _is_page_number_word(w.text):
            continue
        out.append(w)
    return out


def _to_gray_array(image) -> np.ndarray:
    """把 PIL 图像（或图像路径）转成灰度 numpy 数组"""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        return np.asarray(image)
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if hasattr(image, "convert"):
        return np.array(image.convert("L"))
    return np.asarray(image)


def _as_image(image):
    """把路径统一成 PIL 图像，供需要 PIL 对象的函数使用（如 Tesseract）"""
    from PIL import Image

    if isinstance(image, (str, Path)):
        return Image.open(image)
    return image


def otsu_threshold(arr: np.ndarray) -> int:
    """
    Otsu 自适应阈值（类间方差最大化）。

    只依赖 numpy，不引入 OpenCV。返回的阈值被限制在
    [INK_MIN_THRESHOLD, INK_MAX_THRESHOLD] 内，避免极端分布下
    把整页判成墨迹或判成空白。
    """
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return INK_THRESHOLD
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / denom, 0.0)
    thr = int(np.argmax(sigma_b))
    return int(min(max(thr, INK_MIN_THRESHOLD), INK_MAX_THRESHOLD))


def binarize(arr: np.ndarray) -> np.ndarray:
    """
    灰度图二值化，返回 1=墨迹 的 uint8 数组。

    使用自适应阈值，使低分辨率/低对比扫描件也能检出表格细线
    （见 INK_MIN_THRESHOLD 处的实测说明）。
    """
    thr = otsu_threshold(arr)
    return (arr < thr).astype(np.uint8)


def _finalize(struct: TableStructure) -> TableStructure:
    """丢弃整列为空或整行为空的边界线（线检测常见多余线）"""
    if not struct.rows:
        return struct

    # 去掉全空列
    keep_cols = [
        c
        for c in range(struct.n_cols)
        if any(r[c].strip() for r in struct.rows if c < len(r))
    ]
    # 去掉全空行
    keep_rows = [r for r in struct.rows if any(c.strip() for c in r)]

    if keep_cols:
        struct.rows = [[r[c] for c in keep_cols if c < len(r)] for r in struct.rows]
        struct.n_cols = len(keep_cols)
    if keep_rows:
        struct.rows = keep_rows
        struct.n_rows = len(keep_rows)

    if struct.n_rows < 2 or struct.n_cols < 2:
        struct.rows = []
        struct.method = "none"
    return struct


# ----------------------------------------------------------------------
# 面向页面的入口
# ----------------------------------------------------------------------
def structure_page_image(image, lang: str = "chi_sim+eng") -> List[TableStructure]:
    """
    对整页图像做表格还原。

    目前按"整页一张表"处理（教材/真题里绝大多数是独占一页或半页的大表）。
    若一页含多张表，会先整体识别，再由调用方决定是否拆分。
    """
    st = structure_table(image, lang=lang, psm=6)
    return [st] if st.ok else []


def image_to_markdown_tables(image, lang: str = "chi_sim+eng") -> str:
    """把页面上识别到的表格拼成 Markdown 片段（带 [表格] 标记）"""
    parts: List[str] = []
    for t in structure_page_image(image, lang=lang):
        parts.append(f"[表格]\n{t.to_markdown()}")
    return "\n\n".join(parts)


if __name__ == "__main__":  # pragma: no cover
    import sys
    from pathlib import Path

    target = sys.argv[1] if len(sys.argv) > 1 else "_ocr_fixture/page1.png"
    if not Path(target).exists():
        print(f"样本不存在：{target}（先运行 tests/make_ocr_fixture.py）")
        raise SystemExit(1)
    from PIL import Image

    img = Image.open(target)
    st = structure_table(img)
    print(f"method={st.method} rows={st.n_rows} cols={st.n_cols} "
          f"words={st.total_words} low_conf={st.low_conf_words}")
    print(st.to_markdown() or "（未识别出表格）")
