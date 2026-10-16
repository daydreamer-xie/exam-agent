# src/agents/validator.py
"""
提取质量校验器

旧实现的问题：
    `_random_sample()` 是 `pass`（返回 None），而 `validate()` 里直接
    `for sample in samples` 与 `len(samples)` —— 一调用就
    `TypeError: 'NoneType' object is not iterable`，整个类不可用。

本版本实现真正可用的校验：
  从提取结果中随机抽样若干片段，回到原文做模糊匹配，用"抽样命中率"
  与"字符数差异"两个指标判断提取是否可信；并提供段落级差异定位，
  便于排查是"整页丢失"还是"表格错乱"。
"""

from __future__ import annotations

import random
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.utils.text_cleaner import normalize_for_match  # noqa: E402


class QualityValidator:
    """对比"提取文本"与"原文"，评估提取保真度"""

    def __init__(
        self,
        original: str,
        extracted: str,
        sample_count: int = 20,
        sample_size: int = 200,
        seed: Optional[int] = 42,
    ):
        self.original = original or ""
        self.extracted = extracted or ""
        self.sample_count = sample_count
        self.sample_size = sample_size
        self.random = random.Random(seed)

    @classmethod
    def from_files(
        cls, original_path: str, extracted_path: str, **kw
    ) -> "QualityValidator":
        with open(original_path, "r", encoding="utf-8", errors="ignore") as f:
            original = f.read()
        with open(extracted_path, "r", encoding="utf-8", errors="ignore") as f:
            extracted = f.read()
        return cls(original, extracted, **kw)

    # ---------------- 抽样 ----------------
    def _random_sample(self, text: str, n: int) -> List[str]:
        """
        取 n 个长度为 sample_size 的片段。

        旧实现返回 None 导致整个类崩溃；这里保证：
          - 文本比片段短时返回整段；
          - 起点数量不足时不重复采样；
          - 结果可迭代且长度受控。
        """
        text = text or ""
        if not text:
            return []
        if len(text) <= self.sample_size:
            return [text]
        max_start = len(text) - self.sample_size
        starts = self.random.sample(range(0, max_start + 1), min(n, max_start + 1))
        return [text[s : s + self.sample_size] for s in sorted(starts)]

    def _fuzzy_contains(self, needle: str) -> float:
        """
        判断 needle 是否出现在原文中，返回最高相似度 0-1。

        先用归一化文本（去除标点/空白差异）做子串判断；未命中则用
        滑动窗口近似匹配给出相似度。
        """
        n_norm = normalize_for_match(needle)
        h_norm = normalize_for_match(self.original)
        if not n_norm or not h_norm:
            return 0.0
        if n_norm in h_norm:
            return 1.0
        window = len(n_norm)
        if window >= len(h_norm):
            return SequenceMatcher(None, n_norm, h_norm).ratio()
        step = max(window // 4, 1)
        best = 0.0
        for start in range(0, len(h_norm) - window + 1, step):
            ratio = SequenceMatcher(
                None, n_norm, h_norm[start : start + window]
            ).ratio()
            if ratio > best:
                best = ratio
                if best > 0.98:
                    break
        return best

    # ---------------- 校验 ----------------
    def validate(self) -> Dict[str, Any]:
        samples = self._random_sample(self.extracted, self.sample_count)
        if not samples:
            return {
                "status": "EMPTY",
                "sample_count": 0,
                "sample_pass_rate": 0.0,
                "length_diff": 0.0,
                "message": "提取文本为空，无法校验",
            }

        scores = [self._fuzzy_contains(s) for s in samples]
        passed = sum(1 for s in scores if s > 0.9)
        pass_rate = passed / len(scores)

        base = len(self.original) or 1
        length_diff = abs(len(self.original) - len(self.extracted)) / base

        status = (
            "PASS"
            if (pass_rate > 0.8 and length_diff < Config.LENGTH_DIFF_THRESHOLD * 2)
            else "FAIL"
        )
        result: Dict[str, Any] = {
            "status": status,
            "sample_count": len(samples),
            "sample_pass_rate": round(pass_rate, 4),
            "mean_similarity": round(sum(scores) / len(scores), 4),
            "min_similarity": round(min(scores), 4),
            "length_original": len(self.original),
            "length_extracted": len(self.extracted),
            "length_diff": round(length_diff, 4),
            "missing_ratio": round(
                max(0.0, (len(self.original) - len(self.extracted)) / base), 4
            ),
        }
        if normalize_for_match(self.original) == normalize_for_match(self.extracted):
            result["status"] = "IDENTICAL"
        if status == "FAIL":
            result["message"] = (
                f"抽样命中率 {pass_rate:.0%} 偏低，或字符数差异 {length_diff:.1%} 偏大，"
                f"建议检查该文档的解析配置（表格/多栏/扫描件）"
            )
        return result

    def paragraph_diff(self, limit: int = 10) -> List[Dict[str, Any]]:
        """段落级差异定位：找出提取结果里对不上原文的段落"""
        out: List[Dict[str, Any]] = []
        paragraphs = [p.strip() for p in self.extracted.split("\n") if len(p.strip()) > 30]
        for i, para in enumerate(paragraphs):
            score = self._fuzzy_contains(para)
            if score < 0.85:
                out.append(
                    {
                        "paragraph_index": i,
                        "similarity": round(score, 3),
                        "text": para[:120],
                    }
                )
                if len(out) >= limit:
                    break
        return out


if __name__ == "__main__":  # pragma: no cover
    # 自检：完全一致 / 部分缺失 / 完全无关 三种情形
    demo_original = "工程网络计划技术既是一种计划方法，也是一种动态控制方法。" * 20
    for label, extracted in [
        ("完全一致", demo_original),
        ("部分缺失", demo_original[: len(demo_original) // 2]),
        ("完全无关", "混凝土强度等级按立方体抗压强度标准值确定。" * 20),
    ]:
        r = QualityValidator(demo_original, extracted).validate()
        print(
            f"{label:6s} -> {r['status']:9s} 命中率={r['sample_pass_rate']:.0%} "
            f"长度差异={r['length_diff']:.1%}"
        )
