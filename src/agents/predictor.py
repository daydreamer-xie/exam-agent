# src/agents/predictor.py
"""
考点预测 Agent（教材约束 + 真题趋势证据链）

旧实现的问题：
  1. `DataProfiler` 用一套**写死的管理科目**关键词表
     （进度管理/成本管理/质量管理/安全管理/合同管理/信息管理）去统计所有科目
     —— 法规/经济/机电的章节排名因此毫无意义；
  2. 完全不查教材，所谓预测只是"把关键字频率喂给大模型"，
     无法回答"该考点是否在官方教材范围内"；
  3. 预测年份 2026 写死在 prompt 里；
  4. 返回的 `predictions` 是**字符串**，下游 planner 无法解析；
  5. 数据画像与预测之间没有可核验的证据链。

本版本：
  - 章节维度统计改为"用本证书本教材的**真实章节目录**"动态构建，
    不再依赖任何写死的科目词表；
  - 每道真题经检索映射到最可能的教材章节，形成
    「年份 × 章节」考点分布矩阵（可复现、可审计）；
  - 预测前先检索出各候选章节的**教材原文**作为"命题范围"证据，
    并要求模型只在该范围内推理；
  - 输出强制结构化 JSON；解析失败自动回退为统计基线，
    绝不返回"字符串形式的 JSON"。
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.certificates import Certificate, Subject  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.loaders.rag.retriever import HybridRetriever  # noqa: E402
from src.loaders.textbook_loader import load_chunks  # noqa: E402
from src.prompts import SYSTEM_PREDICT, predict_prompt  # noqa: E402


# ----------------------------------------------------------------------
# 章节体系：从教材分块动态得到，不写死
# ----------------------------------------------------------------------
def chapter_catalog(certificate_id: str, subject_id: str) -> List[str]:
    """取该教材的章节目录（按首次出现顺序）"""
    chunks = load_chunks(certificate_id, subject_id)
    seen: List[str] = []
    for rec in chunks:
        ch = (rec.get("chapter") or "").strip()
        if ch and ch not in seen:
            seen.append(ch)
    return seen


def misaligned_chapters(certificate_id: str, subject_id: str) -> List[str]:
    """
    找出章标题与官方目录索引不一致的章节。

    这些是**源教材自身的错误**（如法规教材第1章标题被写成经济教材的
    "资金时间价值计算及应用"），构建时已标记 chapter_aligned=false。
    预测结果必须带上这个提示，否则用户会以为考点归属可信。
    """
    chunks = load_chunks(certificate_id, subject_id)
    bad: Dict[str, int] = {}
    for rec in chunks:
        if rec.get("chapter_aligned", True):
            continue
        ch = (rec.get("chapter") or "").strip()
        if ch:
            bad[ch] = bad.get(ch, 0) + 1
    return [c for c, _ in sorted(bad.items(), key=lambda x: -x[1])]


def certificate_name(certificate_id: str) -> str:
    """给 prompt 用的证书展示名，避免把"一建"写死进提示词"""
    try:
        from src.certificates import get_certificate

        return get_certificate(certificate_id).name
    except Exception:  # noqa: BLE001
        return certificate_id


# ----------------------------------------------------------------------
# 数据画像
# ----------------------------------------------------------------------
@dataclass
class SubjectProfile:
    """某证书某科目的真题画像（含真题→章节映射证据）"""

    certificate_id: str
    subject_id: str
    subject: str
    total_questions: int = 0
    year_distribution: Dict[int, int] = field(default_factory=dict)
    type_distribution: Dict[str, int] = field(default_factory=dict)
    yearly_chapter: Dict[int, Dict[str, int]] = field(default_factory=dict)
    chapter_totals: Dict[str, int] = field(default_factory=dict)
    chapter_trend: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)
    chapters: List[str] = field(default_factory=list)
    unmapped_questions: int = 0
    years: List[int] = field(default_factory=list)

    @property
    def latest_year(self) -> int:
        return max(self.years) if self.years else 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "certificate_id": self.certificate_id,
            "subject_id": self.subject_id,
            "subject": self.subject,
            "total_questions": self.total_questions,
            "year_distribution": self.year_distribution,
            "type_distribution": self.type_distribution,
            "chapter_totals": self.chapter_totals,
            "chapter_trend": {k: v for k, v in self.chapter_trend.items()},
            "chapters": self.chapters,
            "unmapped_questions": self.unmapped_questions,
            "years": self.years,
        }

    def hot_chapters(self, window: int = 3, top_n: int = 8) -> List[Tuple[str, int]]:
        """近 window 年出现题量最多的章节"""
        recent_years = sorted(self.years)[-window:]
        counter: Counter = Counter()
        for year in recent_years:
            for ch, n in self.yearly_chapter.get(year, {}).items():
                counter[ch] += n
        return counter.most_common(top_n)

    def rising_chapters(self) -> List[Tuple[str, List[int]]]:
        """题量持续上升的章节（趋势信号）"""
        recent = sorted(self.years)[-Config.PREDICTION_YEARS_WINDOW:]
        rising: List[Tuple[str, List[int]]] = []
        for ch in self.chapters:
            series = [self.yearly_chapter.get(y, {}).get(ch, 0) for y in recent]
            if len(series) < 3:
                continue
            half = len(series) // 2
            early = sum(series[:half]) / max(half, 1)
            late = sum(series[half:]) / max(len(series) - half, 1)
            if late > early and series[-1] > 0 and series[-1] >= max(series[:-1] or [0]):
                rising.append((ch, series))
        rising.sort(key=lambda x: -(x[1][-1] - x[1][0]))
        return rising[:8]


def build_profile(
    certificate: Certificate, subject: Subject, questions: Optional[List[Dict]] = None
) -> SubjectProfile:
    """
    构建真题画像：把每道题映射到教材章节，得到「年份 × 章节」矩阵。

    映射方式：用题干（+选项）检索教材，命中的最高分块所属章即该题考点章。
    比关键词硬匹配稳健，且完全复用检索链路。
    """
    from src.agents.base import load_exam_questions

    questions = (
        questions
        if questions is not None
        else load_exam_questions(certificate.id, subject.id)
    )
    profile = SubjectProfile(
        certificate_id=certificate.id,
        subject_id=subject.id,
        subject=subject.name,
        chapters=chapter_catalog(certificate.id, subject.id),
    )
    if not questions:
        return profile

    profile.total_questions = len(questions)
    profile.years = sorted({q["year"] for q in questions if q.get("year")})

    retriever: Optional[HybridRetriever] = None
    if profile.chapters and load_chunks(certificate.id, subject.id):
        try:
            retriever = HybridRetriever(certificate.id, subject.id, enable_vector=False)
        except Exception:  # noqa: BLE001
            retriever = None

    year_ch: Dict[int, Counter] = defaultdict(Counter)
    for q in questions:
        year = q.get("year") or 0
        profile.year_distribution[year] = profile.year_distribution.get(year, 0) + 1
        qtype = q.get("type", "未知")
        profile.type_distribution[qtype] = profile.type_distribution.get(qtype, 0) + 1
        if not year:
            continue

        chapter = None
        if retriever is not None:
            # 题干 + 选项一起检索，提升定位准确度
            query = q.get("content", "")
            opts = " ".join(o.get("text", "") for o in (q.get("options") or []))
            if opts:
                query = f"{query} {opts}"
            hits = retriever.search(query[:400], top_k=1)
            if hits:
                chapter = (hits[0].metadata.get("chapter") or "").strip() or None
        if chapter:
            year_ch[year][chapter] += 1
        else:
            profile.unmapped_questions += 1

    profile.yearly_chapter = {y: dict(c) for y, c in year_ch.items()}
    totals: Counter = Counter()
    for c in year_ch.values():
        for ch, n in c.items():
            totals[ch] += n
    profile.chapter_totals = dict(totals.most_common())
    for ch in profile.chapters:
        profile.chapter_trend[ch] = [
            (y, profile.yearly_chapter.get(y, {}).get(ch, 0)) for y in profile.years
        ]
    return profile


# ----------------------------------------------------------------------
# 预测
# ----------------------------------------------------------------------
class PredictorAgent:
    """考点预测 Agent"""

    def __init__(self, use_llm: bool = True):
        self.use_llm = use_llm
        self.llm = get_llm() if use_llm else None

    # ---------- 主流程 ----------
    def predict(
        self,
        certificate: Certificate,
        subject: Subject,
        questions: Optional[List[Dict]] = None,
        target_year: Optional[int] = None,
    ) -> Dict[str, Any]:
        print(f"\n🔮 考点预测：{certificate.name} / {subject.name}")
        print("=" * 66)

        profile = build_profile(certificate, subject, questions)
        if not profile.total_questions:
            msg = (
                f"未找到 {certificate.name}/{subject.name} 的真题数据，请先执行："
                f"python -m src.cli build --cert {certificate.id} --subject {subject.id}"
            )
            print(f"❌ {msg}")
            return {
                "error": msg,
                "certificate_id": certificate.id,
                "subject_id": subject.id,
            }

        target_year = target_year or (profile.latest_year + 1)
        print(f"📊 真题 {profile.total_questions} 道，年份 {profile.years}")
        mapped = profile.total_questions - profile.unmapped_questions
        print(f"   已映射到教材章节：{mapped} 道（未映射 {profile.unmapped_questions} 道）")
        print(f"   教材章节数：{len(profile.chapters)}")

        hot = profile.hot_chapters(window=3, top_n=8)
        rising = profile.rising_chapters()
        print("\n   近三年高频章节：")
        for ch, n in hot[:6]:
            print(f"     {n:4d}  {ch[:46]}")
        if rising:
            print("   上升趋势章节：")
            for ch, series in rising[:4]:
                print(f"     {series}  {ch[:46]}")

        evidence = self._collect_evidence(certificate, subject, hot, rising)
        print(f"\n📚 已从教材检索 {len(evidence)} 组证据，用于约束预测范围")

        bad_chapters = misaligned_chapters(certificate.id, subject.id)
        if bad_chapters:
            print("⚠️ 该教材存在章标题与目录索引不一致的章节（源数据问题）：")
            for ch in bad_chapters:
                print(f"     {ch}")
            print("   → 相关考点的“所属章节”字段仅供参考，请对照官方目录确认")

        baseline = self._statistical_baseline(profile, rising)

        result: Dict[str, Any] = {
            "certificate_id": certificate.id,
            "subject_id": subject.id,
            "certificate": certificate.name,
            "subject": subject.name,
            "target_year": target_year,
            "based_on_years": profile.years,
            "data_profile": profile.as_dict(),
            "statistical_baseline": baseline,
            "evidence": evidence,
            "predictions": baseline,   # 无 LLM 时即为最终结果
            "generated_by": "statistics",
            "data_warnings": (
                [
                    f"教材章标题与目录索引不一致（源数据问题）：{'；'.join(bad_chapters)}。"
                    f"相关考点的所属章节仅供参考。"
                ]
                if bad_chapters
                else []
            ),
        }

        if self.use_llm and self.llm is not None:
            llm_result = self._llm_predict(profile, evidence, target_year)
            if isinstance(llm_result, dict) and llm_result.get("predictions"):
                result["predictions"] = llm_result["predictions"]
                result["priority"] = llm_result.get("priority", [])
                result["study_tips"] = llm_result.get("study_tips", "")
                result["reasoning"] = llm_result.get("reasoning", "")
                result["generated_by"] = "llm+statistics"
                print("✅ 已结合教材证据完成预测")
            else:
                result["llm_error"] = "大模型未返回可解析的预测结果，已回退为统计基线"
                print("⚠️ 大模型输出无法解析，返回统计基线结果")

        result["usage"] = self.llm.usage.as_dict() if self.llm else {}
        return result

    # ---------- 教材证据 ----------
    def _collect_evidence(
        self,
        certificate: Certificate,
        subject: Subject,
        hot: List[Tuple[str, int]],
        rising: List[Tuple[str, List[int]]],
    ) -> List[Dict[str, Any]]:
        """为高潜章节取教材原文片段，作为"命题范围"证据"""
        candidates: List[str] = [ch for ch, _ in hot]
        for ch, _ in rising:
            if ch not in candidates:
                candidates.append(ch)

        evidence: List[Dict[str, Any]] = []
        try:
            retriever = HybridRetriever(certificate.id, subject.id, enable_vector=False)
        except Exception:  # noqa: BLE001
            return evidence

        for ch in candidates[:10]:
            core = re.sub(r"^第\s*[0-9一二三四五六七八九十百零〇]+\s*[章节课]\s*", "", ch) or ch
            hits = retriever.search(core, top_k=3)
            picked = [h for h in hits if (h.metadata.get("chapter") or "") == ch]
            if not picked:
                picked = hits[:1]
            if not picked:
                continue
            evidence.append(
                {
                    "chapter": ch,
                    "excerpts": [
                        {
                            "breadcrumb": h.metadata.get("breadcrumb", ""),
                            "text": h.content[:600],
                            "score": h.score,
                        }
                        for h in picked[:2]
                    ],
                }
            )
        return evidence

    # ---------- 统计基线 ----------
    def _statistical_baseline(
        self, profile: SubjectProfile, rising: List[Tuple[str, List[int]]]
    ) -> List[Dict[str, Any]]:
        """
        不依赖大模型的统计基线：结合"近年频次"与"上升趋势"排序。

        即便没有 API Key 或模型输出异常，系统仍能给出可用预测；
        也便于把 LLM 结果与基线对比，判断模型是否真的带来增益。
        """
        recent_years = sorted(profile.years)[-3:]
        recent_count: Counter = Counter()
        for y in recent_years:
            for ch, n in profile.yearly_chapter.get(y, {}).items():
                recent_count[ch] += n
        total_recent = sum(recent_count.values()) or 1

        rising_map = {ch: s for ch, s in rising}
        scored: List[Tuple[float, str, Dict[str, Any]]] = []
        for ch, cnt in recent_count.items():
            share = cnt / total_recent
            trend_bonus = 0.0
            if ch in rising_map:
                trend_bonus = 0.2
            elif profile.chapter_trend.get(ch):
                vals = [v for _, v in profile.chapter_trend[ch][-3:]]
                if len(vals) >= 2 and vals[-1] < vals[0]:
                    trend_bonus = -0.1
            score = share * (1 + trend_bonus)
            scored.append(
                (
                    score,
                    ch,
                    {
                        "topic": ch,
                        "chapter": ch,
                        "recent_questions": cnt,
                        "share": round(share, 4),
                        "trend": (
                            "上升" if trend_bonus > 0
                            else ("下降" if trend_bonus < 0 else "持平")
                        ),
                        "yearly": profile.chapter_trend.get(ch, []),
                        "reason": "基于近三年真题章节分布与趋势统计",
                        "evidence_quote": "",
                    },
                )
            )
        scored.sort(key=lambda x: -x[0])
        out: List[Dict[str, Any]] = []
        for rank, (score, ch, item) in enumerate(scored[:10], 1):
            item["rank"] = rank
            item["confidence_score"] = round(score, 4)
            item["probability"] = "高" if rank <= 3 else ("中" if rank <= 6 else "低")
            out.append(item)
        return out

    # ---------- 大模型预测 ----------
    def _llm_predict(
        self,
        profile: SubjectProfile,
        evidence: List[Dict[str, Any]],
        target_year: int,
    ) -> Optional[Dict[str, Any]]:
        ev_lines: List[str] = []
        for item in evidence[:8]:
            ev_lines.append(f"\n◆ 章节：{item['chapter']}")
            for ex in item["excerpts"][:1]:
                ev_lines.append(f"  教材原文片段：{ex['text'][:400]}")
            ev_lines.append(f"  历年题量：{profile.chapter_trend.get(item['chapter'], [])}")
        evidence_text = "\n".join(ev_lines) or "（无教材证据）"

        trend_lines = []
        for y in profile.years:
            tops = sorted(
                profile.yearly_chapter.get(y, {}).items(), key=lambda x: -x[1]
            )[:5]
            trend_lines.append(
                f"{y}年：共{profile.year_distribution.get(y, 0)}题，"
                + "；".join(f"{c}({n})" for c, n in tops)
            )

        prompt = predict_prompt(
            cert_name=certificate_name(profile.certificate_id),
            target_year=target_year,
            subject=profile.subject,
            years=profile.years,
            total_questions=profile.total_questions,
            type_distribution=profile.type_distribution,
            trend_lines="\n".join(trend_lines),
            evidence_text=evidence_text,
        )

        parsed = self.llm.complete_json(
            prompt,
            system=SYSTEM_PREDICT,
            temperature=0.3,
            max_tokens=3000,
        )
        return parsed if isinstance(parsed, dict) else None

    # ---------- 保存 ----------
    def save_prediction(
        self, result: Dict[str, Any], output_path: Optional[str] = None
    ) -> Optional[str]:
        if "error" in result:
            return None
        cert_id = result.get("certificate_id", "yijian")
        subj_id = result.get("subject_id", "management")
        path = Path(output_path or Config.prediction_path(cert_id, subj_id))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"💾 预测结果已保存：{path}")
        return str(path)


# 兼容旧导入名
DataProfiler = SubjectProfile


if __name__ == "__main__":  # pragma: no cover
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    agent = PredictorAgent(use_llm=False)
    res = agent.predict(cert, subj)
    print(json.dumps(res.get("statistical_baseline", [])[:5], ensure_ascii=False, indent=2))
