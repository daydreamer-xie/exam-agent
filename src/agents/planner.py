# src/agents/planner.py
"""
学习计划 Agent（基于测评结果 + 考点预测）

旧实现的问题：
  1. `pred_text = predictions.get("predictions", "")` —— 而预测结果是
     **字符串**形式的 JSON，`isinstance(pred_list, list)` 恒为 False，
     于是解析静默失败，提示词里塞的是一坨原始 JSON 文本；
  2. 只把"用户水平"当成一个字符串标签，没有用到任何测评细节
     （错在哪一章、错了几题、各章节掌握度），所谓"个性化"没有依据；
  3. 输出是散文，没有结构化周计划，无法跟踪执行；
  4. 目标年份 2026 写死。

本版本：
  - 直接消费 evaluator 的结构化测评结果（章节级薄弱点）；
  - 用「章节掌握度 × 考点预测权重」算出可解释的**时间分配**，
    再让大模型只负责把分配写成可执行计划 —— 既个性化又可核验；
  - 输出结构化 JSON（阶段/周次/每日任务），解析失败回退为由
    时间分配直接生成的表格化计划。
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.agents.base import save_json  # noqa: E402
from src.certificates import Certificate, Subject  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.prompts import SYSTEM_PLAN, plan_prompt  # noqa: E402


# ----------------------------------------------------------------------
# 时间分配：把"薄弱环节"与"高频考点"合成为可解释权重
# ----------------------------------------------------------------------
@dataclass
class Allocation:
    chapter: str
    predicted_share: float = 0.0     # 该章在预测中的热度
    mastery: Optional[float] = None  # 掌握度 0-1（None 表示未测评到）
    weight: float = 0.0
    hours: float = 0.0
    priority: str = "中"
    reasons: List[str] = field(default_factory=list)


def compute_allocation(
    prediction: Optional[Dict[str, Any]],
    evaluation: Optional[Dict[str, Any]],
    total_hours: float,
    candidate_chapters: Optional[List[str]] = None,
) -> List[Allocation]:
    """
    计算各章时间分配。

    权重 = 预测热度占比 × 掌握度缺口系数
      - 预测热度：来自 predictor 的结构化结果（share / confidence_score）
      - 掌握度：来自 evaluator 的逐章正确率；未测评到的章取中性 0.6，
        避免"没测到当作不会"导致时间全压到少数章节
    这样"高频且薄弱"的章获得最多时间，符合备考的边际收益最大化。
    """
    alloc: Dict[str, Allocation] = {}

    # ---- 预测侧 ----
    preds: List[Dict[str, Any]] = []
    if prediction:
        raw = prediction.get("predictions")
        if isinstance(raw, list):
            preds = [p for p in raw if isinstance(p, dict)]
        if not preds:
            baseline = prediction.get("statistical_baseline")
            if isinstance(baseline, list):
                preds = [p for p in baseline if isinstance(p, dict)]

    for p in preds:
        ch = (p.get("chapter") or p.get("topic") or "").strip()
        if not ch:
            continue
        share = p.get("share")
        if share is None:
            share = p.get("confidence_score")
        try:
            share = float(share)
        except (TypeError, ValueError):
            share = 0.0
        item = alloc.setdefault(ch, Allocation(chapter=ch))
        item.predicted_share = max(item.predicted_share, share)

    # ---- 测评侧：逐章掌握度 ----
    mastery: Dict[str, float] = {}
    if evaluation and evaluation.get("details"):
        per_chapter: Dict[str, List[bool]] = {}
        for d in evaluation["details"]:
            ch = (d.get("chapter") or "").strip()
            if not ch:
                continue
            per_chapter.setdefault(ch, []).append(bool(d.get("is_correct")))
        for ch, results in per_chapter.items():
            if results:
                mastery[ch] = sum(1 for r in results if r) / len(results)

    weak: Dict[str, int] = {}
    if evaluation:
        for wp in evaluation.get("weak_points") or []:
            if isinstance(wp, dict) and wp.get("chapter"):
                weak[wp["chapter"]] = int(wp.get("wrong", 0))

    # ---- 候选集 ----
    chapters: List[str] = list(alloc.keys())
    for src in (mastery, weak):
        for ch in src:
            if ch not in chapters:
                chapters.append(ch)
    for ch in candidate_chapters or []:
        if ch not in chapters:
            chapters.append(ch)

    if not chapters:
        return []

    # 完全没有预测热度时均匀分配，保证仍能产出计划
    if not any(a.predicted_share > 0 for a in alloc.values()):
        for ch in chapters:
            alloc.setdefault(ch, Allocation(chapter=ch)).predicted_share = 1.0

    total_share = sum(a.predicted_share for a in alloc.values()) or 1.0

    for ch in chapters:
        a = alloc.setdefault(ch, Allocation(chapter=ch))
        heat = a.predicted_share / total_share
        m = mastery.get(ch)
        a.mastery = m
        if m is None:
            gap = 0.6  # 未测评：中性
            a.reasons.append("未测评，按中性权重安排")
        else:
            gap = max(0.15, 1.0 - m)  # 掌握越好投入越少，但保留最低复习量
            a.reasons.append(f"测评掌握度 {m:.0%}")
        if ch in weak:
            a.reasons.append(f"错题 {weak[ch]} 道")
        a.weight = heat * gap

    total_weight = sum(a.weight for a in alloc.values()) or 1.0
    items = list(alloc.values())
    # 先算出未取整的小时数
    exact = [total_hours * a.weight / total_weight for a in items]
    # 最大余数法分配：保证各章小时之和**精确等于** total_hours，
    # 否则逐个 round 会累积出偏差（实测 270h 会变成 270.1h）。
    floors = [int(x * 10) / 10 for x in exact]
    remainder = round((total_hours - sum(floors)) * 10)
    if remainder > 0:
        order = sorted(
            range(len(items)), key=lambda i: -(exact[i] - floors[i])
        )
        for i in order[:remainder]:
            floors[i] = round(floors[i] + 0.1, 1)
    for a, h in zip(items, floors):
        a.hours = round(h, 1)

    ordered = sorted(alloc.values(), key=lambda x: -x.hours)
    for i, a in enumerate(ordered):
        a.priority = (
            "高" if i < max(1, len(ordered) // 3)
            else ("中" if i < max(2, len(ordered) * 2 // 3) else "低")
        )
    return ordered


# ----------------------------------------------------------------------
# 计划生成
# ----------------------------------------------------------------------
class StudyPlanner:
    """学习计划制定器"""

    def __init__(self, use_llm: bool = True):
        self.use_llm = use_llm
        self.llm = get_llm() if use_llm else None

    def create_plan(
        self,
        certificate: Certificate,
        subject: Subject,
        user_profile: Optional[Dict[str, Any]] = None,
        prediction: Optional[Dict[str, Any]] = None,
        evaluation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        制定学习计划。

        user_profile 支持：
          daily_hours（每日可用小时，默认 2）
          days_to_exam（距考试天数，默认 60）
          level / weak_points（缺省时由 evaluation 推导）
        """
        user_profile = dict(user_profile or {})
        daily_hours = float(user_profile.get("daily_hours", 2) or 2)
        days = int(user_profile.get("days_to_exam", 60) or 60)
        total_hours = max(daily_hours * days, 1.0)

        # 从测评结果推导水平与薄弱点（比让用户手填更可靠）
        level = user_profile.get("level")
        weak_points = user_profile.get("weak_points")
        if evaluation:
            level = level or evaluation.get("level")
            if not weak_points:
                weak_points = [
                    wp["chapter"] for wp in (evaluation.get("weak_points") or [])
                ]
        level = level or "未测评"
        weak_points = weak_points or ["未测评"]

        print(f"\n📚 制定学习计划：{certificate.name} / {subject.name}")
        print(f"   水平 {level}｜每日 {daily_hours}h｜剩余 {days} 天｜总计 {total_hours:.0f}h")

        # 候选章节：预测与测评都没有时，退化为"按教材全部章节均匀分配"。
        #
        # 为什么必须有这个兜底：全新用户常常是"先看计划、再做题"，
        # 此时既没有保存的预测结果、也没有测评结果。
        # 若候选集为空，compute_allocation 会返回空列表，
        # 各章时长为 0 —— 用户拿到一份"请求成功但没有任何学习内容"的计划，
        # 且界面不会报错，问题非常隐蔽（实测踩到过）。
        candidate_chapters = None
        if not prediction and not evaluation:
            try:
                from src.agents.predictor import chapter_catalog

                candidate_chapters = chapter_catalog(certificate.id, subject.id)
                if candidate_chapters:
                    print(
                        f"   ℹ️ 尚无预测/测评结果，按教材 {len(candidate_chapters)} 个章节"
                        f"均匀分配作为起点"
                    )
            except Exception:  # noqa: BLE001
                candidate_chapters = None

        allocated = compute_allocation(
            prediction, evaluation, total_hours, candidate_chapters
        )
        if not allocated:
            print(
                "⚠️ 既无预测结果也无教材章节信息，无法分配时间。请先执行："
                f"python -m src.cli build --cert {certificate.id} --subject {subject.id}"
            )
        else:
            print("   时间分配（前 6 章）：")
            for a in allocated[:6]:
                print(f"     {a.hours:5.1f}h  [{a.priority}] {a.chapter[:40]}")

        result: Dict[str, Any] = {
            "certificate_id": certificate.id,
            "subject_id": subject.id,
            "certificate": certificate.name,
            "subject": subject.name,
            "user_level": level,
            "weak_points": weak_points,
            "daily_hours": daily_hours,
            "days_to_exam": days,
            "total_hours": total_hours,
            "target_year": (prediction or {}).get("target_year"),
            "allocation": [a.__dict__ for a in allocated],
            "plan": self._baseline_plan(
                allocated, subject, daily_hours, days, level, weak_points
            ),
            "generated_by": "allocation",
        }

        if self.use_llm and self.llm is not None:
            llm_plan = self._llm_plan(
                allocated, subject, daily_hours, days, total_hours, level, weak_points
            )
            if isinstance(llm_plan, dict) and llm_plan.get("phases"):
                llm_plan = self._reconcile_plan(
                    llm_plan, days, daily_hours, total_hours
                )
                result["plan"] = llm_plan
                result["generated_by"] = "llm+allocation"
                print("✅ 已生成结构化学习计划")
            else:
                result["llm_error"] = "大模型未返回可解析的计划，已回退为时间分配表"
                print("⚠️ 大模型输出无法解析，使用时间分配表")

        result["usage"] = self.llm.usage.as_dict() if self.llm else {}
        return result

    # ---------- 无 LLM 的计划 ----------
    def _baseline_plan(
        self,
        allocated: List[Allocation],
        subject: Subject,
        daily_hours: float,
        days: int,
        level: str,
        weak_points: List[str],
    ) -> Dict[str, Any]:
        """由时间分配直接生成三阶段计划（不依赖大模型）"""
        phases = [
            ("基础期", 0.45, "通读教材，建立章节框架，完成课后自测"),
            ("强化期", 0.35, "针对高频与薄弱章节做专项练习，整理错题"),
            ("冲刺期", 0.20, "真题限时训练，复盘错题与预测考点"),
        ]
        total_hours = max(daily_hours * days, 1.0)
        out_phases: List[Dict[str, Any]] = []
        for name, ratio, goal in phases:
            hours = round(total_hours * ratio, 1)
            phase_days = max(int(days * ratio), 1)
            tasks = []
            for a in allocated[:6]:
                mins = int(a.hours * ratio * 60)
                if mins <= 0:
                    continue
                tasks.append(
                    {
                        "chapter": a.chapter,
                        "priority": a.priority,
                        "minutes_total": mins,
                        "minutes_per_day": max(int(mins / phase_days), 5),
                    }
                )
            out_phases.append(
                {
                    "phase": name,
                    "days": phase_days,
                    "hours": hours,
                    "goal": goal,
                    "tasks": tasks,
                }
            )
        return {
            "phases": out_phases,
            "notes": (
                f"科目：{subject.name}；当前水平：{level}；"
                f"薄弱环节：{', '.join(weak_points[:5])}；"
                f"每日 {daily_hours} 小时，共 {days} 天。"
            ),
            "generated_by": "allocation-table",
        }

    # ---------- 大模型计划 ----------
    def _llm_plan(
        self,
        allocated: List[Allocation],
        subject: Subject,
        daily_hours: float,
        days: int,
        total_hours: float,
        level: str,
        weak_points: List[str],
    ) -> Optional[Dict[str, Any]]:
        alloc_lines = [
            f"  - {a.chapter}：{a.hours}h（优先级{a.priority}，"
            f"预测权重{a.predicted_share:.4f}，掌握度"
            f"{'未测评' if a.mastery is None else format(a.mastery, '.0%')}）"
            for a in allocated[:12]
        ]
        prompt = plan_prompt(
            subject=subject.name,
            level=level,
            weak_points=", ".join(weak_points[:8]),
            daily_hours=daily_hours,
            days=days,
            total_hours=total_hours,
            alloc_lines="\n".join(alloc_lines),
        )

        parsed = self.llm.complete_json(
            prompt,
            system=SYSTEM_PLAN,
            temperature=0.4,
            max_tokens=3000,
        )
        return parsed if isinstance(parsed, dict) else None

    # ---------- 计划一致性校正 ----------
    def _reconcile_plan(
        self,
        plan: Dict[str, Any],
        days: int,
        daily_hours: float,
        total_hours: float,
    ) -> Dict[str, Any]:
        """
        校正大模型输出与实际时间预算的矛盾。

        实测模型会自作主张：给出 27+45+18=90 天，但阶段小时数写成
        54+135+81=270h —— 而 27/45/18 天 × 每日 3h 只能是 54/135/54。
        这类内部矛盾会让用户按错误的小时数执行，因此这里统一以
        **每日小时数 × 天数** 为准重算阶段小时，并记录校正痕迹。
        """
        phases = plan.get("phases") or []
        if not phases:
            return plan

        # 天数归一化：保证总和等于 days
        raw_days = [max(int(p.get("days") or 0), 0) for p in phases]
        if sum(raw_days) <= 0:
            raw_days = [max(days // len(phases), 1)] * len(phases)
        scale = days / sum(raw_days) if sum(raw_days) else 1.0
        new_days = [max(int(round(d * scale)), 1) for d in raw_days]
        # 修正取整误差，把差额补到最大的阶段
        diff = days - sum(new_days)
        if diff != 0:
            idx = max(range(len(new_days)), key=lambda i: new_days[i])
            new_days[idx] = max(new_days[idx] + diff, 1)

        corrected = False
        for p, d in zip(phases, new_days):
            old_days = p.get("days")
            old_hours = p.get("hours")
            p["days"] = d
            p["hours"] = round(d * daily_hours, 1)
            if old_days != d or (
                old_hours is not None and abs(float(old_hours) - p["hours"]) > 0.05
            ):
                corrected = True

        plan["_reconciled"] = corrected
        plan["_totals"] = {
            "days": sum(p["days"] for p in phases),
            "hours": round(sum(p["hours"] for p in phases), 1),
            "daily_hours": daily_hours,
            "expected_hours": round(total_hours, 1),
        }
        if corrected:
            print(
                f"   ℹ️ 已校正大模型计划的时间矛盾："
                f"阶段合计 {plan['_totals']['days']} 天 / "
                f"{plan['_totals']['hours']}h（每日 {daily_hours}h）"
            )
        return plan

    # ---------- 保存 ----------
    def save_plan(
        self, result: Dict[str, Any], output_path: Optional[str] = None
    ) -> Optional[str]:
        if result.get("error"):
            return None
        path = output_path or Config.plan_path(
            result.get("certificate_id", "yijian"),
            result.get("subject_id", "management"),
        )
        saved = save_json(result, path)
        print(f"💾 学习计划已保存：{saved}")
        return saved


if __name__ == "__main__":  # pragma: no cover
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    planner = StudyPlanner(use_llm=False)
    plan = planner.create_plan(cert, subj)
    print(json.dumps(plan["plan"]["phases"][0], ensure_ascii=False, indent=2)[:800])
