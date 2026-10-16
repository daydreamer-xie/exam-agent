# src/agents/evaluator.py
"""
用户水平测评 Agent

旧实现的问题：
  1. `save_result()` 写 `Config.EVALUATION_DIR`，而 config 里没有这个属性
     —— 一保存就 AttributeError，整个测评链路不可用；
  2. `generate_test()` 过滤 `q.get("options")`，而当时 1537/1576 道选择题
     options 为空，导致几乎每个科目都抽不出题；
  3. `evaluate()` 用 `index` 在科目内查题，但 index 是「每年每题型」从 1 重新编号，
     跨年份会撞号 —— 抽到的题与判分的题可能不是同一道；
  4. 知识点关键词写死了管理科目的类别，套用到法规/经济/机电上结论无意义。

本版本：
  - 用题目在数据中的**唯一位置**（question_uid）定位，杜绝撞号；
  - 抽题按年份分层，覆盖多个年份，测评更有区分度；
  - 薄弱点来自"错题所属教材章节"的真实统计（章节来自教材，不写死）；
  - 保存路径统一走 Config，不会再 AttributeError。
"""

from __future__ import annotations

import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.agents.base import load_exam_questions, save_json  # noqa: E402
from src.certificates import Certificate, Subject  # noqa: E402


def question_uid(certificate_id: str, subject_id: str, i: int) -> str:
    """题目唯一标识：用数据中的位置，避免 index 跨年份撞号"""
    return f"{certificate_id}:{subject_id}:{i}"


class UserEvaluator:
    """用户水平测评器"""

    def __init__(
        self,
        certificate: Certificate,
        subject: Subject,
        data_path: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        self.certificate = certificate
        self.subject = subject
        if data_path:
            import json

            with open(data_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        else:
            self.data = load_exam_questions(certificate.id, subject.id)

        # uid -> 题目（唯一、稳定）
        self.by_uid: Dict[str, Dict[str, Any]] = {}
        self.choice_questions: List[Dict[str, Any]] = []
        for i, q in enumerate(self.data):
            uid = question_uid(certificate.id, subject.id, i)
            q["_uid"] = uid
            self.by_uid[uid] = q
            if (
                q.get("type") in ("单选题", "多选题")
                and q.get("answer")
                and q.get("options")
            ):
                self.choice_questions.append(q)

        if seed is not None:
            random.seed(seed)

        print(
            f"📚 {certificate.name}/{subject.name}：共 {len(self.data)} 道题，"
            f"可用于测评的选择题 {len(self.choice_questions)} 道"
        )

    # ========== 1. 生成测试题 ==========
    def generate_test(
        self,
        num_questions: int = 10,
        strategy: str = "stratified",
        years: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        生成测评题。

        strategy:
          - stratified（默认）：按年份分层抽样，尽量覆盖多个年份
          - recent：优先用最近 2 年真题
          - random：纯随机
        """
        pool = self.choice_questions
        if years:
            pool = [q for q in pool if q.get("year") in years]
        if not pool:
            print("⚠️ 没有可用的选择题（缺选项或答案），无法生成测评")
            return []

        num_questions = min(num_questions, len(pool))

        if strategy == "random":
            selected = random.sample(pool, num_questions)
        elif strategy == "recent":
            recent = sorted({q.get("year", 0) for q in pool}, reverse=True)[:2]
            sub = [q for q in pool if q.get("year") in recent] or pool
            selected = random.sample(sub, min(num_questions, len(sub)))
        else:  # stratified：按年份分层
            by_year: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for q in pool:
                by_year[q.get("year", 0)].append(q)
            year_keys = sorted(by_year, reverse=True)
            selected: List[Dict[str, Any]] = []
            per_year = max(1, num_questions // max(len(year_keys), 1))
            for y in year_keys:
                bucket = by_year[y]
                take = min(per_year, len(bucket))
                selected.extend(random.sample(bucket, take))
                if len(selected) >= num_questions:
                    break
            if len(selected) < num_questions:
                chosen = {q["_uid"] for q in selected}
                rest = [q for q in pool if q["_uid"] not in chosen]
                selected.extend(
                    random.sample(rest, min(num_questions - len(selected), len(rest)))
                )
            selected = selected[:num_questions]

        random.shuffle(selected)
        return selected

    # ========== 2. 评估答案 ==========
    def evaluate(self, answers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        评估作答。

        answers 形如 [{"question_uid": "...", "user_answer": "B"}]，
        也兼容旧的 {"question_id": <index>, ...}（按 index 兜底）。
        """
        correct_count = 0
        details: List[Dict[str, Any]] = []
        wrong_chapters: Counter = Counter()
        wrong_questions: List[Dict[str, Any]] = []

        for ans in answers:
            q = None
            uid = ans.get("question_uid")
            if uid:
                q = self.by_uid.get(uid)
            if q is None and ans.get("question_id") is not None:
                for cand in self.by_uid.values():
                    if cand.get("index") == ans.get("question_id"):
                        q = cand
                        break
            if q is None:
                continue

            user_answer = str(ans.get("user_answer", "")).strip().upper()
            correct_answer = str(q.get("answer", "")).strip().upper()
            # 多选按集合比较，忽略顺序（"ABC" 与 "CBA" 等价）
            if q.get("type") == "多选题":
                is_correct = (
                    bool(user_answer) and sorted(user_answer) == sorted(correct_answer)
                )
            else:
                is_correct = bool(user_answer) and user_answer == correct_answer

            if is_correct:
                correct_count += 1

            # 逐题记录所属章节：planner 需要"每章掌握度"来算时间分配，
            # 只记录错题的章节不够（无法得到正确率）。
            chapter = q.get("_chapter") or self._chapter_of(q)
            if chapter:
                q["_chapter"] = chapter

            if not is_correct:
                if chapter:
                    wrong_chapters[chapter] += 1
                wrong_questions.append(
                    {
                        "uid": q.get("_uid"),
                        "index": q.get("index"),
                        "year": q.get("year"),
                        "content": (q.get("content") or "")[:120],
                        "correct_answer": correct_answer,
                        "user_answer": user_answer,
                    }
                )

            details.append(
                {
                    "uid": q.get("_uid"),
                    "index": q.get("index"),
                    "year": q.get("year"),
                    "chapter": chapter,
                    "user_answer": user_answer,
                    "correct_answer": correct_answer,
                    "is_correct": is_correct,
                    "analysis": "" if is_correct else (q.get("analysis") or "")[:500],
                }
            )

        total = len(details)
        score = (correct_count / total * 100) if total else 0.0

        return {
            "certificate_id": self.certificate.id,
            "subject_id": self.subject.id,
            "certificate": self.certificate.name,
            "subject": self.subject.name,
            "total_questions": total,
            "correct": correct_count,
            "score": round(score, 1),
            "level": self._get_level(score),
            "details": details,
            "wrong_questions": wrong_questions,
            "weak_points": [
                {"chapter": ch, "wrong": n} for ch, n in wrong_chapters.most_common(8)
            ],
        }

    def _chapter_of(self, q: Dict[str, Any]) -> Optional[str]:
        """用检索把题目定位到教材章节（用于薄弱点归因）"""
        if not hasattr(self, "_retriever"):
            try:
                from src.loaders.rag.retriever import HybridRetriever

                self._retriever = HybridRetriever(
                    self.certificate.id, self.subject.id, enable_vector=False
                )
            except Exception:  # noqa: BLE001
                self._retriever = None
        if self._retriever is None:
            return None
        hits = self._retriever.search((q.get("content") or "")[:300], top_k=1)
        if not hits:
            return None
        return (hits[0].metadata.get("chapter") or "").strip() or None

    def _get_level(self, score: float) -> str:
        if score >= 90:
            return "优秀"
        if score >= 75:
            return "良好"
        if score >= 60:
            return "合格"
        if score >= 40:
            return "薄弱"
        return "需系统学习"

    # ========== 3. 保存 ==========
    def save_result(self, result: Dict[str, Any]) -> str:
        path = Config.evaluation_path(self.certificate.id, self.subject.id)
        saved = save_json(result, path)
        print(f"💾 测评结果已保存：{saved}")
        return saved


if __name__ == "__main__":  # pragma: no cover
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    ev = UserEvaluator(cert, subj, seed=42)
    test = ev.generate_test(5)
    for q in test:
        print(f"  {q['index']}. {(q.get('content') or '')[:60]}")
    mock = [{"question_uid": q["_uid"], "user_answer": "A"} for q in test]
    res = ev.evaluate(mock)
    print(f"得分 {res['score']} ({res['level']})，薄弱点 {res['weak_points']}")
