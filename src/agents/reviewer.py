# src/agents/reviewer.py
"""
真题数据复核 Agent

旧实现的问题：
  1. `scan_all()` 自己 `load_data()` 读了一份数据，`run()` 又读了一份，
     修复时改的是 `self.issues` 里持有的 dict —— 与 `data` **不是同一批对象**，
     最后 `save_data(data, …)` 写出的是**未修复**的数据，LLM 修复全部丢失；
  2. 输出路径用 `self.data_path.replace(".json", "_reviewed.json")`，
     与 `Config.EXAM_CLEANED_PATH`（data/cleaned/…）不一致，
     下游 evaluator 因此永远读不到复核结果；
  3. `missing_answer` 直接用 LLM 猜答案 —— 真题答案必须可溯源，
     凭空生成等于**引入错误答案**。

本版本：
  - 单一数据源：在内存里改、改完直接落盘，杜绝"改了没保存"；
  - 复核结果写回 Config 的规范路径，下游能读到；
  - 默认不篡改答案，只标注 `needs_review`，把不确定性交给人；
  - 所有自动修复都带 `_fixed_by` 溯源字段；答案推断需显式开启。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.agents.base import load_exam_questions, save_json  # noqa: E402
from src.certificates import Certificate, Subject  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.prompts import (  # noqa: E402
    review_analysis_prompt,
    review_infer_answer_prompt,
    review_system,
)


def certificate_label(certificate_id: str) -> str:
    """证书展示名（供提示词使用，不写死"一建"）"""
    try:
        from src.certificates import get_certificate

        return get_certificate(certificate_id).name
    except Exception:  # noqa: BLE001
        return certificate_id


class ExamReviewer:
    """真题数据复核器"""

    def __init__(
        self,
        certificate: Certificate,
        subject: Subject,
        data: Optional[List[Dict[str, Any]]] = None,
        use_llm: bool = False,
        allow_answer_inference: bool = False,
    ):
        self.certificate = certificate
        self.subject = subject
        self.data = (
            data
            if data is not None
            else load_exam_questions(certificate.id, subject.id)
        )
        self.use_llm = use_llm
        self.allow_answer_inference = allow_answer_inference
        self.llm = get_llm() if use_llm else None
        self.issues: List[Dict[str, Any]] = []
        self.fixed_count = 0

    # ========== 1. 检测 ==========
    def detect_issues(self, q: Dict[str, Any]) -> List[Dict[str, Any]]:
        issues: List[Dict[str, Any]] = []
        qtype = q.get("type")
        answer = str(q.get("answer") or "").strip()

        if qtype in ("单选题", "多选题"):
            if not q.get("options"):
                issues.append(
                    {"type": "missing_options", "severity": "high", "desc": "选择题无选项"}
                )
            elif len(q["options"]) < Config.MIN_OPTIONS_COUNT:
                issues.append(
                    {
                        "type": "incomplete_options",
                        "severity": "high",
                        "desc": f"选项仅 {len(q['options'])} 个",
                    }
                )
            if not answer:
                issues.append(
                    {"type": "missing_answer", "severity": "high", "desc": "答案为空"}
                )
            elif re.fullmatch(r"[A-E]+", answer) and q.get("options"):
                labels = {o["label"] for o in q["options"]}
                if not set(answer).issubset(labels):
                    issues.append(
                        {
                            "type": "answer_out_of_range",
                            "severity": "high",
                            "desc": f"答案 {answer} 超出选项范围 {sorted(labels)}",
                        }
                    )
            if not q.get("analysis"):
                issues.append(
                    {"type": "missing_analysis", "severity": "medium", "desc": "解析为空"}
                )
            if len(q.get("content") or "") < Config.MIN_CONTENT_LENGTH:
                issues.append(
                    {"type": "short_content", "severity": "medium", "desc": "题干过短"}
                )
        return issues

    def scan_all(self) -> List[Dict[str, Any]]:
        """扫描当前数据（不重新读盘，保证与修复对象是同一批）"""
        self.issues = []
        for i, q in enumerate(self.data):
            found = self.detect_issues(q)
            if found:
                self.issues.append(
                    {
                        "uid": q.get("_uid", i),
                        "qid": f"{self.subject.name}-{q.get('year')}-{q.get('index')}",
                        "issues": found,
                        "index": i,
                    }
                )
        print(f"📖 扫描 {len(self.data)} 道题，发现 {len(self.issues)} 道存在问题")
        return self.issues

    # ========== 2. 修复 ==========
    def _fix_analysis_with_llm(self, q: Dict[str, Any]) -> bool:
        """用教材证据补解析。先检索教材原文，让解析有据可依。"""
        if self.llm is None:
            return False
        options = "\n".join(
            f"{o['label']}. {o['text']}" for o in (q.get("options") or [])
        )
        evidence = ""
        try:
            from src.loaders.rag.retriever import HybridRetriever

            r = HybridRetriever(
                self.certificate.id, self.subject.id, enable_vector=False
            )
            evidence = r.search_text(q.get("content", "")[:300], top_k=2, max_chars=1200)
        except Exception:  # noqa: BLE001
            evidence = ""

        prompt = review_analysis_prompt(
            cert_label=certificate_label(self.certificate.id),
            content=q.get("content", ""),
            options=options,
            answer=q.get("answer", ""),
            evidence=evidence,
        )
        out = self.llm.complete(
            prompt,
            system=review_system(certificate_label(self.certificate.id)),
            temperature=0.2,
            max_tokens=400,
        )
        if out and len(out.strip()) > 20:
            q["analysis"] = out.strip()
            q["_fixed_by"] = "LLM(教材检索)"
            return True
        return False

    def _infer_answer_with_llm(self, q: Dict[str, Any]) -> bool:
        """⚠️ 让模型猜答案：默认关闭。真题答案涉及正确性，必须谨慎。"""
        if self.llm is None or not self.allow_answer_inference:
            return False
        options = "\n".join(
            f"{o['label']}. {o['text']}" for o in (q.get("options") or [])
        )
        prompt = review_infer_answer_prompt(
            content=q.get("content", ""), options=options
        )
        out = self.llm.complete(prompt, temperature=0.0, max_tokens=20)
        m = re.search(r"[A-E]{1,5}", out or "")
        if m:
            q["answer"] = m.group()
            q["_fixed_by"] = "LLM推断"
            q["_inferred"] = True  # 明确标记推断来源，便于人工复核
            q["needs_review"] = "inferred_answer"
            return True
        return False

    # ========== 3. 主流程 ==========
    def run(self) -> List[Dict[str, Any]]:
        """执行复核流程，返回修复后的数据（并落盘）"""
        print("\n" + "=" * 60)
        print(f"🧹 数据复核：{self.certificate.name}/{self.subject.name}")
        print("=" * 60)
        self.scan_all()

        if not self.issues:
            print("✅ 未发现问题")
            return self.data

        stats: Dict[str, int] = {}
        for item in self.issues:
            for issue in item["issues"]:
                stats[issue["type"]] = stats.get(issue["type"], 0) + 1
        print("\n问题统计：")
        for t, c in sorted(stats.items(), key=lambda x: -x[1]):
            print(f"  {t}: {c} 道")

        # 默认：标注待复核，不篡改事实性字段
        for item in self.issues:
            q = self.data[item["index"]]
            q.setdefault(
                "needs_review", ",".join(sorted({i["type"] for i in item["issues"]}))
            )

        if self.use_llm and self.llm is not None:
            targets = [
                self.data[it["index"]]
                for it in self.issues
                if any(i["type"] == "missing_analysis" for i in it["issues"])
            ]
            print(f"\n🔧 用教材证据补全 {len(targets)} 道题的解析（上限 50 道）…")
            for q in targets[:50]:
                if self._fix_analysis_with_llm(q):
                    self.fixed_count += 1

            if self.allow_answer_inference:
                ans_targets = [
                    self.data[it["index"]]
                    for it in self.issues
                    if any(i["type"] == "missing_answer" for i in it["issues"])
                ]
                print(
                    f"⚠️ 已启用答案推断，将为 {len(ans_targets)} 道题生成候选答案"
                    f"（标记 _inferred，需人工确认）"
                )
                for q in ans_targets[:20]:
                    if self._infer_answer_with_llm(q):
                        self.fixed_count += 1

        # 落盘到规范路径，保证下游能读到
        out_path = Config.exam_reviewed_path(self.certificate.id, self.subject.id)
        save_json(self.data, out_path)
        print(f"\n✅ 复核完成：修复 {self.fixed_count} 处 -> {out_path}")
        return self.data


if __name__ == "__main__":  # pragma: no cover
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    ExamReviewer(cert, subj, use_llm=False).run()
