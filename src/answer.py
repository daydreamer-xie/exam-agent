# src/answer.py
"""
检索增强回答（RAG Answer）

目标：**图表与表格的相关性在回答环节不能丢**。

为什么需要单独一层：
  教材里大量内容依赖图表（"见下图"、"根据下表数据…"）。
  纯文本检索会把表格打散成零散数字、把图片变成空白，
  模型于是：
    - 拿不到表格的行列关系，算出错误结论；
    - 完全忽略"如图所示"类题目，给出看似合理但无依据的答案。

本模块的做法：
  1. 检索结果**按来源分组**（正文/表格/图片），在提示词里显式标注类型；
  2. 若命中块依赖图表，在提示词中明确要求"必须结合原表/原图，
     不得臆造数值"，并在返回结果里附 `visual_note`；
  3. 若**证据不足**（没有检索到相关内容），直接返回"资料中未找到依据"，
     不让模型自由发挥 —— 这是考证场景下最重要的正确性约束；
  4. 答案带 `citations`（章节 + 出处），可核验。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.loaders.rag.retriever import HybridRetriever, RetrievalResult  # noqa: E402
from src.prompts import SYSTEM_ANSWER, answer_prompt  # noqa: E402

# 题目里指示"依赖图表"的线索
_VISUAL_DEP_RE = re.compile(
    r"(如下[图表]|下[图表]所示|见下[图表]|根据下[图表]|上[图表]所示|"
    r"图\s*\d|表\s*\d|所示|如图|见表|见图|图中所|表中|图示|示意图|网络图|"
    r"横道图|流程图|数据表|参数表)"
)


def question_needs_visual(text: str) -> bool:
    """题目是否依赖图表（需要提醒"结合原表/原图"）"""
    return bool(_VISUAL_DEP_RE.search(text or ""))


def _format_evidence(hits: List[RetrievalResult], max_chars: int = 6000) -> str:
    """把检索结果格式化成带类型与出处的证据块"""
    blocks: List[str] = []
    total = 0
    for i, h in enumerate(hits, 1):
        kinds = []
        if h.has_table:
            kinds.append("表格")
        if h.has_image:
            kinds.append("图片")
        kind = "/".join(kinds) if kinds else "正文"
        header = h.metadata.get("breadcrumb") or h.metadata.get("chapter") or ""
        piece = f"[证据{i}][{kind}] {header}\n{h.content}"
        if total + len(piece) > max_chars:
            break
        blocks.append(piece)
        total += len(piece)
    return "\n\n".join(blocks)


def _build_answer_prompt(question: str, evidence_text: str) -> str:
    """
    问答提示词（非流式 answer 与流式 answer_stream **共用同一处**）。

    模板已外置到 `src.prompts`，此处保留薄封装以兼容既有调用与测试。
    """
    return answer_prompt(question, evidence_text)


class AnswerAgent:
    """基于教材检索的回答器（严格限定在检索到的范围内）"""

    def __init__(
        self,
        certificate_id: str,
        subject_id: str,
        use_llm: bool = True,
        enable_vector: bool = False,
        top_k: Optional[int] = None,
    ):
        self.certificate_id = certificate_id
        self.subject_id = subject_id
        self.retriever = HybridRetriever(
            certificate_id, subject_id, enable_vector=enable_vector
        )
        self.use_llm = use_llm
        self.llm = get_llm() if use_llm else None
        self.top_k = top_k or Config.RETRIEVAL_TOP_K

    def answer(
        self,
        question: str,
        top_k: Optional[int] = None,
        chapter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        回答一个问题。

        返回结构：
          answer         回答文本
          citations      引用出处（章节 + 类型）
          evidence       原始证据块
          visual_note    若依赖图表，提示需结合原表/原图
          grounded       是否有检索依据（False 表示资料内无依据）
        """
        top_k = top_k or self.top_k
        hits = self.retriever.search(question, top_k=top_k, chapter=chapter)

        needs_visual = question_needs_visual(question)
        has_visual_evidence = any(h.needs_visual for h in hits)

        citations = [
            {
                "index": i,
                "chapter": h.metadata.get("chapter"),
                "breadcrumb": h.metadata.get("breadcrumb"),
                "source": h.metadata.get("source"),
                "score": h.score,
                "type": (
                    "表格" if h.has_table else "图片" if h.has_image else "正文"
                ),
            }
            for i, h in enumerate(hits, 1)
        ]

        result: Dict[str, Any] = {
            "question": question,
            "certificate_id": self.certificate_id,
            "subject_id": self.subject_id,
            "grounded": bool(hits),
            "citations": citations,
            "evidence": [
                {
                    "content": h.content,
                    "breadcrumb": h.metadata.get("breadcrumb"),
                    "score": h.score,
                    "has_table": h.has_table,
                    "has_image": h.has_image,
                }
                for h in hits
            ],
            "visual_note": "",
        }

        # ---- 无依据：绝不自由发挥 ----
        if not hits:
            result["answer"] = (
                "教材资料中未检索到与该问题相关的内容，无法给出有依据的回答。"
                "建议确认科目/证书是否正确，或先补充相应教材数据。"
            )
            result["generated_by"] = "no-evidence"
            return result

        if needs_visual and has_visual_evidence:
            result["visual_note"] = (
                "该问题涉及图表/表格，回答依据的是教材中的图表内容；"
                "涉及具体数值或图形判断时，请结合原图/原表核对。"
            )

        if not (self.use_llm and self.llm is not None):
            # 无 LLM：直接返回证据摘要，保证仍然可用且不臆造
            result["answer"] = _format_evidence(hits, max_chars=2500)
            result["generated_by"] = "evidence-only"
            return result

        evidence_text = _format_evidence(hits)
        prompt = _build_answer_prompt(question, evidence_text)

        answer = self.llm.complete(
            prompt,
            system=SYSTEM_ANSWER,
            temperature=0.2,
            max_tokens=1200,
        )
        if answer.strip():
            result["answer"] = answer.strip()
            result["generated_by"] = "llm+retrieval"
        else:
            result["answer"] = _format_evidence(hits, max_chars=2500)
            result["generated_by"] = "evidence-only(fallback)"
        result["usage"] = self.llm.usage.as_dict() if self.llm else {}
        return result

    def answer_stream(
        self,
        question: str,
        top_k: Optional[int] = None,
        chapter: Optional[str] = None,
    ):
        """
        流式回答：先 yield 元信息（证据/引用），再逐段 yield 文本增量。

        yield 形如 ("meta", {...}) 与 ("delta", "文字")，最后 ("done", {...})。
        Web 层据此转成 SSE：用户能**立刻**看到命中了哪些章节，
        再接续看到回答逐字出现，而不是等十几秒后一次性出现
        （长回答时体验差别很大）。

        没有依据时**不请求大模型**，直接返回明确的拒答文本。
        """
        top_k = top_k or self.top_k
        hits = self.retriever.search(question, top_k=top_k, chapter=chapter)

        needs_visual = question_needs_visual(question)
        has_visual_evidence = any(h.needs_visual for h in hits)
        citations = [
            {
                "index": i,
                "chapter": h.metadata.get("chapter"),
                "breadcrumb": h.metadata.get("breadcrumb"),
                "source": h.metadata.get("source"),
                "score": h.score,
                "type": "表格" if h.has_table else "图片" if h.has_image else "正文",
            }
            for i, h in enumerate(hits, 1)
        ]
        visual_note = ""
        if needs_visual and has_visual_evidence:
            visual_note = (
                "该问题涉及图表/表格，回答依据的是教材中的图表内容；"
                "涉及具体数值或图形判断时，请结合原图/原表核对。"
            )

        if not hits:
            yield "meta", {
                "grounded": False,
                "citations": [],
                "visual_note": "",
                "generated_by": "no-evidence",
            }
            yield "delta", (
                "教材资料中未检索到与该问题相关的内容，无法给出有依据的回答。"
                "建议确认科目/证书是否正确，或先补充相应教材数据。"
            )
            yield "done", {"grounded": False}
            return

        use_llm = bool(self.use_llm and self.llm is not None)
        yield "meta", {
            "grounded": True,
            "citations": citations,
            "visual_note": visual_note,
            "generated_by": "llm+retrieval" if use_llm else "evidence-only",
        }

        step = 200
        if not use_llm:
            text = _format_evidence(hits, max_chars=2500)
            for i in range(0, len(text), step):
                yield "delta", text[i : i + step]
            yield "done", {"grounded": True, "generated_by": "evidence-only"}
            return

        evidence_text = _format_evidence(hits)
        prompt = _build_answer_prompt(question, evidence_text)
        try:
            for piece in self.llm.stream(
                prompt,
                system=SYSTEM_ANSWER,
                temperature=0.2,
                max_tokens=1200,
            ):
                yield "delta", piece
            yield "done", {
                "grounded": True,
                "generated_by": "llm+retrieval",
                "usage": self.llm.usage.as_dict(),
            }
        except Exception as exc:  # noqa: BLE001
            # 流式失败：降级为证据摘要，保证用户仍拿到可核验内容
            yield "delta", (
                f"\n\n⚠️ 生成中断（{type(exc).__name__}），以下为检索到的教材原文：\n\n"
            )
            text = _format_evidence(hits, max_chars=2500)
            for i in range(0, len(text), step):
                yield "delta", text[i : i + step]
            yield "done", {"grounded": True, "generated_by": "evidence-only(fallback)"}


def answer_question(
    certificate_id: str,
    subject_id: str,
    question: str,
    use_llm: bool = True,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """便捷入口"""
    return AnswerAgent(certificate_id, subject_id, use_llm=use_llm).answer(
        question, top_k=top_k
    )


if __name__ == "__main__":  # pragma: no cover
    import json

    a = AnswerAgent("yijian", "management", use_llm=False)
    res = a.answer("网络计划的关键线路如何确定？")
    print(json.dumps({k: v for k, v in res.items() if k != "evidence"},
                     ensure_ascii=False, indent=2))
