# src/graph/qa_graph.py
"""
教材问答 LangGraph 图（Corrective RAG 变体）

普通 RAG 是「检索一次 → 生成」，检索质量差时模型只能硬答或空答。
本图把检索质量判断与查询改写显式建模为节点与条件边：

    START → prepare → retrieve → grade ──(证据达标)──────────────┐
                        ▲         │                              │
                        │         └─(不达标且可改写)→ rewrite ──┤
                        │                              │       ▼
                        └──────────────────────────────┘   generate → verify ──(重试)──┐
                                                                        │              │
                                                                        │◄─────────────┘
                                                                        ▼
                                                                    finalize → END

关键设计：
  1. **相关性判定不依赖 LLM**：BM25 对任何查询都会返回"字面有重叠"的片段，
     RRF 分数（0.02 量级）也没有区分度。这里用「查询词覆盖率」做确定性判定
     —— 从问题里抽有效二元词，计算在 top-3 证据中的命中比例，低于阈值即判不达标。
     零成本、可复现、可解释（缺了哪些词一目了然）。
  2. **改写是条件动作**：仅当判定不达标、且启用了 LLM、且未超过改写上限时才触发；
     无 LLM 时直接进入生成节点，由"无依据就明说"的兜底逻辑收口，绝不硬答。
  3. **回答校验**：校验答案非空、有依据时引用非空；不通过且允许重试时回到生成节点
     以更低温度重生成一次，避免把空回答交付给用户。
  4. **返回结构与 `AnswerAgent.answer()` 兼容**，前端/CLI 可无缝切换。
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from langgraph.graph import END, START, StateGraph

from src.answer import question_needs_visual
from src.certificates import resolve
from src.graph.state import QAState, trace_entry
from src.llm import get_llm
from src.prompts import SYSTEM_ANSWER, answer_prompt

# ----------------------------------------------------------------------
# 检索器缓存：BM25 索引构建约 0.2–1s，按 (证书, 科目, 是否向量) 复用
# ----------------------------------------------------------------------
_RETRIEVER_CACHE: Dict[Tuple[str, str, bool], Any] = {}
_RETRIEVER_LOCK = threading.Lock()


def _get_retriever(certificate_id: str, subject_id: str, enable_vector: bool):
    from src.loaders.rag.retriever import HybridRetriever

    key = (certificate_id, subject_id, bool(enable_vector))
    with _RETRIEVER_LOCK:
        retriever = _RETRIEVER_CACHE.get(key)
        if retriever is None:
            retriever = HybridRetriever(
                certificate_id, subject_id, enable_vector=bool(enable_vector)
            )
            _RETRIEVER_CACHE[key] = retriever
        return retriever


def clear_retriever_cache() -> None:
    """数据库重建后调用，避免继续使用旧索引"""
    with _RETRIEVER_LOCK:
        _RETRIEVER_CACHE.clear()


# ----------------------------------------------------------------------
# 证据相关性判定（确定性，不调用 LLM）
# ----------------------------------------------------------------------
# 虚词：只过滤真正不携带语义的单字，避免误伤"关键/关于/能力"等实词
_PARTICLE_CHARS = set("的了是在和与及或吗呢啊吧呀哦嗯怎什哪请")

# 停用词（按词过滤，而不是按字过滤）：口语疑问词与无检索价值的泛词
_STOP_TERMS = {
    "如何", "怎么", "怎样", "什么", "多少", "是否", "哪些", "哪个", "请问",
    "一下", "为什么", "以及", "关于", "对于", "可以", "需要", "应该", "进行",
    "包括", "主要", "下列", "其中", "这个", "那个", "我们", "你们", "解释",
}

_TERM_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9]{2,}")
_ALNUM_RE = re.compile(r"^[A-Za-z0-9]+$")
# 先剔除停用词/虚词，再切二元组：否则"线路如何确定"会切出"路如/何确"
# 这类跨词碎片，把覆盖率的分母撑大，误伤本来相关的证据。
_STOP_TERMS_RE = re.compile(
    "|".join(sorted((re.escape(t) for t in _STOP_TERMS), key=len, reverse=True))
)
_PARTICLE_RE = re.compile("[" + "".join(sorted(_PARTICLE_CHARS)) + "]")


def query_terms(query: str) -> List[str]:
    """
    抽取查询的有效检索词（中文二元组 + 英文/数字词）。

    为什么不依赖 jieba：它是可选依赖，未安装时需退化；
    而中文二元组对"关键词覆盖率"这种粗粒度判定已经足够，
    且完全确定性、可单测。
    """
    terms: List[str] = []
    seen = set()

    def _add(term: str) -> None:
        if term and len(term) >= 2 and term not in seen and term not in _STOP_TERMS:
            seen.add(term)
            terms.append(term)

    for run in _TERM_RE.findall(query or ""):
        if _ALNUM_RE.match(run):
            _add(run.lower())
            continue
        cleaned = _STOP_TERMS_RE.sub(" ", run)
        cleaned = _PARTICLE_RE.sub(" ", cleaned)
        for seg in cleaned.split():
            if len(seg) <= 2:
                _add(seg)
            else:
                for i in range(len(seg) - 1):
                    _add(seg[i : i + 2])
    return terms


def grade_evidence(
    query: str,
    hits: List[Dict[str, Any]],
    *,
    threshold: float = 0.5,
    inspect_top: int = 3,
) -> Dict[str, Any]:
    """
    判定检索证据是否足以回答问题。

    指标：查询有效词在 top-N 证据中的最高覆盖率。
    取"最高"而不是"平均"：一个问题可能只有一两个核心词出现在某一块里，
    那一块就足够作答；平均会被其余弱相关块拖低。
    """
    terms = query_terms(query)
    if not terms:
        return {
            "score": 0.0,
            "threshold": threshold,
            "passed": False,
            "terms": [],
            "matched_terms": [],
            "missing_terms": [],
            "reason": "无法从问题中抽取有效检索词",
        }
    if not hits:
        return {
            "score": 0.0,
            "threshold": threshold,
            "passed": False,
            "terms": terms,
            "matched_terms": [],
            "missing_terms": terms,
            "reason": "检索无命中",
        }

    best = 0.0
    best_matched: List[str] = []
    for h in hits[:inspect_top]:
        content = (h.get("content") or "").lower()
        matched = [t for t in terms if t in content]
        cov = len(matched) / len(terms)
        if cov > best:
            best = cov
            best_matched = matched

    missing = [t for t in terms if t not in best_matched]
    passed = best >= threshold
    reason = (
        f"查询词覆盖率 {best:.0%}（阈值 {threshold:.0%}）"
        if passed
        else f"查询词覆盖率仅 {best:.0%}（阈值 {threshold:.0%}），缺少：{'、'.join(missing[:6])}"
    )
    return {
        "score": round(best, 4),
        "threshold": threshold,
        "passed": passed,
        "terms": terms,
        "matched_terms": best_matched,
        "missing_terms": missing,
        "reason": reason,
    }


# ----------------------------------------------------------------------
# 证据格式化（与 src/answer.py 的输出格式保持一致）
# ----------------------------------------------------------------------
def _format_evidence(hits: List[Dict[str, Any]], max_chars: int = 6000) -> str:
    blocks: List[str] = []
    total = 0
    for i, h in enumerate(hits, 1):
        kinds: List[str] = []
        if h.get("has_table"):
            kinds.append("表格")
        if h.get("has_image"):
            kinds.append("图片")
        kind = "/".join(kinds) if kinds else "正文"
        header = h.get("breadcrumb") or h.get("chapter") or ""
        piece = f"[证据{i}][{kind}] {header}\n{h.get('content', '')}"
        if total + len(piece) > max_chars:
            break
        blocks.append(piece)
        total += len(piece)
    return "\n\n".join(blocks)


def _stage(t0: float, status: str = "ok", **extra: Any) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "status": status,
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    info.update(extra)
    return info


# ----------------------------------------------------------------------
# 节点
# ----------------------------------------------------------------------
def node_prepare(state: QAState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    question = (state.get("question") or "").strip()
    if not question:
        msg = "问题不能为空"
        return {
            "failed": True,
            "error": msg,
            "stages": {"prepare": _stage(t0, "failed", error=msg)},
            "trace": [trace_entry("prepare", "failed", error=msg)],
        }
    try:
        cert, subj = resolve(state.get("certificate") or "", state.get("subject") or "")
    except ValueError as exc:
        msg = f"证书/科目解析失败：{exc}"
        return {
            "failed": True,
            "error": msg,
            "stages": {"prepare": _stage(t0, "failed", error=msg)},
            "trace": [trace_entry("prepare", "failed", error=msg)],
        }
    return {
        "certificate_id": cert.id,
        "subject_id": subj.id,
        "certificate_name": cert.name,
        "subject_name": subj.name,
        "failed": False,
        "error": "",
        "stages": {"prepare": _stage(t0, "ok", certificate=cert.name, subject=subj.name)},
        "trace": [trace_entry("prepare", "ok", certificate=cert.id, subject=subj.id)],
    }


def node_retrieve(state: QAState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    queries = state.get("queries") or [state.get("question") or ""]
    query = queries[-1]
    try:
        retriever = _get_retriever(
            state["certificate_id"],
            state["subject_id"],
            bool(state.get("enable_vector")),
        )
        if not getattr(retriever, "chunks", None):
            msg = (
                f"{state.get('certificate_name', '')}/{state.get('subject_name', '')} "
                f"尚无教材分块，请先执行 build"
            )
            return {
                "hits": [],
                "failed": True,
                "error": msg,
                "stages": {"retrieve": _stage(t0, "failed", error=msg)},
                "trace": [trace_entry("retrieve", "failed", error=msg)],
            }
        results = retriever.search(
            query,
            top_k=int(state.get("top_k") or 6),
            chapter=state.get("chapter"),
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"检索异常：{exc}"
        return {
            "hits": [],
            "failed": True,
            "error": msg,
            "stages": {"retrieve": _stage(t0, "failed", error=str(exc))},
            "trace": [trace_entry("retrieve", "failed", error=str(exc))],
        }

    hits = [
        {
            "chunk_id": getattr(h, "chunk_id", ""),
            "content": h.content,
            "chapter": h.metadata.get("chapter"),
            "breadcrumb": h.metadata.get("breadcrumb"),
            "source": h.metadata.get("source"),
            "score": h.score,
            "keyword_score": getattr(h, "keyword_score", 0.0),
            "vector_score": getattr(h, "vector_score", 0.0),
            "has_table": bool(getattr(h, "has_table", False)),
            "has_image": bool(getattr(h, "has_image", False)),
            "needs_visual": bool(getattr(h, "needs_visual", False)),
        }
        for h in results
    ]
    return {
        "hits": hits,
        "failed": False,
        "stages": {"retrieve": _stage(t0, "ok", hits=len(hits), query=query[:60])},
        "trace": [trace_entry("retrieve", "ok", hits=len(hits))],
    }


def node_grade(state: QAState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    queries = state.get("queries") or [state.get("question") or ""]
    query = queries[-1]
    hits = state.get("hits") or []
    relevance = grade_evidence(query, hits)
    return {
        "evidence_ok": bool(relevance["passed"]),
        "relevance": relevance,
        "stages": {
            "grade": _stage(
                t0, "ok" if relevance["passed"] else "weak",
                score=relevance["score"], threshold=relevance["threshold"],
            )
        },
        "trace": [
            trace_entry(
                "grade", "ok" if relevance["passed"] else "weak",
                score=relevance["score"],
            )
        ],
    }


def node_rewrite(state: QAState) -> Dict[str, Any]:
    """证据不足时改写查询（仅在启用 LLM 时进入本节点）"""
    t0 = time.perf_counter()
    question = state.get("question") or ""
    queries = state.get("queries") or [question]
    rounds = int(state.get("rewrite_rounds") or 0)
    relevance = state.get("relevance") or {}
    llm = get_llm()

    prompt = (
        "你在为一个中文考证题库做检索查询改写。\n"
        f"原问题：{question}\n"
        f"上一次检索查询：{queries[-1]}\n"
        f"判定：{relevance.get('reason', '检索证据相关性不足')}\n\n"
        "请把原问题改写为一行更适合关键词检索的查询：\n"
        "- 只保留核心术语（学科名词、规范条目、数值条件）；\n"
        "- 去掉“如何/为什么/请解释/一下”等口语词；\n"
        "- 不要输出解释、引号或编号，只输出查询本身。"
    )
    new_query = ""
    try:
        out = llm.complete(prompt, temperature=0.0, max_tokens=60)
        new_query = (out or "").strip().splitlines()[0].strip() if (out or "").strip() else ""
    except Exception:  # noqa: BLE001
        new_query = ""

    if not new_query or new_query == queries[-1]:
        # 改写失败/无变化：标记证据仍不达标，直接进入生成节点走"无依据明说"兜底
        return {
            "rewrite_rounds": rounds + 1,
            "evidence_ok": False,
            "notes": {"rewrite": "查询改写无有效结果，将按现有证据作答"},
            "stages": {"rewrite": _stage(t0, "fallback", new_query="")},
            "trace": [trace_entry("rewrite", "fallback", round=rounds + 1)],
        }

    return {
        "queries": [new_query],
        "rewrite_rounds": rounds + 1,
        "stages": {"rewrite": _stage(t0, "ok", new_query=new_query[:60], round=rounds + 1)},
        "trace": [trace_entry("rewrite", "ok", round=rounds + 1)],
    }


def node_generate(state: QAState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    question = state.get("question") or ""
    hits = state.get("hits") or []
    use_llm = bool(state.get("use_llm"))
    strict = int(state.get("answer_retries") or 0) > 0

    needs_visual = question_needs_visual(question)
    has_visual = any(h.get("needs_visual") for h in hits)
    visual_note = ""
    if needs_visual and has_visual:
        visual_note = (
            "该问题涉及图表/表格，回答依据的是教材中的图表内容；"
            "涉及具体数值或图形判断时，请结合原图/原表核对。"
        )
    citations = [
        {
            "index": i,
            "chapter": h.get("chapter"),
            "breadcrumb": h.get("breadcrumb"),
            "source": h.get("source"),
            "score": h.get("score"),
            "type": "表格" if h.get("has_table") else ("图片" if h.get("has_image") else "正文"),
        }
        for i, h in enumerate(hits, 1)
    ]

    # ---- 无证据：绝不自由发挥 ----
    if not hits:
        msg = (
            "教材资料中未检索到与该问题相关的内容，无法给出有依据的回答。"
            "建议确认科目/证书是否正确，或先补充相应教材数据。"
        )
        return {
            "answer": msg,
            "citations": [],
            "grounded": False,
            "visual_note": "",
            "generated_by": "no-evidence",
            "stages": {"generate": _stage(t0, "ok", grounded=False, generated_by="no-evidence")},
            "trace": [trace_entry("generate", "ok", grounded=False, generated_by="no-evidence")],
        }

    # ---- 有命中但相关性不达标：不把弱相关片段当依据硬答 ----
    if state.get("evidence_ok") is False:
        relevance = state.get("relevance") or {}
        msg = (
            "检索到的教材内容与问题的相关性不足，无法给出有依据的回答。"
            f"（{relevance.get('reason', '证据相关性不达标')}）"
            "建议改用教材中的术语重新提问，或确认所选科目是否正确。"
        )
        return {
            "answer": msg,
            "citations": citations,
            "grounded": False,
            "visual_note": "",
            "generated_by": "low-relevance",
            "stages": {
                "generate": _stage(
                    t0, "ok", grounded=False, generated_by="low-relevance",
                    relevance=relevance.get("score"),
                )
            },
            "trace": [
                trace_entry("generate", "ok", grounded=False, generated_by="low-relevance")
            ],
        }

    if not use_llm:
        answer = _format_evidence(hits, max_chars=2500)
        return {
            "answer": answer,
            "citations": citations,
            "grounded": True,
            "visual_note": visual_note,
            "generated_by": "evidence-only",
            "stages": {"generate": _stage(t0, "ok", grounded=True, generated_by="evidence-only")},
            "trace": [trace_entry("generate", "ok", grounded=True, generated_by="evidence-only")],
        }

    llm = get_llm()
    evidence_text = _format_evidence(hits)
    prompt = answer_prompt(question, evidence_text)
    if strict:
        prompt += "\n\n补充要求：请直接基于上述证据给出简洁明确的回答，并标注所依据的证据编号。"
    answer = llm.complete(
        prompt,
        system=SYSTEM_ANSWER,
        temperature=0.0 if strict else 0.2,
        max_tokens=1200,
    )
    if answer and answer.strip():
        generated_by = "llm+retrieval"
        text = answer.strip()
    else:
        generated_by = "evidence-only(fallback)"
        text = _format_evidence(hits, max_chars=2500)

    return {
        "answer": text,
        "citations": citations,
        "grounded": True,
        "visual_note": visual_note,
        "generated_by": generated_by,
        "stages": {"generate": _stage(t0, "ok", grounded=True, generated_by=generated_by, strict=strict)},
        "trace": [trace_entry("generate", "ok", grounded=True, generated_by=generated_by)],
    }


def node_verify_answer(state: QAState) -> Dict[str, Any]:
    """回答校验：空回答/有依据却无引用 → 可重试时回退 generate"""
    t0 = time.perf_counter()
    answer = (state.get("answer") or "").strip()
    grounded = bool(state.get("grounded"))
    citations = state.get("citations") or []
    use_llm = bool(state.get("use_llm"))
    retries = int(state.get("answer_retries") or 0)

    checks = {
        "has_answer": len(answer) >= 10,
        "citations_present": bool(citations) if grounded else True,
        "grounded_consistent": (not grounded) or bool(state.get("hits")),
    }
    issues = [k for k, v in checks.items() if not v]
    ok = not issues
    # 仅在有依据、启用了 LLM 且回答过短/为空时重试一次
    retry = (not ok) and use_llm and grounded and retries < 1
    verification: Dict[str, Any] = {
        "ok": ok,
        "checks": checks,
        "issues": issues,
        "retry": retry,
    }

    update: Dict[str, Any] = {
        "verification": verification,
        "stages": {"verify": _stage(t0, "ok" if ok else "warn", ok=ok, retry=retry)},
        "trace": [trace_entry("verify", "ok" if ok else "warn", ok=ok, retry=retry)],
    }
    if retry:
        update["answer_retries"] = retries + 1
    return update


def node_finalize(state: QAState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    failed = bool(state.get("failed"))
    stages = dict(state.get("stages") or {})
    finalize_stage = _stage(t0, "failed" if failed else "ok")
    stages["finalize"] = finalize_stage

    hits = state.get("hits") or []
    result: Dict[str, Any] = {
        "question": state.get("question", ""),
        "certificate_id": state.get("certificate_id", ""),
        "subject_id": state.get("subject_id", ""),
        "certificate": state.get("certificate_name", ""),
        "subject": state.get("subject_name", ""),
        "answer": state.get("answer", ""),
        "grounded": bool(state.get("grounded")),
        "citations": state.get("citations") or [],
        "visual_note": state.get("visual_note", ""),
        "generated_by": state.get("generated_by", "error" if failed else ""),
        "evidence": [
            {
                "content": h.get("content", ""),
                "breadcrumb": h.get("breadcrumb"),
                "chapter": h.get("chapter"),
                "score": h.get("score"),
                "has_table": h.get("has_table"),
                "has_image": h.get("has_image"),
            }
            for h in hits
        ],
        "relevance": state.get("relevance") or {},
        "verification": state.get("verification") or {},
        "queries": state.get("queries") or [],
        "notes": state.get("notes") or {},
        "stages": stages,
        "trace": (state.get("trace") or []) + [trace_entry("finalize", "failed" if failed else "ok")],
        "engine": "langgraph",
    }
    if state.get("use_llm"):
        try:
            result["usage"] = get_llm().usage.as_dict()
        except Exception:  # noqa: BLE001
            result["usage"] = {}
    else:
        result["usage"] = {}
    if failed:
        result["error"] = state.get("error") or "未知错误"
        if not result["answer"]:
            result["answer"] = result["error"]

    return {
        "result": result,
        "stages": {"finalize": finalize_stage},
        "trace": [trace_entry("finalize", "failed" if failed else "ok")],
    }


# ----------------------------------------------------------------------
# 条件边
# ----------------------------------------------------------------------
def route_after_prepare(state: QAState) -> str:
    return "finalize" if state.get("failed") else "retrieve"


def route_after_retrieve(state: QAState) -> str:
    return "finalize" if state.get("failed") else "grade"


def route_after_grade(state: QAState) -> str:
    if state.get("evidence_ok"):
        return "generate"
    rounds = int(state.get("rewrite_rounds") or 0)
    max_rewrites = int(state.get("max_rewrites") or 0)
    if state.get("use_llm") and rounds < max_rewrites:
        return "rewrite"
    return "generate"


def route_after_verify(state: QAState) -> str:
    verification = state.get("verification") or {}
    return "generate" if verification.get("retry") else "finalize"


# ----------------------------------------------------------------------
# 构图
# ----------------------------------------------------------------------
def build_qa_graph(checkpointer: Any = None):
    """编译问答图；传入 checkpointer 后可按 thread_id 追溯每次问答的中间状态"""
    builder = StateGraph(QAState)

    builder.add_node("prepare", node_prepare)
    builder.add_node("retrieve", node_retrieve)
    builder.add_node("grade", node_grade)
    builder.add_node("rewrite", node_rewrite)
    builder.add_node("generate", node_generate)
    builder.add_node("verify", node_verify_answer)
    builder.add_node("finalize", node_finalize)

    builder.add_edge(START, "prepare")
    builder.add_conditional_edges(
        "prepare", route_after_prepare, {"retrieve": "retrieve", "finalize": "finalize"}
    )
    builder.add_conditional_edges(
        "retrieve", route_after_retrieve, {"grade": "grade", "finalize": "finalize"}
    )
    builder.add_conditional_edges(
        "grade", route_after_grade,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", "verify")
    builder.add_conditional_edges(
        "verify", route_after_verify, {"generate": "generate", "finalize": "finalize"}
    )
    builder.add_edge("finalize", END)

    if checkpointer is not None:
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()
