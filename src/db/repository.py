# src/db/repository.py
"""
题库查询层（面向段落级预测）

职责：把 SQL 细节收在这里，预测 Agent 只拿结构化结果。
核心能力：
  - paragraph_stats  每个段落的「年份 × 命中次数」分布（热度与趋势的来源）
  - paragraph_context 取某段落的前后文（预测展示与 LLM 输入都需要原文上下文）
  - questions_of     取命中某段落的真题（作为"这段考过什么"的证据）
  - section_rollup   按小节聚合（单段落样本太少时先看小节，再下沉到段落）
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.db.schema import connect  # noqa: E402


def available_years(conn, certificate_id: str, subject_id: str) -> List[int]:
    rows = conn.execute(
        "SELECT DISTINCT year FROM questions WHERE certificate_id=? AND subject_id=? "
        "AND year > 0 ORDER BY year",
        (certificate_id, subject_id),
    ).fetchall()
    return [int(r["year"]) for r in rows]


def paragraph_stats(
    conn,
    certificate_id: str,
    subject_id: str,
    window: int = 3,
    only_mapped: bool = True,
) -> List[Dict[str, Any]]:
    """
    返回每个段落的命中统计。

    recent 只统计最近 window 年（命题具有时效性，早年题权重应更低），
    total 为全量，便于识别"常青考点"与"新晋热点"。
    """
    years = available_years(conn, certificate_id, subject_id)
    recent_years = set(years[-window:]) if years else set()

    rows = conn.execute(
        """
        SELECT p.id, p.chapter, p.section, p.subsection, p.breadcrumb, p.kind,
               p.seq, p.sec_seq, p.text, p.char_len,
               q.year, COUNT(*) AS n
        FROM paragraphs p
        JOIN question_paragraphs qp ON qp.paragraph_id = p.id
        JOIN questions q ON q.id = qp.question_id
        WHERE p.certificate_id = ? AND p.subject_id = ?
        GROUP BY p.id, q.year
        """,
        (certificate_id, subject_id),
    ).fetchall()

    agg: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        pid = int(r["id"])
        item = agg.get(pid)
        if item is None:
            item = {
                "paragraph_id": pid,
                "chapter": r["chapter"] or "",
                "section": r["section"] or "",
                "subsection": r["subsection"] or "",
                "breadcrumb": r["breadcrumb"] or "",
                "kind": r["kind"] or "text",
                "seq": int(r["seq"] or 0),
                "sec_seq": int(r["sec_seq"] or 0),
                "text": r["text"] or "",
                "char_len": int(r["char_len"] or 0),
                "total": 0,
                "recent": 0,
                "yearly": {},
            }
            agg[pid] = item
        n = int(r["n"] or 0)
        year = int(r["year"] or 0)
        item["total"] += n
        item["yearly"][year] = item["yearly"].get(year, 0) + n
        if year in recent_years:
            item["recent"] += n

    out = list(agg.values())
    if only_mapped:
        out = [x for x in out if x["total"] > 0]
    out.sort(key=lambda x: (-x["recent"], -x["total"], x["seq"]))
    return out


def paragraph_context(
    conn,
    paragraph_id: int,
    before: int = 1,
    after: int = 1,
) -> Dict[str, Any]:
    """
    取某段落及其前后文。

    返回 {target, before:[...], after:[...]}。
    教材的论证常跨段（"如下表所示"在上段、表格在下段），
    只给单段会让 LLM 误判，因此默认带 1 段上下文。
    """
    target = conn.execute(
        "SELECT * FROM paragraphs WHERE id=?", (paragraph_id,)
    ).fetchone()
    if target is None:
        return {}

    scope = (target["certificate_id"], target["subject_id"])
    seq = int(target["seq"])

    prev_rows = conn.execute(
        "SELECT id, seq, kind, text FROM paragraphs "
        "WHERE certificate_id=? AND subject_id=? AND seq < ? ORDER BY seq DESC LIMIT ?",
        (*scope, seq, before),
    ).fetchall()
    next_rows = conn.execute(
        "SELECT id, seq, kind, text FROM paragraphs "
        "WHERE certificate_id=? AND subject_id=? AND seq > ? ORDER BY seq ASC LIMIT ?",
        (*scope, seq, after),
    ).fetchall()

    return {
        "target": dict(target),
        "before": [dict(r) for r in reversed(prev_rows)],
        "after": [dict(r) for r in next_rows],
    }


def questions_of(
    conn,
    paragraph_id: int,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """取命中该段落的真题（按年份倒序）"""
    rows = conn.execute(
        """
        SELECT q.id, q.uid, q.year, q.qtype, q.q_index, q.content, q.options_json,
               q.answer, q.analysis, qp.rank, qp.score, qp.match_type
        FROM question_paragraphs qp
        JOIN questions q ON q.id = qp.question_id
        WHERE qp.paragraph_id = ?
        ORDER BY q.year DESC, q.q_index ASC
        LIMIT ?
        """,
        (paragraph_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def section_rollup(stats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    按小节聚合段落热度。

    单段落命中 1 次的样本太稀疏，直接用段落排序会被噪声主导；
    先在小节层面确认"这块是高频命题区"，再下沉到该小节内的高频段落，
    兼顾稳定性与精细度。
    """
    buckets: Dict[str, Dict[str, Any]] = {}
    for s in stats:
        key = s["breadcrumb"] or s["section"] or s["chapter"]
        b = buckets.get(key)
        if b is None:
            b = {
                "breadcrumb": key,
                "chapter": s["chapter"],
                "section": s["section"],
                "recent": 0,
                "total": 0,
                "paragraph_ids": [],
                "yearly": Counter(),
            }
            buckets[key] = b
        b["recent"] += s["recent"]
        b["total"] += s["total"]
        b["paragraph_ids"].append(s["paragraph_id"])
        for y, n in s["yearly"].items():
            b["yearly"][y] += n

    out = []
    for b in buckets.values():
        b["yearly"] = dict(sorted(b["yearly"].items()))
        b["paragraph_count"] = len(b["paragraph_ids"])
        out.append(b)
    out.sort(key=lambda x: (-x["recent"], -x["total"]))
    return out


def fetch_paragraphs(conn, ids: List[int]) -> Dict[int, Dict[str, Any]]:
    """批量取段落（预测时避免 N+1 查询）"""
    if not ids:
        return {}
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT * FROM paragraphs WHERE id IN ({marks})", ids
    ).fetchall()
    return {int(r["id"]): dict(r) for r in rows}


def scope_summary(conn, certificate_id: str, subject_id: str) -> Dict[str, Any]:
    """某科目的库内概况（预测报告抬头用）"""
    p = conn.execute(
        "SELECT COUNT(*) c, SUM(char_len) s FROM paragraphs "
        "WHERE certificate_id=? AND subject_id=?",
        (certificate_id, subject_id),
    ).fetchone()
    q = conn.execute(
        "SELECT COUNT(*) c, SUM(mapped) m FROM questions "
        "WHERE certificate_id=? AND subject_id=?",
        (certificate_id, subject_id),
    ).fetchone()
    return {
        "paragraphs": p["c"] or 0,
        "chars": p["s"] or 0,
        "questions": q["c"] or 0,
        "mapped": q["m"] or 0,
        "years": available_years(conn, certificate_id, subject_id),
    }


def open_connection(certificate_id: Optional[str] = None):
    """便捷连接（只读）。参数保留以兼容调用方，库为单文件多证书。"""
    return connect(readonly=True)


__all__ = [
    "available_years",
    "paragraph_stats",
    "paragraph_context",
    "questions_of",
    "section_rollup",
    "fetch_paragraphs",
    "scope_summary",
    "open_connection",
]
