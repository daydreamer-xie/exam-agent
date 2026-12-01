# src/db/builder.py
"""
题库数据库构建：教材段落 + 历年真题 + 真题→段落归因

为什么要有这一层：
  原有 `chunks.json` 是**为检索服务**的（700 字一块、带重叠），
  块内混了多段，无法回答"这道题考的是教材哪一段"。
  预测若只能停在章节，颗粒度就太粗（一章几十页，等于没说）。

  本模块把教材**逐自然段**落库，再用段落级检索把每道真题归因到具体段落，
  于是「年份 × 段落」的热度矩阵成为可能，预测可以精确到段落原文。

幂等策略：按 (certificate_id, subject_id) 作用域整体重建，
不影响其他科目；重复执行结果一致。
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.certificates import Certificate, Subject, get_certificate  # noqa: E402
from src.db.schema import (  # noqa: E402
    connect,
    ensure_schema,
    reset_scope,
    table_counts,
)

_SUPPORTED = (".docx", ".doc", ".pdf", ".txt", ".md")

# 噪声段：教材里反复出现的导航/营销句，若入库会稀释段落热度
_NOISE_PATTERNS = (
    "看本章精讲课",
    "做本章自测题",
    "扫码",
    "关注微信公众号",
    "课程咨询",
    "网校",
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _is_noise(text: str) -> bool:
    """判断是否为导航/营销噪声段（仅在很短时判定，避免误伤正文）"""
    t = (text or "").strip()
    if len(t) > 60:
        return False
    return any(p in t for p in _NOISE_PATTERNS)


# ----------------------------------------------------------------------
# 基础写入
# ----------------------------------------------------------------------
def _upsert_document(
    conn,
    certificate_id: str,
    subject_id: str,
    kind: str,
    name: str,
    size: int = 0,
    mtime: float = 0.0,
) -> int:
    conn.execute(
        "INSERT INTO documents(certificate_id, subject_id, kind, name, size, mtime, built_at) "
        "VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(certificate_id, subject_id, kind, name) DO UPDATE SET "
        "size=excluded.size, mtime=excluded.mtime, built_at=excluded.built_at",
        (
            certificate_id,
            subject_id,
            kind,
            name,
            size,
            mtime,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    row = conn.execute(
        "SELECT id FROM documents WHERE certificate_id=? AND subject_id=? AND kind=? AND name=?",
        (certificate_id, subject_id, kind, name),
    ).fetchone()
    return int(row["id"])


def _upsert_chapter(
    conn,
    certificate_id: str,
    subject_id: str,
    chapter: str,
    section: str,
    subsection: str,
    seq: int,
) -> int:
    breadcrumb = " > ".join(p for p in (chapter, section, subsection) if p) or "正文"
    row = conn.execute(
        "SELECT id FROM chapters WHERE certificate_id=? AND subject_id=? AND breadcrumb=?",
        (certificate_id, subject_id, breadcrumb),
    ).fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO chapters(certificate_id, subject_id, chapter, section, subsection, "
        "breadcrumb, seq) VALUES(?,?,?,?,?,?,?)",
        (certificate_id, subject_id, chapter, section, subsection, breadcrumb, seq),
    )
    return int(cur.lastrowid)


def _insert_paragraph(
    conn,
    certificate_id: str,
    subject_id: str,
    document_id: int,
    chapter_id: int,
    chapter: str,
    section: str,
    subsection: str,
    kind: str,
    seq: int,
    sec_seq: int,
    text: str,
) -> Optional[int]:
    text = (text or "").strip()
    if not text:
        return None
    breadcrumb = " > ".join(p for p in (chapter, section, subsection) if p)
    cur = conn.execute(
        "INSERT INTO paragraphs(certificate_id, subject_id, document_id, chapter_id, "
        "chapter, section, subsection, breadcrumb, kind, seq, sec_seq, text, char_len, "
        "content_hash) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            certificate_id,
            subject_id,
            document_id,
            chapter_id,
            chapter,
            section,
            subsection,
            breadcrumb,
            kind,
            seq,
            sec_seq,
            text,
            len(text),
            _sha(text),
        ),
    )
    return int(cur.lastrowid)


# ----------------------------------------------------------------------
# 教材 → 段落
# ----------------------------------------------------------------------
def build_paragraphs(conn, certificate: Certificate, subject: Subject) -> Dict[str, int]:
    """把教材逐段落入库，返回统计信息"""
    raw_dir = Config.textbook_raw_dir(certificate.id, subject.id)
    if not raw_dir.exists():
        return {"documents": 0, "paragraphs": 0, "skipped_noise": 0}

    files = sorted(
        p
        for p in raw_dir.iterdir()
        if p.suffix.lower() in _SUPPORTED
        and not p.name.startswith("~$")
        and not p.stem.endswith("_index")
    )

    seq = 0
    doc_count = 0
    noise = 0

    for path in files:
        st = path.stat()
        document_id = _upsert_document(
            conn,
            certificate.id,
            subject.id,
            "textbook",
            path.name,
            size=st.st_size,
            mtime=st.st_mtime,
        )
        doc_count += 1
        before = seq

        if path.suffix.lower() == ".docx":
            from src.loaders.textbook_loader import iter_sections, load_index_titles

            index_titles: List[str] = []
            for cand in (
                path.with_name(f"{path.stem}_index.txt"),
                raw_dir / f"{path.stem}_index.txt",
            ):
                index_titles = load_index_titles(cand)
                if index_titles:
                    break

            chapter_seq = 0
            for sec in iter_sections(path, index_titles):
                chapter_seq += 1
                chapter_id = _upsert_chapter(
                    conn,
                    certificate.id,
                    subject.id,
                    sec.chapter,
                    sec.section,
                    sec.subsection,
                    chapter_seq,
                )
                for i, para in enumerate(sec.paragraphs):
                    kind = sec.kinds[i] if i < len(sec.kinds) else "text"
                    if _is_noise(para):
                        noise += 1
                        continue
                    pid = _insert_paragraph(
                        conn,
                        certificate.id,
                        subject.id,
                        document_id,
                        chapter_id,
                        sec.chapter,
                        sec.section,
                        sec.subsection,
                        kind,
                        seq,
                        i,
                        para,
                    )
                    if pid is not None:
                        seq += 1
        else:
            # 非 docx：先抽取文本（扫描件自动 OCR），再按 [表格]/[图片] 标记切段
            from src.loaders.doc_cleaner import split_text_blocks
            from src.loaders.universal_loader import load_document

            chapter = path.stem
            chapter_id = _upsert_chapter(
                conn, certificate.id, subject.id, chapter, "", "", 1
            )
            text = load_document(str(path), verbose=True)
            local = 0
            for kind, body in split_text_blocks(text):
                if kind in ("table", "image"):
                    pid = _insert_paragraph(
                        conn,
                        certificate.id,
                        subject.id,
                        document_id,
                        chapter_id,
                        chapter,
                        "",
                        "",
                        kind,
                        seq,
                        local,
                        body,
                    )
                    if pid is not None:
                        seq += 1
                        local += 1
                    continue
                for line in body.split("\n"):
                    line = line.strip()
                    if not line or _is_noise(line):
                        noise += 1
                        continue
                    pid = _insert_paragraph(
                        conn,
                        certificate.id,
                        subject.id,
                        document_id,
                        chapter_id,
                        chapter,
                        "",
                        "",
                        "text",
                        seq,
                        local,
                        line,
                    )
                    if pid is not None:
                        seq += 1
                        local += 1

        conn.execute(
            "UPDATE documents SET paragraph_count=? WHERE id=?",
            (seq - before, document_id),
        )

    conn.commit()
    return {"documents": doc_count, "paragraphs": seq, "skipped_noise": noise}


# ----------------------------------------------------------------------
# 真题
# ----------------------------------------------------------------------
def build_questions(conn, certificate: Certificate, subject: Subject) -> int:
    """把结构化真题入库（优先使用复核版）"""
    from src.agents.base import load_exam_questions

    questions = load_exam_questions(certificate.id, subject.id)
    if not questions:
        return 0

    count = 0
    for q in questions:
        year = int(q.get("year") or 0)
        qtype = q.get("type") or ""
        q_index = int(q.get("index") or 0)
        uid = f"{certificate.id}:{subject.id}:{year}:{qtype}:{q_index}"
        conn.execute(
            "INSERT INTO questions(uid, certificate_id, subject_id, year, qtype, q_index, "
            "content, options_json, answer, analysis, source) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(uid) DO UPDATE SET "
            "content=excluded.content, options_json=excluded.options_json, "
            "answer=excluded.answer, analysis=excluded.analysis, source=excluded.source",
            (
                uid,
                certificate.id,
                subject.id,
                year,
                qtype,
                q_index,
                (q.get("content") or "").strip(),
                json.dumps(q.get("options") or [], ensure_ascii=False),
                (q.get("answer") or "").strip(),
                (q.get("analysis") or "").strip(),
                q.get("source") or "",
            ),
        )
        count += 1

    st = Config.exam_questions_path(certificate.id, subject.id)
    size = st.stat().st_size if st.exists() else 0
    mtime = st.stat().st_mtime if st.exists() else 0.0
    doc_id = _upsert_document(
        conn, certificate.id, subject.id, "exam", st.name, size=size, mtime=mtime
    )
    conn.execute(
        "UPDATE documents SET question_count=? WHERE id=?", (count, doc_id)
    )
    conn.commit()
    return count


# ----------------------------------------------------------------------
# 真题 → 段落 归因
# ----------------------------------------------------------------------
def _build_query(q) -> str:
    """
    构造检索查询。

    题干是主体，但只靠题干常常命中不到考点原文（真题表述与教材措辞差异大），
    因此并入：选项文本、正确答案文本、解析前段——这三者对定位帮助最大。
    """
    parts = [q["content"] or ""]
    try:
        opts = json.loads(q["options_json"] or "[]")
    except json.JSONDecodeError:
        opts = []
    if opts:
        parts.append(" ".join(o.get("text", "") for o in opts))
        ans = (q["answer"] or "").upper()
        if ans:
            parts.append(
                " ".join(o.get("text", "") for o in opts if o.get("label", "") in ans)
            )
    if q["analysis"]:
        parts.append(q["analysis"][:120])
    return " ".join(p for p in parts if p)[:700]


def _rerank(
    hits: List[Tuple[str, float]],
    q,
    para_by_id: Dict[int, Any],
) -> List[Tuple[int, float, str]]:
    """
    在 BM25 分数上做业务重排：
      - 答案文本出现在段落中 → 强信号（说明该段就是答案出处）；
      - 段落所属小节名出现在题干中 → 中等信号（章节级线索）。
    返回 [(paragraph_id, score, match_type)]，按分数降序。
    """
    try:
        opts = json.loads(q["options_json"] or "[]")
    except json.JSONDecodeError:
        opts = []
    ans = (q["answer"] or "").upper()
    ans_text = "".join(o.get("text", "") for o in opts if o.get("label", "") in ans)
    stem = q["content"] or ""

    out: List[Tuple[int, float, str]] = []
    for pid_str, score in hits:
        try:
            pid = int(pid_str)
        except (TypeError, ValueError):
            continue
        p = para_by_id.get(pid)
        if p is None:
            continue
        s = float(score)
        match = "bm25"

        # 小标题/引导句降权："双代号网络计划中关键工作及关键线路的确定"
        # 这类段落只是小节名，不含可作答的知识（无句末标点、无数字），
        # 若不降权会被排到第一，导致预测只能复述标题而非具体考点。
        text = p["text"] or ""
        # 图题/图注："图4.3-29 双代号网络计划标号法计算结果"
        # 它含编号数字，不会被上面的规则捕获，但几乎没有可作答内容。
        caption = bool(re.match(r"^\s*[图表]\s*\d+[.\-－—]", text))
        short_heading = (
            len(text) < 45
            and not re.search(r"[。！？]", text)
            and not re.search(r"\d", text)
        )
        if caption or short_heading:
            s *= 0.4 if caption else 0.45
            match = "caption_downweighted" if caption else "heading_downweighted"

        if ans_text and len(ans_text) >= 4 and ans_text in text:
            s *= 1.6
            match = "answer"
        elif p["section"] and len(p["section"]) >= 4 and p["section"] in stem:
            s *= 1.3
            match = "title"
        out.append((pid, s, match))
    out.sort(key=lambda x: -x[1])
    return out


def attribute_questions(
    conn,
    certificate: Certificate,
    subject: Subject,
    top_k: int = 3,
    candidates: int = 25,
    min_score: float = 0.0,
) -> Dict[str, int]:
    """
    把每道真题归因到最可能的教材段落。

    用段落级 BM25 召回候选，再用「答案文本命中 / 小节名命中」重排，
    取前 top_k 段落写入 question_paragraphs，并回填题目所属章节。
    """
    from src.loaders.rag.retriever import BM25Index

    rows = conn.execute(
        "SELECT id, text, chapter, section, breadcrumb FROM paragraphs "
        "WHERE certificate_id=? AND subject_id=? ORDER BY seq",
        (certificate.id, subject.id),
    ).fetchall()
    if not rows:
        return {"mapped": 0, "unmapped": 0, "paragraphs": 0}

    para_by_id = {int(r["id"]): r for r in rows}
    bm = BM25Index()
    for r in rows:
        bm.add(str(r["id"]), r["text"], title_text=r["breadcrumb"] or "")
    bm.finalize()

    questions = conn.execute(
        "SELECT id, content, options_json, answer, analysis FROM questions "
        "WHERE certificate_id=? AND subject_id=? ORDER BY year, q_index",
        (certificate.id, subject.id),
    ).fetchall()

    conn.execute(
        "DELETE FROM question_paragraphs WHERE question_id IN "
        "(SELECT id FROM questions WHERE certificate_id=? AND subject_id=?)",
        (certificate.id, subject.id),
    )

    mapped = 0
    unmapped = 0
    for q in questions:
        query = _build_query(q)
        if not query.strip():
            unmapped += 1
            continue
        hits = bm.search(query, top_k=candidates)
        ranked = _rerank(hits, q, para_by_id)
        picked = [(pid, s, m) for pid, s, m in ranked[:top_k] if s > min_score]
        if not picked:
            unmapped += 1
            continue

        for rank, (pid, score, match) in enumerate(picked, 1):
            snippet = (para_by_id[pid]["text"] or "")[:120]
            conn.execute(
                "INSERT OR REPLACE INTO question_paragraphs"
                "(question_id, paragraph_id, rank, score, match_type, snippet) "
                "VALUES(?,?,?,?,?,?)",
                (q["id"], pid, rank, round(float(score), 4), match, snippet),
            )
        best = para_by_id[picked[0][0]]
        conn.execute(
            "UPDATE questions SET chapter=?, section=?, mapped=1 WHERE id=?",
            (best["chapter"] or "", best["section"] or "", q["id"]),
        )
        mapped += 1

    conn.commit()
    return {"mapped": mapped, "unmapped": unmapped, "paragraphs": len(rows)}


# ----------------------------------------------------------------------
# 对外入口
# ----------------------------------------------------------------------
def build_database(
    certificate_id: str,
    subject_id: Optional[str] = None,
    rebuild: bool = True,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """构建指定证书（可指定科目）的题库数据库"""
    cert = get_certificate(certificate_id)
    subjects = [cert.get_subject(subject_id)] if subject_id else list(cert.subjects)
    subjects = [s for s in subjects if s is not None]

    conn = connect()
    ensure_schema(conn)

    results: List[Dict[str, Any]] = []
    for subj in subjects:
        tb_dir = Config.textbook_raw_dir(cert.id, subj.id)
        ex_dir = Config.exam_raw_dir(cert.id, subj.id)
        if not tb_dir.exists() and not ex_dir.exists():
            continue

        print("\n" + "=" * 74)
        print(f"🗄️  建库 {cert.name} / {subj.name}")
        print("=" * 74)

        if rebuild:
            reset_scope(conn, cert.id, subj.id)

        p_stat = build_paragraphs(conn, cert, subj)
        print(
            f"  📖 教材段落：{p_stat['paragraphs']} 段"
            f"（{p_stat['documents']} 个文件，过滤噪声 {p_stat['skipped_noise']} 段）"
        )

        q_count = build_questions(conn, cert, subj)
        print(f"  📝 真题入库：{q_count} 道")

        a_stat = attribute_questions(conn, cert, subj, top_k=top_k)
        rate = a_stat["mapped"] / q_count if q_count else 0.0
        print(
            f"  🔗 段落归因：{a_stat['mapped']} 道已定位"
            f"（{rate:.1%}），未定位 {a_stat['unmapped']} 道"
        )

        results.append(
            {
                "certificate_id": cert.id,
                "subject_id": subj.id,
                "subject": subj.name,
                "paragraphs": p_stat["paragraphs"],
                "questions": q_count,
                "mapped": a_stat["mapped"],
                "mapping_rate": round(rate, 4),
            }
        )

    print("\n" + "-" * 74)
    print("📊 数据库总览：", table_counts(conn))
    conn.close()
    return results


def database_stats() -> List[Dict[str, Any]]:
    """按证书/科目汇总数据库内容"""
    conn = connect(readonly=True)
    try:
        rows = conn.execute(
            """
            SELECT certificate_id, subject_id,
                   COUNT(*) AS paragraphs,
                   SUM(CASE WHEN kind='table' THEN 1 ELSE 0 END) AS tables,
                   SUM(CASE WHEN kind='image' THEN 1 ELSE 0 END) AS images,
                   SUM(char_len) AS chars
            FROM paragraphs GROUP BY certificate_id, subject_id
            ORDER BY certificate_id, subject_id
            """
        ).fetchall()
        out = []
        for r in rows:
            q = conn.execute(
                "SELECT COUNT(*) c, SUM(mapped) m FROM questions "
                "WHERE certificate_id=? AND subject_id=?",
                (r["certificate_id"], r["subject_id"]),
            ).fetchone()
            out.append(
                {
                    "certificate_id": r["certificate_id"],
                    "subject_id": r["subject_id"],
                    "paragraphs": r["paragraphs"],
                    "tables": r["tables"] or 0,
                    "images": r["images"] or 0,
                    "chars": r["chars"] or 0,
                    "questions": q["c"] or 0,
                    "mapped": q["m"] or 0,
                }
            )
        return out
    finally:
        conn.close()
