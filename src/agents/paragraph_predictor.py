# src/agents/paragraph_predictor.py
"""
段落级考点预测

与章节级预测（predictor.py）的区别：
  章节级只能说"第3章重要"，一章几十页，对考生几乎没有指导价值；
  本模块把预测下沉到**教材具体段落**，输出：
    - 段落原文（quote）
    - 该段落历年命中的真题（年份/题号/答案）
    - 由该段可派生的具体知识点（knowledge_points）

预测链路（全程可溯源）：
  1. 从题库统计「段落 × 年份」命中矩阵（question_paragraphs 归因结果）；
  2. 先按小节聚合确认高频命题区，再下沉到该区内的高频段落，
     避免单段落样本过少被噪声主导；
  3. 取段落原文 + 命中真题交给大模型，要求只在这些段落内产出考点；
  4. 大模型用 ref（P1/P2…）引用段落，回填真实 paragraph_id，
     **模型无法编造不存在的段落**；
  5. 无 LLM 时退回统计基线（含数字型关键事实抽取），链路依然可用。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.certificates import Certificate, Subject  # noqa: E402
from src.db import repository as repo  # noqa: E402
from src.db.schema import connect  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.prompts import SYSTEM_PREDICT, paragraph_predict_prompt  # noqa: E402

_QUOTE_MAX = 260
_FACT_RE = re.compile(r"\d")


def _cert_name(certificate_id: str) -> str:
    try:
        from src.certificates import get_certificate

        return get_certificate(certificate_id).name
    except Exception:  # noqa: BLE001
        return certificate_id


def _answer_text(options_json: str, answer: str) -> List[str]:
    """取正确答案对应的选项文本（定位原文句子的最强线索）"""
    try:
        opts = json.loads(options_json or "[]")
    except json.JSONDecodeError:
        return []
    ans = (answer or "").upper()
    return [o.get("text", "") for o in opts if o.get("label", "") in ans and len(o.get("text", "")) >= 4]


def extract_quote(text: str, hit_questions: List[Dict[str, Any]], max_len: int = _QUOTE_MAX) -> str:
    """
    抽取最能代表该段考点的原文片段。

    优先定位"包含真题答案原文"的句子（说明这句就是命题落点），
    其次取段首。截断时保留完整句子边界，避免半句歧义。
    """
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) <= max_len:
        return text

    sentences = [s for s in re.split(r"(?<=[。；！？])", text) if s.strip()]
    keys: List[str] = []
    for q in hit_questions:
        keys.extend(_answer_text(q.get("options_json", ""), q.get("answer", "")))

    for key in keys:
        for idx, sent in enumerate(sentences):
            if key in sent:
                picked = "".join(sentences[idx : idx + 2])
                return picked[:max_len] + ("…" if len(picked) > max_len else "")

    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) > max_len:
            break
        buf += sent
    return (buf or text[:max_len]) + "…"


def extract_key_facts(text: str, limit: int = 4) -> List[str]:
    """
    从段落中抽取"含数字/比例"的短句。

    建造师/造价类考试大量考查具体数值与条件，这些句子往往就是直接考点；
    无大模型时用它充当 knowledge_points 的近似。
    """
    facts: List[str] = []
    for sent in re.split(r"(?<=[。；])", text or ""):
        s = sent.strip()
        if not (8 <= len(s) <= 60):
            continue
        if _FACT_RE.search(s):
            facts.append(s)
        if len(facts) >= limit:
            break
    return facts


class ParagraphPredictor:
    """段落级考点预测 Agent"""

    def __init__(self, use_llm: bool = True, db_path: Optional[str] = None):
        self.use_llm = use_llm
        self.db_path = db_path
        self.llm = get_llm() if use_llm else None

    # ------------------------------------------------------------------
    # 候选段落
    # ------------------------------------------------------------------
    def _candidates(
        self,
        conn,
        certificate_id: str,
        subject_id: str,
        window: int,
        max_sections: int = 8,
        per_section: int = 3,
        limit: int = 18,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        选取候选段落：先按小节锁定高频命题区，再取区内高频段落。

        直接在段落层面排序会出问题：某段命中 1 次就可能是偶然，
        而"该小节近三年累计 12 次、其中 3 段各命中 3~5 次"才是稳定热点。
        """
        stats = repo.paragraph_stats(conn, certificate_id, subject_id, window=window)
        if not stats:
            return [], []

        rollup = repo.section_rollup(stats)
        by_id = {s["paragraph_id"]: s for s in stats}

        picked: List[Dict[str, Any]] = []
        seen: set = set()
        for sec in rollup[:max_sections]:
            ordered = sorted(
                sec["paragraph_ids"],
                key=lambda pid: (
                    -by_id[pid]["recent"],
                    -by_id[pid]["total"],
                    by_id[pid]["seq"],
                ),
            )
            for pid in ordered[:per_section]:
                if pid in seen:
                    continue
                seen.add(pid)
                picked.append(by_id[pid])

        picked.sort(key=lambda x: (-x["recent"], -x["total"], x["seq"]))
        return picked[:limit], rollup

    def _enrich(
        self, conn, picked: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """为候选段落补齐原文引用、命中真题、可读定位"""
        for i, item in enumerate(picked, 1):
            hit_qs = repo.questions_of(conn, item["paragraph_id"], limit=6)
            item["ref"] = f"P{i}"
            item["hit_questions"] = [
                {
                    "year": q.get("year"),
                    "index": q.get("q_index"),
                    "type": q.get("qtype"),
                    "content": (q.get("content") or "")[:120],
                    "answer": q.get("answer") or "",
                    "match": q.get("match_type") or "",
                }
                for q in hit_qs
            ]
            item["quote"] = extract_quote(item["text"], hit_qs)
            item["key_facts"] = extract_key_facts(item["text"])
            sec_no = int(item.get("sec_seq") or 0) + 1
            item["para_ref"] = f"{item['breadcrumb']}｜第{sec_no}段"
        return picked

    # ------------------------------------------------------------------
    # 统计基线
    # ------------------------------------------------------------------
    def _baseline(
        self, picked: List[Dict[str, Any]], target_year: int
    ) -> List[Dict[str, Any]]:
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in picked:
            yearly = item.get("yearly") or {}
            years = sorted(yearly)
            trend = "持平"
            bonus = 0.0
            if len(years) >= 2:
                last = yearly[years[-1]]
                prev_avg = sum(yearly[y] for y in years[:-1]) / max(len(years) - 1, 1)
                if last > prev_avg:
                    trend, bonus = "上升", 0.6
                elif last < prev_avg:
                    trend, bonus = "下降", -0.4

            score = item["recent"] * 2.0 + item["total"] * 0.5 + bonus
            first_sent = re.split(r"(?<=[。；])", item["quote"] or item["text"])[0]
            scored.append(
                (
                    score,
                    {
                        "chapter": item["chapter"],
                        "section": item["section"],
                        "subsection": item["subsection"],
                        "breadcrumb": item["breadcrumb"],
                        "paragraph_id": item["paragraph_id"],
                        "para_ref": item["para_ref"],
                        "quote": item["quote"],
                        "topic": (first_sent or item["text"])[:40].strip(),
                        "knowledge_points": item["key_facts"][:3],
                        "hit_questions": item["hit_questions"],
                        "recent_questions": item["recent"],
                        "total_questions": item["total"],
                        "yearly": yearly,
                        "trend": trend,
                        "reason": (
                            f"该段近三年命中 {item['recent']} 次、累计 {item['total']} 次，"
                            f"趋势{trend}；统计基线未使用大模型推理。"
                        ),
                    },
                )
            )

        scored.sort(key=lambda x: -x[0])
        out: List[Dict[str, Any]] = []
        for rank, (score, item) in enumerate(scored, 1):
            item["rank"] = rank
            item["probability"] = "高" if rank <= 5 else ("中" if rank <= 10 else "低")
            item["confidence_score"] = round(
                min(0.92, 0.30 + 0.12 * item["recent_questions"] + 0.04 * item["total_questions"]),
                4,
            )
            item["generated_by"] = "statistics"
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # 大模型预测
    # ------------------------------------------------------------------
    def _build_blocks(self, picked: List[Dict[str, Any]]) -> str:
        lines: List[str] = []
        for item in picked:
            yearly = item.get("yearly") or {}
            year_txt = "，".join(f"{y}年{n}次" for y, n in sorted(yearly.items())) or "无"
            lines.append(
                f"◆ {item['ref']}｜{item['breadcrumb'] or item['chapter']}"
                f"｜近三年命中 {item['recent']} 次（{year_txt}）"
            )
            lines.append(f"【教材原文】{item['quote']}")
            if item["hit_questions"]:
                lines.append("【历年真题】")
                for q in item["hit_questions"][:4]:
                    lines.append(
                        f"  - {q['year']}年{q['type']}第{q['index']}题："
                        f"{q['content']}（答案 {q['answer'] or '—'}）"
                    )
            lines.append("")
        return "\n".join(lines)

    def _llm_predict(
        self,
        picked: List[Dict[str, Any]],
        target_year: int,
        subject_name: str,
        certificate_id: str,
        years: List[int],
        total_questions: int,
    ) -> Optional[Dict[str, Any]]:
        blocks = self._build_blocks(picked)
        prompt = paragraph_predict_prompt(
            cert_name=_cert_name(certificate_id),
            target_year=target_year,
            subject=subject_name,
            years=years,
            total_questions=total_questions,
            paragraph_blocks=blocks,
            n=len(picked),
        )
        parsed = self.llm.complete_json(
            prompt,
            system=SYSTEM_PREDICT,
            temperature=0.25,
            max_tokens=3200,
        )
        return parsed if isinstance(parsed, dict) else None

    def _merge_llm(
        self,
        baseline: List[Dict[str, Any]],
        picked: List[Dict[str, Any]],
        llm_result: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        合并大模型输出与段落事实。

        ref → 真实段落的映射在这里完成：模型只能引用 P1..Pn，
        引用不存在的编号一律丢弃，从根本上杜绝"编造教材段落"。
        """
        ref_map = {item["ref"]: item for item in picked}
        by_pid = {b["paragraph_id"]: b for b in baseline}

        merged: Dict[int, Dict[str, Any]] = {}
        for pred in llm_result.get("predictions") or []:
            ref = str(pred.get("ref") or "").strip().upper()
            src = ref_map.get(ref)
            if src is None:
                continue
            base = dict(by_pid.get(src["paragraph_id"], {}))
            if not base:
                continue
            base["topic"] = (pred.get("topic") or base.get("topic") or "").strip()
            kps = pred.get("knowledge_points") or []
            if isinstance(kps, list) and kps:
                base["knowledge_points"] = [str(k) for k in kps][:5]
            if pred.get("probability") in ("高", "中", "低"):
                base["probability"] = pred["probability"]
            if pred.get("reason"):
                base["reason"] = str(pred["reason"])[:300]
            try:
                base["confidence_score"] = round(
                    float(pred.get("confidence_score") or base["confidence_score"]), 4
                )
            except (TypeError, ValueError):
                pass
            base["generated_by"] = "llm+statistics"

            pid = base["paragraph_id"]
            if pid in merged:
                # 同一段落被重复提及：合并知识点，避免重复条目
                exist = merged[pid]
                for k in base["knowledge_points"]:
                    if k not in exist["knowledge_points"]:
                        exist["knowledge_points"].append(k)
            else:
                merged[pid] = base

        if not merged:
            return []

        out = sorted(
            merged.values(),
            key=lambda x: (
                {"高": 0, "中": 1, "低": 2}.get(x.get("probability", "中"), 1),
                -float(x.get("confidence_score") or 0),
                -int(x.get("recent_questions") or 0),
            ),
        )
        for rank, item in enumerate(out, 1):
            item["rank"] = rank
        return out

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def predict(
        self,
        certificate: Certificate,
        subject: Subject,
        target_year: Optional[int] = None,
        window: int = 3,
        top_n: int = 18,
    ) -> Dict[str, Any]:
        print(f"\n🎯 段落级考点预测：{certificate.name} / {subject.name}")
        print("=" * 66)

        conn = connect(self.db_path, readonly=True)
        try:
            summary = repo.scope_summary(conn, certificate.id, subject.id)
            if not summary["paragraphs"]:
                msg = (
                    f"题库中无 {certificate.name}/{subject.name} 的段落数据，请先执行："
                    f"python -m src.cli db build --cert {certificate.id} --subject {subject.id}"
                )
                print(f"❌ {msg}")
                return {"error": msg, "certificate_id": certificate.id, "subject_id": subject.id}

            picked, rollup = self._candidates(
                conn, certificate.id, subject.id, window=window, limit=top_n
            )
            if not picked:
                msg = (
                    f"{certificate.name}/{subject.name} 的真题尚未归因到任何段落"
                    f"（已入库 {summary['questions']} 道，已定位 {summary['mapped']} 道），"
                    f"请检查教材与真题是否属于同一科目。"
                )
                print(f"❌ {msg}")
                return {"error": msg, "certificate_id": certificate.id, "subject_id": subject.id}

            picked = self._enrich(conn, picked)
        finally:
            conn.close()

        target_year = target_year or ((max(summary["years"]) + 1) if summary["years"] else 0)
        print(f"📚 教材段落 {summary['paragraphs']} 段｜真题 {summary['questions']} 道"
              f"（已归因 {summary['mapped']} 道）")
        print(f"   高频命题小节 {len(rollup)} 个 → 候选段落 {len(picked)} 个")
        print(f"   目标年份：{target_year}")

        baseline = self._baseline(picked, target_year)
        result: Dict[str, Any] = {
            "certificate_id": certificate.id,
            "subject_id": subject.id,
            "certificate": certificate.name,
            "subject": subject.name,
            "target_year": target_year,
            "granularity": "paragraph",
            "based_on_years": summary["years"],
            "scope_summary": summary,
            "section_hotspots": [
                {
                    "breadcrumb": r["breadcrumb"],
                    "recent": r["recent"],
                    "total": r["total"],
                    "paragraph_count": r["paragraph_count"],
                }
                for r in rollup[:10]
            ],
            "statistical_baseline": baseline,
            "predictions": baseline,
            "generated_by": "statistics",
        }

        if self.use_llm and self.llm is not None:
            llm_result = self._llm_predict(
                picked,
                target_year,
                subject.name,
                certificate.id,
                summary["years"],
                summary["questions"],
            )
            if isinstance(llm_result, dict):
                merged = self._merge_llm(baseline, picked, llm_result)
                if merged:
                    result["predictions"] = merged
                    result["reasoning"] = llm_result.get("reasoning", "")
                    result["study_tips"] = llm_result.get("study_tips", "")
                    result["generated_by"] = "llm+statistics"
                    print(f"✅ 已生成 {len(merged)} 条段落级考点（含教材原文与命中真题）")
                else:
                    result["llm_error"] = "大模型返回的段落引用均无效，已回退统计基线"
                    print("⚠️ 大模型输出未引用有效段落，回退统计基线")
            else:
                result["llm_error"] = "大模型未返回可解析结果，已回退统计基线"
                print("⚠️ 大模型输出无法解析，回退统计基线")

        result["usage"] = self.llm.usage.as_dict() if self.llm else {}
        return result

    # ------------------------------------------------------------------
    # 保存 / 展示
    # ------------------------------------------------------------------
    def save(self, result: Dict[str, Any], output_path: Optional[str] = None) -> Optional[str]:
        if "error" in result:
            return None
        cert_id = result.get("certificate_id", "")
        subj_id = result.get("subject_id", "")
        path = Path(output_path or Config.paragraph_prediction_path(cert_id, subj_id))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"💾 段落级预测已保存：{path}")
        return str(path)

    @staticmethod
    def print_predictions(result: Dict[str, Any], top_n: int = 10) -> None:
        preds = result.get("predictions") or []
        if not preds:
            print("（无预测结果）")
            return
        print("\n" + "=" * 74)
        print(f"📌 {result['subject']} 段落级考点预测（{result['target_year']} 年）")
        print("=" * 74)
        for p in preds[:top_n]:
            print(f"\n[{p['rank']}] {p['probability']}｜{p.get('topic', '')}")
            print(f"    定位：{p.get('para_ref', '')}")
            print(f"    原文：{p.get('quote', '')[:150]}")
            kps = p.get("knowledge_points") or []
            if kps:
                print("    可考要点：" + "；".join(k[:40] for k in kps[:3]))
            hits = p.get("hit_questions") or []
            if hits:
                years = sorted({str(h["year"]) for h in hits if h.get("year")})
                print(f"    历年命中：{len(hits)} 题（{','.join(years)}）")


if __name__ == "__main__":  # pragma: no cover
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    agent = ParagraphPredictor(use_llm=False)
    res = agent.predict(cert, subj)
    ParagraphPredictor.print_predictions(res, top_n=8)
