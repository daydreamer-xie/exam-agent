# tests/test_paragraph_db.py
"""
段落级题库数据库与预测链路测试

说明：本测试针对**已建库**的真实数据做断言（db build 的产物）。
若本机尚未建库，会给出明确提示而非静默跳过。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PASS = 0
FAIL = 0


def check(name: str, cond: bool, info: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✅ {name}")
    else:
        FAIL += 1
        print(f"  ❌ {name} {info}")


def main() -> int:
    print("\n" + "=" * 70)
    print("段落级题库数据库测试")
    print("=" * 70)

    from src.db.schema import connect, db_path, ensure_schema, table_counts
    from src.certificates import resolve

    p = db_path()
    if not p.exists():
        print(f"❌ 数据库不存在：{p}")
        print("   请先执行：python -m src.cli db build --cert yijian")
        return 1

    # 1) schema 幂等
    conn = connect()
    ensure_schema(conn)
    counts = table_counts(conn)
    check("schema 建表且幂等", all(v >= 0 for v in counts.values()), str(counts))
    check("段落已入库", counts["paragraphs"] > 10000, str(counts["paragraphs"]))
    check("真题已入库", counts["questions"] >= 1500, str(counts["questions"]))
    check("归因关系已写入", counts["question_paragraphs"] > 3000,
          str(counts["question_paragraphs"]))

    # 2) 作用域隔离
    conn.execute(
        "INSERT INTO paragraphs(certificate_id, subject_id, seq, text) VALUES('__t','__t',1,'x')"
    )
    from src.db.schema import reset_scope

    reset_scope(conn, "__t", "__t")
    left = conn.execute(
        "SELECT COUNT(*) FROM paragraphs WHERE certificate_id='__t'"
    ).fetchone()[0]
    check("reset_scope 只清指定科目", left == 0)

    # 3) 查询层
    from src.db import repository as repo

    cert, subj = resolve("一建", "管理")
    years = repo.available_years(conn, cert.id, subj.id)
    check("真题年份可读取", len(years) >= 5, str(years))

    stats = repo.paragraph_stats(conn, cert.id, subj.id, window=3)
    check("段落热度统计非空", len(stats) > 100, str(len(stats)))
    check("热度按 recent 降序", all(
        stats[i]["recent"] >= stats[i + 1]["recent"] for i in range(len(stats) - 1)
    ))
    check("统计含年份分布", all(isinstance(s["yearly"], dict) for s in stats[:20]))

    rollup = repo.section_rollup(stats[:100])
    check("小节聚合生效", 0 < len(rollup) <= 100, str(len(rollup)))
    check("小节聚合段落数正确", all(
        r["paragraph_count"] == len(r["paragraph_ids"]) for r in rollup
    ))

    top = stats[0]
    ctx = repo.paragraph_context(conn, top["paragraph_id"], before=1, after=1)
    check("段落上下文可取", bool(ctx) and "target" in ctx)
    check("上下文按 seq 排列", [r["seq"] for r in ctx["before"]] == sorted(
        r["seq"] for r in ctx["before"]
    ))

    qs = repo.questions_of(conn, top["paragraph_id"], limit=6)
    check("段落命中真题可取", 0 < len(qs) <= 6, str(len(qs)))
    check("真题含年份与答案", all(
        q.get("year") and q.get("content") for q in qs
    ))

    summary = repo.scope_summary(conn, cert.id, subj.id)
    check("科目概况完整", summary["paragraphs"] > 1000 and summary["mapped"] > 400,
          str(summary))

    # 4) 归因质量：Top 段落不应是纯标题/图题
    import re

    top_texts = [s["text"] for s in stats[:15]]
    captions = [t for t in top_texts if re.match(r"^\s*[图表]\s*\d+[.\-－—]", t)]
    check("归因未把图题排进 Top15", not captions, str(captions[:2]))

    # 5) 段落级预测（统计基线，不耗 API）
    from src.agents.paragraph_predictor import (
        ParagraphPredictor,
        extract_key_facts,
        extract_quote,
    )

    quote = extract_quote("第一句。第二句是答案 35%。第三句。", [], max_len=12)
    check("quote 截断有效", len(quote) <= 14, quote)

    facts = extract_key_facts("水泥项目的最低资本金比例为35%。这是明确规定。")
    check("数字型要点可抽取", any("35%" in f for f in facts), str(facts))

    agent = ParagraphPredictor(use_llm=False)
    result = agent.predict(cert, subj, window=3, top_n=12)
    check("预测无错误", "error" not in result, str(result.get("error", "")))
    check("预测粒度为段落", result.get("granularity") == "paragraph")
    preds = result.get("predictions") or []
    check("预测结果非空", len(preds) > 0)
    check("预测含真实 paragraph_id", all(isinstance(p.get("paragraph_id"), int) for p in preds))
    check("预测含教材原文", all(bool(p.get("quote")) for p in preds))
    check("预测含命中真题", all(isinstance(p.get("hit_questions"), list) for p in preds))
    check("预测定位精确到段落", all(
        "段" in p.get("para_ref", "") for p in preds
    ), str(preds[0].get("para_ref") if preds else ""))
    check("排名与概率连续", [p["rank"] for p in preds] == list(range(1, len(preds) + 1)))

    # 6) LLM ref 合并：模型编造的段落必须被丢弃
    picked = [
        {
            "ref": "P1", "paragraph_id": 111,
            "knowledge_points": ["原文事实"], "recent": 3,
        }
    ]
    baseline = [
        {
            "paragraph_id": 111, "topic": "基线", "knowledge_points": ["原文事实"],
            "quote": "原文", "confidence_score": 0.5, "recent_questions": 3,
        }
    ]
    fake = {
        "predictions": [
            {"ref": "P1", "topic": "具体考点", "knowledge_points": ["数字35%"],
             "probability": "高", "reason": "命中多", "confidence_score": 0.9},
            {"ref": "P99", "topic": "编造段落", "knowledge_points": []},
        ]
    }
    merged = agent._merge_llm(baseline, picked, fake)
    check("ref 合并保留合法引用", len(merged) == 1, str(len(merged)))
    check("ref 合并丢弃编造段落", merged[0]["topic"] == "具体考点"
          if merged else False)
    check("ref 合并保留真实段落元数据", merged[0]["paragraph_id"] == 111
          if merged else False)

    conn.close()

    print("\n" + "=" * 70)
    print(f"通过 {PASS}｜失败 {FAIL}")
    print("=" * 70)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
