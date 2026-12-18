# src/cli.py
"""
统一命令行入口

用法示例：
    # 1. 把旧版扁平数据迁移到「证书/科目」分层布局
    python -m src.cli migrate

    # 2. 构建某证书（可只建一个科目）的教材分块与真题结构化数据
    python -m src.cli build --cert 一建
    python -m src.cli build --cert 一建 --subject 管理

    # 3. 查看数据库分层与完备度
    python -m src.cli layout
    python -m src.cli status

    # 4. 检索教材（验证检索准确性）
    python -m src.cli retrieve --cert 一建 --subject 管理 -q "网络计划关键线路" -k 5

    # 5. 考点预测（--no-llm 只用统计基线，不产生 API 费用）
    python -m src.cli predict --cert 一建 --subject 管理
    python -m src.cli predict --cert 一建 --subject 管理 --no-llm --target-year 2026

    # 6. 水平测评（交互答题，也可 --auto 用模拟答案跑通流程）
    python -m src.cli evaluate --cert 一建 --subject 管理 -n 10
    python -m src.cli evaluate --cert 一建 --subject 管理 -n 10 --auto

    # 7. 学习计划
    python -m src.cli plan --cert 一建 --subject 管理 --daily-hours 3 --days 90

    # 8. 一键跑全流程（预测 -> 测评 -> 计划）
    python -m src.cli full --cert 一建 --subject 管理 --daily-hours 3 --days 90

    # 9. 列出已登记的证书类型
    python -m src.cli certs

    # 10. 启动 Web API 服务
    python -m src.cli serve --host 127.0.0.1 --port 8000

    # 11. LangGraph 编排层（状态图 / 检查点 / 人工介入）
    python -m src.cli graph --cert 一建 --subject 管理 --mode study --no-llm
    python -m src.cli graph --cert 一建 --subject 管理 --mode study --interactive
    python -m src.cli graph --cert 一建 --subject 管理 --mode qa -q "网络计划的关键线路如何确定？"
    python -m src.cli graph --mode state --thread-id <thread_id>

所有命令都支持 --cert/--subject 接受 id、全称或简称（如 yijian / 一建 / 一级建造师）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402
from src.agents.base import load_exam_questions, save_json  # noqa: E402
from src.certificates import (  # noqa: E402
    all_certificates,
    get_certificate,
    resolve,
)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cert", default=Config.DEFAULT_CERTIFICATE,
                   help="证书类型：id/全称/简称，如 yijian / 一建 / 一级建造师")
    p.add_argument("--subject", default=None,
                   help="科目：id/名称，如 management / 管理")


def _resolve(args) -> tuple:
    return resolve(args.cert, args.subject)


# ----------------------------------------------------------------------
# 命令实现
# ----------------------------------------------------------------------
def cmd_certs(args) -> int:
    print("\n" + "=" * 74)
    print("📋 已登记的证书类型")
    print("=" * 74)
    for cert in all_certificates():
        print(f"\n  {cert.id}（{cert.name}／{cert.short_name}）")
        print(f"    科目：{', '.join(f'{s.id}={s.name}' for s in cert.subjects)}")
        if cert.notes:
            print(f"    说明：{cert.notes}")
    return 0


def cmd_migrate(args) -> int:
    from src.library import migrate_legacy_layout

    migrate_legacy_layout(dry_run=args.dry_run, move=args.move)
    return 0


def cmd_build(args) -> int:
    from src.library import build_library, print_status

    results = build_library(args.cert, args.subject, force=args.force)
    if not results:
        print("⚠️ 没有可构建的数据。请先执行 python -m src.cli migrate，"
              "或把文件放入 data/<证书>/<科目>/raw/{textbook,exams}/")
        return 1
    print_status()

    if args.vector:
        from src.loaders.rag.vector_store import build_textbook_vector_store

        for st in results:
            if st.chunks:
                print(f"\n🧠 构建向量库：{st.certificate.id}/{st.subject.id}")
                build_textbook_vector_store(
                    st.certificate.id, st.subject.id, force_rebuild=args.force
                )
    return 0


def cmd_db(args) -> int:
    """题库数据库：build / stats"""
    from src.db.builder import build_database, database_stats

    if args.db_action == "stats":
        rows = database_stats()
        print("\n" + "=" * 96)
        print("🗄️  题库数据库统计")
        print("=" * 96)
        if not rows:
            print("  数据库为空。请先执行：python -m src.cli db build --cert 一建")
            return 0
        print(f"  {'证书/科目':<24}{'段落':>7}{'表格':>6}{'图片':>6}{'字数':>10}{'真题':>7}{'已归因':>8}")
        print("-" * 96)
        for r in rows:
            name = f"{r['certificate_id']}/{r['subject_id']}"
            rate = r["mapped"] / r["questions"] if r["questions"] else 0.0
            print(
                f"  {name:<24}{r['paragraphs']:>7}{r['tables']:>6}{r['images']:>6}"
                f"{r['chars']:>10}{r['questions']:>7}{r['mapped']:>8}  ({rate:.0%})"
            )
        print("=" * 96)
        return 0

    results = build_database(
        args.cert,
        args.subject,
        rebuild=not args.no_rebuild,
        top_k=args.top_k,
    )
    if not results:
        print("⚠️ 没有可建库的数据。请先执行 migrate 或放入 raw/{textbook,exams}/")
        return 1
    print("\n" + "=" * 96)
    print("📊 建库结果")
    print("=" * 96)
    for r in results:
        print(
            f"  {r['certificate_id']}/{r['subject_id']:<12} "
            f"段落 {r['paragraphs']:>5}｜真题 {r['questions']:>4}｜"
            f"归因 {r['mapped']:>4} ({r['mapping_rate']:.1%})"
        )
    print("=" * 96)
    return 0


def cmd_layout(args) -> int:
    from src.library import print_layout

    print_layout()
    return 0


def cmd_status(args) -> int:
    from src.library import print_status

    print_status()
    return 0


def cmd_retrieve(args) -> int:
    from src.loaders.rag.retriever import HybridRetriever

    cert, subj = _resolve(args)
    r = HybridRetriever(cert.id, subj.id, enable_vector=args.vector)
    if not r.chunks:
        print(f"❌ {cert.name}/{subj.name} 尚无教材分块，请先 build")
        return 1
    print(f"\n🔍 在 {cert.name}/{subj.name}（{len(r.chunks)} 块）中检索：{args.query}")
    hits = r.search(args.query, top_k=args.k, chapter=args.chapter)
    if not hits:
        print("   （无匹配结果）")
        return 0
    for i, h in enumerate(hits, 1):
        print(f"\n[{i}] rrf={h.score:.4f} kw={h.keyword_score:.3f} "
              f"vec={h.vector_score:.3f} 来源={h.source}")
        print(f"    章节：{h.metadata.get('breadcrumb') or h.metadata.get('chapter')}")
        print(f"    章节对齐：{h.metadata.get('chapter') is not None}")
        print(f"    内容：{h.content[:220]}...")
    return 0


def cmd_predict(args) -> int:
    cert, subj = _resolve(args)

    # 段落级是默认粒度：章节级太粗（一章几十页），对备考几乎无指导价值。
    # 保留 chapter 选项仅用于与旧结果对比。
    if getattr(args, "granularity", "paragraph") == "paragraph":
        from src.agents.paragraph_predictor import ParagraphPredictor

        agent = ParagraphPredictor(use_llm=not args.no_llm)
        result = agent.predict(
            cert,
            subj,
            target_year=args.target_year,
            window=args.window,
            top_n=args.top_n,
        )
        if "error" in result:
            return 1
        agent.save(result)
        ParagraphPredictor.print_predictions(result, top_n=10)
        if args.show_usage and result.get("usage"):
            print(f"\n  大模型用量：{result['usage']}")
        return 0

    from src.agents.predictor import PredictorAgent

    agent = PredictorAgent(use_llm=not args.no_llm)
    result = agent.predict(cert, subj, target_year=args.target_year)
    if "error" in result:
        return 1
    agent.save_prediction(result)

    print("\n" + "=" * 74)
    print(f"📋 {result['target_year']} 年考点预测（{result['generated_by']}）")
    print("=" * 74)
    for warning in result.get("data_warnings") or []:
        print(f"  ⚠️ {warning}")
    for p in result["predictions"][:10]:
        if isinstance(p, dict):
            print(f"  [{p.get('probability','?')}] {p.get('topic','')}"
                  f"  (章节：{p.get('chapter','')})")
            if p.get("reason"):
                print(f"       理由：{str(p['reason'])[:110]}")
            if p.get("evidence_quote"):
                print(f"       教材依据：{str(p['evidence_quote'])[:90]}")
    if result.get("priority"):
        print("\n  优先级：" + " > ".join(map(str, result["priority"][:8])))
    if args.show_usage:
        print(f"\n  大模型用量：{result.get('usage')}")
    return 0


def cmd_evaluate(args) -> int:
    from src.agents.evaluator import UserEvaluator

    cert, subj = _resolve(args)
    ev = UserEvaluator(cert, subj, seed=args.seed)
    test = ev.generate_test(args.num, strategy=args.strategy)
    if not test:
        return 1

    answers: List[Dict[str, Any]] = []
    if args.auto:
        # 模拟：一半用正确答案，一半故意答错，便于验证链路
        for i, q in enumerate(test):
            ua = q["answer"] if i % 2 == 0 else "X"
            answers.append({"question_uid": q["_uid"], "user_answer": ua})
        print(f"\n🤖 --auto 模式：模拟作答 {len(test)} 题（一半正确）")
    else:
        print(f"\n📝 请作答以下 {len(test)} 题（直接输入选项字母，如 A 或 ABC）\n")
        for i, q in enumerate(test, 1):
            print(f"{i}. [{q.get('year')}年 {q.get('type')}] {q.get('content','')}")
            for o in q.get("options", []):
                print(f"     {o['label']}. {o['text']}")
            ua = input("   你的答案: ").strip().upper()
            answers.append({"question_uid": q["_uid"], "user_answer": ua})

    result = ev.evaluate(answers)
    ev.save_result(result)

    print("\n" + "=" * 74)
    print(f"📊 测评结果：{result['score']} 分（{result['level']}）")
    print("=" * 74)
    print(f"  正确 {result['correct']}/{result['total_questions']}")
    if result["weak_points"]:
        print("  薄弱章节：")
        for w in result["weak_points"]:
            print(f"     {w['wrong']:2d} 题错  {w['chapter']}")
    if args.show_details:
        print("\n  逐题明细：")
        for d in result["details"]:
            mark = "✅" if d["is_correct"] else "❌"
            print(f"   {mark} {d.get('year')}年#{d.get('index')} "
                  f"你的={d['user_answer']} 正确={d['correct_answer']} "
                  f"章节={d.get('chapter')}")
    return 0


def cmd_plan(args) -> int:
    from src.agents.planner import StudyPlanner

    cert, subj = _resolve(args)
    prediction = None
    pred_path = Config.prediction_path(cert.id, subj.id)
    if pred_path.exists():
        with open(pred_path, "r", encoding="utf-8") as f:
            prediction = json.load(f)
        print(f"📖 已加载预测结果：{pred_path}")
    else:
        print(f"ℹ️ 未找到预测结果（{pred_path}），将只用测评结果制定计划")

    evaluation = None
    eval_path = Config.evaluation_path(cert.id, subj.id)
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            evaluation = json.load(f)
        print(f"📖 已加载测评结果：{eval_path}")
    else:
        print(f"ℹ️ 未找到测评结果（{eval_path}），将按用户画像制定计划")

    planner = StudyPlanner(use_llm=not args.no_llm)
    result = planner.create_plan(
        cert,
        subj,
        user_profile={"daily_hours": args.daily_hours, "days_to_exam": args.days},
        prediction=prediction,
        evaluation=evaluation,
    )
    planner.save_plan(result)

    print("\n" + "=" * 74)
    print(f"📚 学习计划（{result['generated_by']}）")
    print("=" * 74)
    print(f"  水平 {result['user_level']}｜每日 {result['daily_hours']}h"
          f"｜{result['days_to_exam']} 天｜共 {result['total_hours']:.0f}h")
    for ph in result["plan"].get("phases", []):
        print(f"\n  ◆ {ph.get('phase')}（{ph.get('days')} 天 / {ph.get('hours')}h）"
              f"：{ph.get('goal','')}")
        for t in (ph.get("tasks") or [])[:6]:
            extra = t.get("action") or ""
            print(f"      [{t.get('priority','中')}] "
                  f"{str(t.get('chapter'))[:34]} "
                  f"{t.get('minutes_per_day','?')} 分钟/天 {extra[:50]}")
    if result["plan"].get("notes"):
        print(f"\n  说明：{result['plan']['notes'][:200]}")
    return 0


def cmd_ask(args) -> int:
    """基于教材检索回答问题（可核验出处）"""
    from src.answer import AnswerAgent

    cert, subj = _resolve(args)
    agent = AnswerAgent(
        cert.id, subj.id, use_llm=not args.no_llm, enable_vector=args.vector
    )
    if not agent.retriever.chunks:
        print(f"❌ {cert.name}/{subj.name} 尚无教材分块，请先 build")
        return 1

    result = agent.answer(args.query, top_k=args.k)
    print("\n" + "=" * 74)
    print(f"❓ {args.query}")
    print("=" * 74)
    print(result["answer"])
    if result.get("visual_note"):
        print(f"\n📌 {result['visual_note']}")
    if result.get("citations"):
        print("\n📎 引用出处：")
        for c in result["citations"]:
            print(f"   [{c['index']}]（{c['type']}）{c.get('breadcrumb') or c.get('chapter')}"
                  f"　相关度 {c['score']:.4f}")
    print(f"\n生成方式：{result.get('generated_by')}")
    if args.show_usage and result.get("usage"):
        print(f"大模型用量：{result['usage']}")
    return 0


def cmd_probe(args) -> int:
    """入库前预检：探测文档结构/是否扫描件"""
    import json

    from src.loaders.universal_loader import probe_document

    targets: List[str] = list(args.files or [])
    if args.dir:
        d = Path(args.dir)
        if not d.is_dir():
            print(f"❌ 目录不存在：{d}")
            return 1
        from src.loaders.universal_loader import SUPPORTED_SUFFIXES

        targets += [
            str(p)
            for p in sorted(d.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        ]
    if not targets:
        print("❌ 请提供文件或 --dir 目录")
        return 1

    rows = []
    for t in targets:
        try:
            rows.append(probe_document(t))
        except Exception as exc:  # noqa: BLE001
            rows.append({"file": t, "error": str(exc)})

    print("\n" + "=" * 88)
    print("🔎 文档预检")
    print("=" * 88)
    for r in rows:
        if r.get("error"):
            print(f"  ❌ {r['file']}: {r['error']}")
            continue
        kind = r.get("kind", "?")
        if kind == "docx-structured":
            print(f"  📄 {r['file']}: 段落 {r.get('paragraphs', 0)}｜"
                  f"表格 {r.get('tables', 0)}｜图片 {r.get('images', 0)}｜"
                  f"{r.get('chars', 0)} 字符")
        elif kind == "pdf":
            flag = "⚠️ 扫描件" if r.get("is_scanned") else "✅ 有文本层"
            print(f"  📕 {r['file']}: {r.get('pages', 0)} 页｜"
                  f"每页均 {r.get('avg_chars_per_page', 0)} 字符｜{flag}")
            if r.get("is_scanned") and not r.get("ocr_available"):
                print(f"      OCR 不可用：{r.get('ocr_note')}")
        elif kind == "image":
            print(f"  🖼️ {r['file']}: 图片（OCR "
                  f"{'可用' if r.get('ocr_available') else '不可用'}）")
        else:
            print(f"  📝 {r['file']}: {r.get('text_chars', 0)} 字符")
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def cmd_serve(args) -> int:
    """启动 Web API 服务（uvicorn）"""
    try:
        import uvicorn
    except ImportError:
        print("❌ 未安装 uvicorn，请执行：pip install uvicorn")
        return 1

    from src.api.app import create_app
    from src.api.security import assert_safe_bind, auth_token

    host = args.host
    port = args.port

    # 安全守卫：监听非本机地址却无令牌时拒绝启动，避免大模型额度被任意消耗
    problem = assert_safe_bind(host)
    if problem:
        print(problem)
        return 2

    app = create_app()
    print("\n" + "=" * 74)
    print(f"🚀 启动 Web API：http://{host}:{port}")
    print(f"   接口文档：http://{host}:{port}/docs")
    print(f"   健康检查：http://{host}:{port}/api/health")
    print(f"   访问令牌：{'已启用（/api/* 需携带令牌）' if auth_token() else '未启用（仅限本机使用）'}")
    print("=" * 74)
    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


def cmd_full(args) -> int:
    """一键跑通：预测 -> 测评 -> 计划"""
    print("\n" + "#" * 74)
    print(f"# 全流程：{args.cert} / {args.subject}")
    print("#" * 74)

    print("\n>>> 步骤 1/3：考点预测")
    rc = cmd_predict(args)
    if rc != 0:
        print("⚠️ 预测未完成，继续尝试后续步骤")

    print("\n>>> 步骤 2/3：水平测评")
    rc = cmd_evaluate(args)
    if rc != 0:
        print("⚠️ 测评未完成，计划将按用户画像生成")

    print("\n>>> 步骤 3/3：学习计划")
    return cmd_plan(args)


def cmd_graph(args) -> int:
    """
    LangGraph 编排层入口：
      - study：学习闭环图（预测 → 测评 → 计划），支持 --interactive 人工作答
      - qa：问答图（检索 → 相关性判定 → 改写/生成 → 校验）
      - state / history：按 thread_id 查看检查点状态与执行历史
    """
    from src.graph import ExamGraphRunner

    mode = getattr(args, "graph_mode", "study") or "study"
    runner = ExamGraphRunner(
        checkpointer=getattr(args, "checkpointer", "auto") or "auto"
    )

    if mode in ("state", "history"):
        tid = args.thread_id
        if not tid:
            print("❌ state/history 模式需要 --thread-id")
            return 2
        kind = getattr(args, "kind", "study") or "study"
        if mode == "state":
            state = runner.get_state(tid, kind=kind)
            if state is None:
                print(f"❌ 未找到线程 {tid} 的检查点")
                return 1
            print(json.dumps(state, ensure_ascii=False, indent=2, default=str))
        else:
            print(
                json.dumps(
                    runner.history(tid, kind=kind, limit=args.limit),
                    ensure_ascii=False, indent=2, default=str,
                )
            )
        return 0

    if mode == "qa":
        if not args.query:
            print("❌ qa 模式需要 -q/--query")
            return 2
        result = runner.run_qa(
            args.cert,
            args.subject,
            args.query,
            top_k=args.top_k,
            use_llm=not args.no_llm,
            enable_vector=args.vector,
            chapter=args.chapter,
        )
        if result.get("status") == "failed":
            print(f"❌ {result.get('error')}")
            return 1
        print("\n" + "=" * 74)
        print(f"❓ {result['question']}")
        print("=" * 74)
        print(result["answer"])
        rel = result.get("relevance") or {}
        print(
            f"\n证据相关性：{rel.get('score', 0):.0%}"
            f"（{'达标' if rel.get('passed') else '不达标'}）"
        )
        if result.get("citations"):
            print("\n📎 引用出处：")
            for c in result["citations"]:
                print(
                    f"   [{c['index']}]（{c['type']}）"
                    f"{c.get('breadcrumb') or c.get('chapter')}　相关度 {c['score']:.4f}"
                )
        trace_txt = " → ".join(f"{t['node']}:{t['status']}" for t in result.get("trace", []))
        print(f"\n生成方式：{result.get('generated_by')}｜轨迹：{trace_txt}")
        print(f"线程：{result['thread_id']}")
        return 0

    # ---- study：学习闭环 ----
    result = runner.run_study(
        args.cert,
        args.subject,
        target_year=args.target_year,
        use_llm=not args.no_llm,
        user_profile={"daily_hours": args.daily_hours, "days_to_exam": args.days},
        auto_evaluate=True,
        run_review=args.run_review,
        interactive=args.interactive,
        eval_num=args.num,
        eval_seed=args.seed,
        thread_id=args.thread_id,
    )

    # 人工介入：图在测评节点挂起，收集答案后恢复
    while result.get("status") == "interrupted":
        payload = result.get("interrupt") or {}
        questions = payload.get("questions") or []
        print(f"\n📝 测评：请作答以下 {len(questions)} 题（输入选项字母，如 A 或 ABC）\n")
        answers: List[Dict[str, Any]] = []
        for i, q in enumerate(questions, 1):
            print(f"{i}. [{q.get('year')}年 {q.get('type')}] {q.get('content', '')}")
            for o in q.get("options", []):
                print(f"     {o['label']}. {o['text']}")
            ua = input("   你的答案: ").strip().upper()
            answers.append({"question_uid": q["question_uid"], "user_answer": ua})
        print(f"\n⏯️ 线程 {result['thread_id']} 已挂起，提交答案后恢复执行…")
        result = runner.resume(result["thread_id"], {"answers": answers})

    if result.get("status") == "failed":
        print(f"\n❌ {result.get('error')}")
        trace_txt = " → ".join(
            f"{t['node']}:{t['status']}" for t in result.get("trace", [])
        )
        print(f"   轨迹：{trace_txt}")
        return 1

    print("\n" + "=" * 74)
    print(f"🧭 LangGraph 学习闭环完成（thread {result['thread_id']}）")
    print("=" * 74)
    pred = result.get("predictions") or {}
    preds = pred.get("predictions") or []
    print(
        f"  考点预测：{len(preds)} 条（粒度 {pred.get('granularity') or '章节级'}，"
        f"方式 {pred.get('generated_by', '')}）"
    )
    ev = result.get("evaluation") or {}
    if ev:
        print(
            f"  水平测评：{ev.get('score')} 分（{ev.get('level')}，"
            f"作答方式 {ev.get('_answer_mode', '')}）"
        )
    else:
        print("  水平测评：未执行")
    plan = result.get("plan") or {}
    print(
        f"  学习计划：{plan.get('generated_by', '')}｜每日 {plan.get('daily_hours')}h"
        f"｜{plan.get('days_to_exam')} 天｜共 {plan.get('total_hours')}h"
    )
    for ph in (plan.get("plan") or {}).get("phases", []):
        print(
            f"    ◆ {ph.get('phase')}（{ph.get('days')} 天 / {ph.get('hours')}h）："
            f"{ph.get('goal', '')}"
        )
    quality = result.get("quality") or {}
    plan_stage = (result.get("stages") or {}).get("plan") or {}
    print(
        f"  质量门禁：{'✅ 通过' if quality.get('ok') else '⚠️ 未通过'}"
        f"（计划重试 {plan_stage.get('retries', 0)} 次）"
    )
    for k, v in (result.get("notes") or {}).items():
        print(f"  ℹ️ {k}: {str(v)[:120]}")
    trace_txt = " → ".join(
        f"{t['node']}:{t['status']}" for t in result.get("trace", [])
    )
    print(f"  执行轨迹：{trace_txt}")
    print(
        "  节点耗时(ms)："
        + json.dumps(
            {k: v.get("ms") for k, v in (result.get("stages") or {}).items()},
            ensure_ascii=False,
        )
    )
    return 0


# ----------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exam-agent",
        description="考证智能备考系统（多证书 / 教材约束预测 / 个性化计划）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # certs
    p = sub.add_parser("certs", help="列出已登记的证书类型")
    p.set_defaults(func=cmd_certs)

    # migrate
    p = sub.add_parser("migrate", help="把旧版扁平数据迁移到证书/科目分层布局")
    p.add_argument("--dry-run", action="store_true", help="只打印不落盘")
    p.add_argument("--move", action="store_true", help="移动而非复制（会清空旧目录）")
    p.set_defaults(func=cmd_migrate)

    # build
    p = sub.add_parser("build", help="构建教材分块与真题结构化数据")
    _add_common(p)
    p.add_argument("--force", action="store_true", help="强制重建")
    p.add_argument("--vector", action="store_true",
                   help="同时构建向量库（需本地 embedding 模型，较慢）")
    p.set_defaults(func=cmd_build)

    # db：教材段落 + 真题 + 归因 的 SQLite 数据库
    db_sub = sub.add_parser("db", help="题库数据库（教材段落 + 真题 + 段落归因）")
    db_cmd = db_sub.add_subparsers(dest="db_action", required=True)

    p_db_build = db_cmd.add_parser("build", help="从 raw 文档建库（幂等，按科目重建）")
    _add_common(p_db_build)
    p_db_build.add_argument("--top-k", type=int, default=3,
                            help="每道真题归因的段落数（默认 3）")
    p_db_build.add_argument("--no-rebuild", action="store_true",
                            help="不清空已有数据，仅追加（一般不需要）")
    p_db_build.set_defaults(func=cmd_db)

    p_db_stats = db_cmd.add_parser("stats", help="查看库内段落/真题/归因统计")
    p_db_stats.set_defaults(func=cmd_db)

    # layout / status
    p = sub.add_parser("layout", help="打印数据分层结构")
    p.set_defaults(func=cmd_layout)
    p = sub.add_parser("status", help="查看各证书/科目数据完备度")
    p.set_defaults(func=cmd_status)

    # retrieve
    p = sub.add_parser("retrieve", help="检索教材（验证检索准确性）")
    _add_common(p)
    p.add_argument("-q", "--query", required=True, help="查询内容")
    p.add_argument("-k", type=int, default=5, help="返回条数")
    p.add_argument("--chapter", default=None, help="限定章节（子串匹配）")
    p.add_argument("--vector", action="store_true", help="启用向量检索（混合）")
    p.set_defaults(func=cmd_retrieve)

    # ask
    p = sub.add_parser("ask", help="基于教材检索回答问题（带出处）")
    _add_common(p)
    p.add_argument("-q", "--query", required=True, help="问题")
    p.add_argument("-k", type=int, default=6, help="证据条数")
    p.add_argument("--no-llm", action="store_true", help="只用证据摘要，不调用大模型")
    p.add_argument("--vector", action="store_true", help="启用向量检索")
    p.add_argument("--show-usage", action="store_true")
    p.set_defaults(func=cmd_ask)

    # probe
    p = sub.add_parser("probe", help="入库前预检文档（结构/是否扫描件/OCR 可用性）")
    p.add_argument("files", nargs="*", help="要预检的文件")
    p.add_argument("--dir", default=None, help="预检整个目录")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    p.set_defaults(func=cmd_probe)

    # predict
    p = sub.add_parser("predict", help="考点预测（默认精确到教材段落）")
    _add_common(p)
    p.add_argument("--target-year", type=int, default=None, help="预测目标年份")
    p.add_argument("--no-llm", action="store_true", help="只用统计基线，不调用大模型")
    p.add_argument("--show-usage", action="store_true", help="显示大模型用量")
    p.add_argument("--granularity", choices=["paragraph", "chapter"], default="paragraph",
                   help="预测粒度：paragraph=教材段落（默认），chapter=旧版章节级")
    p.add_argument("--window", type=int, default=3, help="热度统计的时间窗口（年，默认 3）")
    p.add_argument("--top-n", type=int, default=18, help="候选段落数（默认 18）")
    p.set_defaults(func=cmd_predict)

    # evaluate
    p = sub.add_parser("evaluate", help="水平测评")
    _add_common(p)
    p.add_argument("-n", "--num", type=int, default=10, help="抽题数量")
    p.add_argument("--strategy", choices=["stratified", "recent", "random"],
                   default="stratified", help="抽题策略")
    p.add_argument("--auto", action="store_true", help="用模拟答案跑通流程")
    p.add_argument("--seed", type=int, default=None, help="随机种子（可复现）")
    p.add_argument("--show-details", action="store_true", help="显示逐题明细")
    p.set_defaults(func=cmd_evaluate)

    # plan
    p = sub.add_parser("plan", help="制定学习计划")
    _add_common(p)
    p.add_argument("--daily-hours", type=float, default=2.0, help="每日可用小时")
    p.add_argument("--days", type=int, default=60, help="距考试天数")
    p.add_argument("--no-llm", action="store_true", help="不调用大模型")
    p.set_defaults(func=cmd_plan)

    # full
    p = sub.add_parser("full", help="一键跑通 预测 -> 测评 -> 计划")
    _add_common(p)
    p.add_argument("--target-year", type=int, default=None)
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--show-usage", action="store_true")
    p.add_argument("-n", "--num", type=int, default=10)
    p.add_argument("--strategy", choices=["stratified", "recent", "random"],
                   default="stratified")
    p.add_argument("--auto", action="store_true", default=True,
                   help="全流程默认使用模拟答案")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show-details", action="store_true")
    p.add_argument("--daily-hours", type=float, default=2.0)
    p.add_argument("--days", type=int, default=60)
    p.set_defaults(func=cmd_full)

    # serve
    p = sub.add_parser("serve", help="启动 Web API 服务（uvicorn）")
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认本机）")
    p.add_argument("--port", type=int, default=8000, help="监听端口")
    p.add_argument("--reload", action="store_true", help="代码变更自动重载（开发用）")
    p.add_argument("--log-level", default="info",
                   choices=["critical", "error", "warning", "info", "debug", "trace"])
    p.set_defaults(func=cmd_serve)

    # graph：LangGraph 编排层
    p = sub.add_parser("graph", help="LangGraph 编排（学习闭环 / 问答 / 检查点）")
    _add_common(p)
    p.add_argument("--mode", dest="graph_mode",
                   choices=["study", "qa", "state", "history"], default="study",
                   help="study=学习闭环，qa=教材问答，state/history=按线程查检查点")
    p.add_argument("-q", "--query", default=None, help="qa 模式的问题")
    p.add_argument("--no-llm", action="store_true", help="不调用大模型（统计基线/证据摘要）")
    p.add_argument("--target-year", type=int, default=None, help="预测目标年份")
    p.add_argument("--daily-hours", type=float, default=2.0, help="每日可用小时")
    p.add_argument("--days", type=int, default=60, help="距考试天数")
    p.add_argument("-n", "--num", type=int, default=5, help="测评抽题数量")
    p.add_argument("--seed", type=int, default=42, help="测评抽题随机种子")
    p.add_argument("--window", type=int, default=3, help="段落热度窗口（年）")
    p.add_argument("--top-n", type=int, default=18, help="候选段落数")
    p.add_argument("--top-k", type=int, default=6, help="qa 检索证据条数")
    p.add_argument("--vector", action="store_true", help="qa 启用向量检索")
    p.add_argument("--chapter", default=None, help="qa 限定章节")
    p.add_argument("--run-review", action="store_true", help="执行真题复核（较慢）")
    p.add_argument("--interactive", action="store_true",
                   help="学习闭环在测评节点挂起，等待命令行作答后恢复")
    p.add_argument("--thread-id", default=None,
                   help="指定线程 id（检查点/审计；不传自动生成）")
    p.add_argument("--checkpointer", choices=["auto", "sqlite", "memory"],
                   default="auto", help="检查点后端（默认 sqlite，缺失依赖时自动退回 memory）")
    p.add_argument("--kind", choices=["study", "qa"], default="study",
                   help="state/history 查询的图类型")
    p.add_argument("--limit", type=int, default=20, help="history 返回条数")
    p.set_defaults(func=cmd_graph)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # full 复用 predict/evaluate/plan 的参数，缺少的补默认值
    for attr, default in (
        ("target_year", None), ("no_llm", False), ("show_usage", False),
        ("num", 10), ("strategy", "stratified"), ("auto", True),
        ("seed", 42), ("show_details", False), ("daily_hours", 2.0), ("days", 60),
        ("vector", False), ("chapter", None), ("query", None), ("k", 5),
        ("force", False), ("dry_run", False), ("move", False),
        ("host", "127.0.0.1"), ("port", 8000), ("reload", False),
        ("log_level", "info"),
        # 段落级预测 / 题库数据库
        ("granularity", "paragraph"), ("window", 3), ("top_n", 18),
        ("db_action", "build"), ("top_k", 3), ("no_rebuild", False),
        # LangGraph 编排层
        ("graph_mode", "study"), ("run_review", False), ("interactive", False),
        ("thread_id", None), ("checkpointer", "auto"), ("kind", "study"),
        ("limit", 20),
    ):
        if not hasattr(args, attr):
            setattr(args, attr, default)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"❌ {exc}")
        return 2
    except KeyboardInterrupt:
        print("\n已取消")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
