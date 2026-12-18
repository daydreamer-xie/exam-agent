# src/main.py
"""
智能备考系统 - 主程序入口（LangGraph 编排版）

旧版 `ExamAgentSystem` 是一串写死的顺序调用，且与重构后的 Agent 构造签名
早已不一致（`ExamReviewer()` 等缺少证书/科目参数，直接运行会报错）。
本版把主控制器改为 **LangGraph 图执行器** 的薄封装：

  - 学习闭环（预测 → 测评 → 计划）由 `src/graph/study_graph.py` 的图编排；
  - 降级路径（段落级 → 章节级）、质量门禁（小时守恒）、人工介入（interrupt）
    都是图上的节点/条件边，而不是散落在 main 里的 if/else；
  - 每一步的执行轨迹与耗时随结果返回，并落盘到 `data/graph/runs/`。

常用命令：
    python -m src.main --subject 管理 --mode full
    python -m src.main --subject 管理 --mode full --interactive
    python -m src.main --subject 管理 --mode predict --no-llm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph import ExamGraphRunner


class ExamAgentSystem:
    """智能备考系统主控制器（委托 LangGraph 执行器）"""

    def __init__(self, checkpointer: str = "auto"):
        self.runner = ExamGraphRunner(checkpointer=checkpointer)

    # ========== 步骤1：提取/构建数据（非图节点，属于离线数据准备） ==========
    def step1_extract(self, certificate: str = "一建", subject: Optional[str] = None) -> None:
        """构建教材分块与真题结构化数据（等价于 python -m src.cli build）"""
        from src.library import build_library

        print("\n" + "=" * 70)
        print("📖 步骤1：提取/构建数据")
        print("=" * 70)
        results = build_library(certificate, subject)
        print(f"✅ 数据构建完成：{len(results)} 个科目")

    # ========== 步骤2：复核 ==========
    def step2_review(self, subject: str = "管理", use_llm: bool = True) -> Dict[str, Any]:
        """复核真题数据（run_review=True 时图会经过 review 节点）"""
        print("\n" + "=" * 70)
        print(f"🧹 步骤2：{subject}科目真题复核")
        print("=" * 70)
        result = self.runner.run_study(
            "一建", subject, use_llm=use_llm, run_review=True, auto_evaluate=False
        )
        print(f"✅ 复核完成：{result.get('review')}")
        return result

    # ========== 步骤3：考点预测 ==========
    def step3_predict(self, subject: str = "管理", use_llm: bool = True) -> Dict[str, Any]:
        """段落级考点预测（不可用时自动降级章节级）"""
        print("\n" + "=" * 70)
        print(f"🔮 步骤3：{subject}科目考点预测")
        print("=" * 70)
        result = self.runner.run_study(
            "一建", subject, use_llm=use_llm, auto_evaluate=False
        )
        return result.get("predictions", {})

    # ========== 步骤4：学习计划 ==========
    def step4_plan(
        self,
        subject: str = "管理",
        daily_hours: float = 2.0,
        days: int = 60,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """制定学习计划（消费预测与已保存的测评结果）"""
        print("\n" + "=" * 70)
        print(f"📚 步骤4：制定{subject}科目学习计划")
        print("=" * 70)
        result = self.runner.run_study(
            "一建",
            subject,
            use_llm=use_llm,
            auto_evaluate=False,
            user_profile={"daily_hours": daily_hours, "days_to_exam": days},
        )
        return result.get("plan", {})

    # ========== 步骤5：水平测评（命令行交互，基于 interrupt/resume） ==========
    def step5_evaluate(
        self, subject: str = "管理", num: int = 5, interactive: bool = True
    ) -> Dict[str, Any]:
        """水平测评：interactive 时图在 evaluate 节点挂起，作答后恢复"""
        print("\n" + "=" * 70)
        print(f"📝 步骤5：{subject}科目水平测评")
        print("=" * 70)
        result = self.runner.run_study(
            "一建",
            subject,
            use_llm=False,
            interactive=interactive,
            auto_evaluate=not interactive,
            eval_num=num,
        )
        while result.get("status") == "interrupted":
            questions = (result.get("interrupt") or {}).get("questions") or []
            answers = []
            for i, q in enumerate(questions, 1):
                print(f"\n{i}. [{q.get('year')}年 {q.get('type')}] {q.get('content', '')}")
                for o in q.get("options", []):
                    print(f"   {o['label']}. {o['text']}")
                ua = input("请输入答案: ").strip().upper()
                answers.append({"question_uid": q["question_uid"], "user_answer": ua})
            result = self.runner.resume(result["thread_id"], {"answers": answers})
        evaluation = result.get("evaluation") or {}
        if evaluation:
            print(f"\n📊 得分: {evaluation['score']:.1f}分（{evaluation['level']}）")
        return evaluation

    # ========== 完整流程 ==========
    def run_full(
        self,
        subject: str = "管理",
        use_llm: bool = True,
        daily_hours: float = 2.0,
        days: int = 60,
        interactive: bool = False,
    ) -> Dict[str, Any]:
        """运行完整学习闭环：预测 → 测评 → 计划（单张图一次执行）"""
        print("\n" + "=" * 70)
        print("🎯 智能备考系统（LangGraph 编排）")
        print(f"   目标科目: {subject}")
        print("=" * 70)

        result = self.runner.run_study(
            "一建",
            subject,
            use_llm=use_llm,
            user_profile={"daily_hours": daily_hours, "days_to_exam": days},
            interactive=interactive,
            auto_evaluate=not interactive,
        )
        while result.get("status") == "interrupted":
            questions = (result.get("interrupt") or {}).get("questions") or []
            answers = []
            for i, q in enumerate(questions, 1):
                print(f"\n{i}. [{q.get('year')}年 {q.get('type')}] {q.get('content', '')}")
                for o in q.get("options", []):
                    print(f"   {o['label']}. {o['text']}")
                ua = input("请输入答案: ").strip().upper()
                answers.append({"question_uid": q["question_uid"], "user_answer": ua})
            result = self.runner.resume(result["thread_id"], {"answers": answers})

        if result.get("status") == "failed":
            print(f"\n❌ 执行失败：{result.get('error')}")
            return result

        plan = result.get("plan") or {}
        print("\n" + "=" * 70)
        print("🎉 所有流程执行完成！")
        print(f"   执行轨迹：{' → '.join(t['node'] for t in result.get('trace', []))}")
        print(f"   线程 ID：{result.get('thread_id')}")
        print("=" * 70)
        return result


def main() -> int:
    """命令行入口"""
    parser = argparse.ArgumentParser(description="智能备考系统（LangGraph 编排）")

    parser.add_argument(
        "--subject",
        default="管理",
        help="科目名称 (管理/法规/经济/机电)",
    )

    parser.add_argument(
        "--mode",
        choices=["extract", "review", "predict", "plan", "evaluate", "full"],
        default="full",
        help="运行模式",
    )

    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不调用大模型（统计基线 / 时间分配表）",
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="测评节点挂起，由命令行交互作答后恢复",
    )

    parser.add_argument("--daily-hours", type=float, default=2.0)
    parser.add_argument("--days", type=int, default=60)

    args = parser.parse_args()

    system = ExamAgentSystem()
    try:
        if args.mode == "extract":
            system.step1_extract("一建", args.subject)
        elif args.mode == "review":
            system.step2_review(args.subject, use_llm=not args.no_llm)
        elif args.mode == "predict":
            pred = system.step3_predict(args.subject, use_llm=not args.no_llm)
            print(json.dumps(pred.get("predictions", [])[:5], ensure_ascii=False, indent=2)[:1200])
        elif args.mode == "plan":
            plan = system.step4_plan(
                args.subject, args.daily_hours, args.days, use_llm=not args.no_llm
            )
            print(json.dumps(plan.get("plan", {}), ensure_ascii=False, indent=2)[:1200])
        elif args.mode == "evaluate":
            system.step5_evaluate(args.subject, interactive=True)
        else:
            system.run_full(
                args.subject,
                use_llm=not args.no_llm,
                daily_hours=args.daily_hours,
                days=args.days,
                interactive=args.interactive,
            )
    finally:
        system.runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
