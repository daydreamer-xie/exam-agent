# src/main.py
"""
智能备考系统 - 主程序入口
整合：提取 → 复核 → 预测 → 计划
"""

import sys
import json
import argparse
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loaders.exam_loader import process_all_exams
from src.loaders.universal_loader import load_document
from src.agents.reviewer import ExamReviewer
from src.agents.predictor import PredictorAgent
from src.agents.planner import StudyPlanner
from src.agents.evaluator import UserEvaluator
from config import Config


class ExamAgentSystem:
    """智能备考系统主控制器"""
    
    def __init__(self):
        Config.validate()
        self.reviewer = ExamReviewer()
        self.predictor = PredictorAgent()
        self.planner = StudyPlanner()
        self.evaluator = UserEvaluator()
    
    # ========== 步骤1：提取数据 ==========
    def step1_extract(self):
        """步骤1：提取真题数据"""
        print("\n" + "=" * 70)
        print("📖 步骤1：提取真题数据")
        print("=" * 70)
        
        raw_dir = Config.EXAM_RAW_DIR
        output_dir = f"{Config.PROCESSED_DIR}/exam_structured"
        
        process_all_exams(raw_dir, output_dir)
        print("✅ 数据提取完成")
    
    # ========== 步骤2：复核修复 ==========
    def step2_review(self):
        """步骤2：复核修复数据"""
        print("\n" + "=" * 70)
        print("🧹 步骤2：复核修复数据")
        print("=" * 70)
        
        self.reviewer.run(use_llm=True)
        print("✅ 数据复核完成")
    
    # ========== 步骤3：考点预测 ==========
    def step3_predict(self, subject: str = "管理"):
        """步骤3：考点预测"""
        print("\n" + "=" * 70)
        print(f"🔮 步骤3：{subject}科目考点预测")
        print("=" * 70)
        
        result = self.predictor.predict(subject)
        self.predictor.save_prediction(result)
        print("✅ 考点预测完成")
        return result
    
    # ========== 步骤4：制定学习计划 ==========
    def step4_plan(self, subject: str = "管理", user_profile: dict = None):
        """步骤4：制定学习计划"""
        print("\n" + "=" * 70)
        print(f"📚 步骤4：制定{subject}科目学习计划")
        print("=" * 70)
        
        # 加载预测结果
        pred_path = f"{Config.PREDICTION_DIR}/{subject}_prediction.json"
        if Path(pred_path).exists():
            with open(pred_path, 'r', encoding='utf-8') as f:
                predictions = json.load(f)
        else:
            print("⚠️ 未找到预测结果，使用空预测")
            predictions = {"predictions": []}
        
        # 默认用户画像
        if user_profile is None:
            user_profile = {
                "level": "中等",
                "weak_points": ["待测评"],
                "daily_hours": 2,
                "days_to_exam": 60
            }
        
        plan = self.planner.create_plan(user_profile, predictions, subject)
        print("✅ 学习计划完成")
        return plan
    
    # ========== 步骤5：水平测评 ==========
    def step5_evaluate(self, subject: str = "管理"):
        """步骤5：用户水平测评"""
        print("\n" + "=" * 70)
        print(f"📝 步骤5：{subject}科目水平测评")
        print("=" * 70)
        
        test_questions = self.evaluator.generate_test(subject, 5)
        
        user_answers = []
        for q in test_questions:
            print(f"\n{q.get('index')}. {q.get('content', '')[:100]}...")
            if q.get('options'):
                for opt in q['options']:
                    print(f"   {opt.get('label')}. {opt.get('text', '')[:50]}")
            
            answer = input("请输入答案: ").strip().upper()
            user_answers.append({
                "question_id": q.get("index"),
                "user_answer": answer
            })
        
        result = self.evaluator.evaluate(subject, user_answers)
        print(f"\n📊 得分: {result['score']:.1f}分 ({result['level']})")
        return result
    
    # ========== 完整流程 ==========
    def run_full(self, subject: str = "管理", skip_extract: bool = False):
        """运行完整流程"""
        print("\n" + "=" * 70)
        print("🎯 智能备考系统 v2.0")
        print(f"   目标科目: {subject}")
        print("=" * 70)
        
        if not skip_extract:
            self.step1_extract()
        
        self.step2_review()
        pred_result = self.step3_predict(subject)
        plan_result = self.step4_plan(subject)
        
        print("\n" + "=" * 70)
        print("🎉 所有流程执行完成！")
        print("=" * 70)
        
        return {
            "predictions": pred_result,
            "plan": plan_result
        }


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description="智能备考系统")
    
    parser.add_argument(
        "--subject",
        default="管理",
        help="科目名称 (管理/法规/经济/机电)"
    )
    
    parser.add_argument(
        "--mode",
        choices=["extract", "review", "predict", "plan", "evaluate", "full"],
        default="full",
        help="运行模式"
    )
    
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="跳过数据提取"
    )
    
    args = parser.parse_args()
    
    system = ExamAgentSystem()
    
    if args.mode == "extract":
        system.step1_extract()
    elif args.mode == "review":
        system.step2_review()
    elif args.mode == "predict":
        system.step3_predict(args.subject)
    elif args.mode == "plan":
        system.step4_plan(args.subject)
    elif args.mode == "evaluate":
        system.step5_evaluate(args.subject)
    else:
        system.run_full(args.subject, args.skip_extract)


if __name__ == "__main__":
    main()