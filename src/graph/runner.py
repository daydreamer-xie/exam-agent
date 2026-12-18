# src/graph/runner.py
"""
图执行门面（ExamGraphRunner）

对上层（CLI / FastAPI / 脚本）只暴露「业务语义」的方法：
  - run_study(...)   跑学习闭环图（预测 → 测评 → 计划）
  - resume(...)      恢复被 interrupt 挂起的学习闭环
  - run_qa(...)      跑教材问答图
  - get_state(...)   查看某线程的检查点状态（含待处理的 interrupt）
  - history(...)     查看某线程的执行历史

这样调用方不需要理解 LangGraph 的 config / thread_id / Command 细节，
同时所有运行都会：
  1. 生成（或复用）thread_id，作为检查点与审计记录的关联键；
  2. 把运行摘要原子写入 data/graph/runs/<thread_id>.json；
  3. 返回结构统一为 `{status, thread_id, ...业务结果}`，
     `status` ∈ {completed, failed, interrupted}。
"""

from __future__ import annotations

import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langgraph.types import Command

from config import Config  # noqa: E402
from src.graph.checkpoint import CheckpointManager  # noqa: E402
from src.graph.qa_graph import build_qa_graph  # noqa: E402
from src.graph.state import (  # noqa: E402
    initial_qa_state,
    initial_study_state,
    state_summary,
)
from src.graph.study_graph import build_study_graph  # noqa: E402


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExamGraphRunner:
    """LangGraph 编排层的统一入口"""

    def __init__(
        self,
        checkpointer: str = "auto",
        checkpoint_path: Optional[str] = None,
        max_plan_retries: int = 1,
        recursion_limit: int = 50,
    ):
        self.checkpointer_kind = checkpointer
        self.checkpoint_path = checkpoint_path
        self.max_plan_retries = max_plan_retries
        self.recursion_limit = recursion_limit
        self._lock = threading.RLock()
        self._manager: Optional[CheckpointManager] = None
        self._study_graph = None
        self._qa_graph = None

    # ------------------------------------------------------------------
    # 图与检查点（惰性初始化：未调用前不产生任何文件）
    # ------------------------------------------------------------------
    @property
    def manager(self) -> CheckpointManager:
        with self._lock:
            if self._manager is None:
                self._manager = CheckpointManager(
                    self.checkpointer_kind, self.checkpoint_path
                )
            return self._manager

    def _study(self):
        with self._lock:
            if self._study_graph is None:
                self._study_graph = build_study_graph(self.manager.saver)
            return self._study_graph

    def _qa(self):
        with self._lock:
            if self._qa_graph is None:
                self._qa_graph = build_qa_graph(self.manager.saver)
            return self._qa_graph

    def _config(self, thread_id: str) -> Dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self.recursion_limit,
        }

    def close(self) -> None:
        with self._lock:
            if self._manager is not None:
                self._manager.close()
            self._manager = None
            self._study_graph = None
            self._qa_graph = None

    # ------------------------------------------------------------------
    # 输出处理
    # ------------------------------------------------------------------
    def _handle_output(
        self,
        out: Dict[str, Any],
        thread_id: str,
        *,
        kind: str,
        request: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # 1) 被 interrupt 挂起：返回待处理信息，由调用方决定何时 resume
        interrupts = out.get("__interrupt__") or []
        if interrupts:
            payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
            record = {
                "thread_id": thread_id,
                "kind": kind,
                "status": "interrupted",
                "updated_at": _now_iso(),
                "request": request or {},
                "interrupt": payload,
                "summary": state_summary(out),
            }
            CheckpointManager.save_run_record(thread_id, record)
            return {
                "status": "interrupted",
                "thread_id": thread_id,
                "interrupt": payload,
                "summary": state_summary(out),
            }

        # 2) 正常收口（成功或业务失败）
        failed = bool(out.get("failed"))
        result = dict(out.get("result") or {})
        status = "failed" if failed else "completed"
        result["thread_id"] = thread_id
        result["status"] = status

        record = {
            "thread_id": thread_id,
            "kind": kind,
            "status": status,
            "updated_at": _now_iso(),
            "request": request or {},
            "summary": state_summary(out),
            "result_digest": self._digest(result),
        }
        CheckpointManager.save_run_record(thread_id, record)
        return result

    @staticmethod
    def _digest(result: Dict[str, Any]) -> Dict[str, Any]:
        """运行记录的摘要部分（避免把完整预测/计划复制一份）"""
        preds = result.get("predictions") or {}
        plan = result.get("plan") or {}
        evaluation = result.get("evaluation") or {}
        return {
            "error": result.get("error", ""),
            "target_year": result.get("target_year"),
            "predictions_count": len(preds.get("predictions") or []) if isinstance(preds, dict) else 0,
            "prediction_granularity": preds.get("granularity") if isinstance(preds, dict) else None,
            "evaluation_score": evaluation.get("score") if isinstance(evaluation, dict) else None,
            "plan_generated_by": plan.get("generated_by") if isinstance(plan, dict) else None,
            "plan_total_hours": plan.get("total_hours") if isinstance(plan, dict) else None,
            "grounded": result.get("grounded"),
            "generated_by": result.get("generated_by"),
            "quality_ok": (result.get("quality") or {}).get("ok"),
        }

    # ------------------------------------------------------------------
    # 学习闭环
    # ------------------------------------------------------------------
    def run_study(
        self,
        certificate: str,
        subject: str,
        *,
        target_year: Optional[int] = None,
        use_llm: bool = True,
        user_profile: Optional[Dict[str, Any]] = None,
        answers: Optional[List[Dict[str, Any]]] = None,
        auto_evaluate: bool = True,
        run_review: bool = False,
        window: int = 3,
        top_n: int = 18,
        eval_num: int = 5,
        eval_seed: int = 42,
        interactive: bool = False,
        max_plan_retries: Optional[int] = None,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        执行学习闭环图。

        interactive=True 且未提供 answers 时，图会在测评节点挂起并返回
        `status="interrupted"` 与待答题目；调用方收集答案后调用
        `resume(thread_id, answers)` 即可从挂起点继续。
        """
        graph = self._study()
        tid = thread_id or uuid.uuid4().hex
        state = initial_study_state(
            certificate,
            subject,
            target_year=target_year,
            use_llm=use_llm,
            user_profile=user_profile,
            answers=answers,
            auto_evaluate=auto_evaluate,
            run_review=run_review,
            window=window,
            top_n=top_n,
            eval_num=eval_num,
            eval_seed=eval_seed,
            max_plan_retries=self.max_plan_retries if max_plan_retries is None else max_plan_retries,
            interactive=interactive,
        )
        request = {
            "certificate": certificate,
            "subject": subject,
            "target_year": target_year,
            "use_llm": use_llm,
            "user_profile": dict(user_profile or {}),
            "auto_evaluate": auto_evaluate,
            "run_review": run_review,
            "interactive": interactive,
        }
        out = graph.invoke(state, self._config(tid))
        return self._handle_output(out, tid, kind="study", request=request)

    def resume(
        self,
        thread_id: str,
        value: Any,
        *,
        kind: str = "study",
    ) -> Dict[str, Any]:
        """
        恢复被 interrupt 挂起的图。

        注意：`resume` 会让挂起节点**从头重新执行**（LangGraph 的语义），
        因此节点在 interrupt 之前的逻辑必须幂等/确定性
        —— 测评节点固定了随机种子，抽到的题目与挂起时一致。
        """
        graph = self._qa() if kind == "qa" else self._study()
        out = graph.invoke(Command(resume=value), self._config(thread_id))
        return self._handle_output(out, thread_id, kind=kind)

    # ------------------------------------------------------------------
    # 问答
    # ------------------------------------------------------------------
    def run_qa(
        self,
        certificate: str,
        subject: str,
        question: str,
        *,
        top_k: int = 6,
        use_llm: bool = True,
        enable_vector: bool = False,
        chapter: Optional[str] = None,
        max_rewrites: int = 1,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        graph = self._qa()
        tid = thread_id or uuid.uuid4().hex
        state = initial_qa_state(
            certificate,
            subject,
            question,
            top_k=top_k,
            use_llm=use_llm,
            enable_vector=enable_vector,
            chapter=chapter,
            max_rewrites=max_rewrites,
        )
        request = {
            "certificate": certificate,
            "subject": subject,
            "question": question,
            "top_k": top_k,
            "use_llm": use_llm,
            "enable_vector": enable_vector,
            "chapter": chapter,
        }
        out = graph.invoke(state, self._config(tid))
        return self._handle_output(out, tid, kind="qa", request=request)

    # ------------------------------------------------------------------
    # 状态查询 / 历史
    # ------------------------------------------------------------------
    def get_state(self, thread_id: str, *, kind: str = "study") -> Optional[Dict[str, Any]]:
        """读取线程最新检查点状态；线程不存在返回 None"""
        graph = self._qa() if kind == "qa" else self._study()
        snapshot = graph.get_state(self._config(thread_id))
        if snapshot is None or not snapshot.values:
            return None
        interrupts = []
        for item in snapshot.interrupts or []:
            interrupts.append(getattr(item, "value", item))
        return {
            "thread_id": thread_id,
            "kind": kind,
            "next": list(snapshot.next or []),
            "interrupts": interrupts,
            "created_at": getattr(snapshot, "created_at", None),
            "summary": state_summary(dict(snapshot.values)),
            "record": CheckpointManager.load_run_record(thread_id),
        }

    def history(
        self, thread_id: str, *, kind: str = "study", limit: int = 20
    ) -> List[Dict[str, Any]]:
        """按时间倒序返回检查点历史（每个超步一条）"""
        graph = self._qa() if kind == "qa" else self._study()
        out: List[Dict[str, Any]] = []
        try:
            for snap in graph.get_state_history(self._config(thread_id)):
                out.append(
                    {
                        "checkpoint_id": (snap.config.get("configurable") or {}).get("checkpoint_id"),
                        "next": list(snap.next or []),
                        "created_at": getattr(snap, "created_at", None),
                        "step": getattr(snap, "step", None),
                    }
                )
                if len(out) >= limit:
                    break
        except Exception:  # noqa: BLE001
            return []
        return out


# ----------------------------------------------------------------------
# 进程级默认实例（CLI / Web 共用）
# ----------------------------------------------------------------------
_default_runner: Optional[ExamGraphRunner] = None
_runner_lock = threading.Lock()


def get_runner() -> ExamGraphRunner:
    global _default_runner
    if _default_runner is None:
        with _runner_lock:
            if _default_runner is None:
                _default_runner = ExamGraphRunner()
    return _default_runner


def reset_runner() -> None:
    """测试或重建数据库后重置默认执行器"""
    global _default_runner
    with _runner_lock:
        if _default_runner is not None:
            _default_runner.close()
        _default_runner = None
