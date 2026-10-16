# src/api/services.py
"""
Web 层的服务容器

为什么需要单独一层：
  检索器（HybridRetriever）构建时要读分块、建 BM25 索引；
  回答/预测/测评/计划各需要 LLM 客户端。若每个请求都重新构建，
  单次请求会多花 0.7–1.0s 且重复占用内存。

本模块按「证书/科目」缓存这些**无状态可复用**对象，并在构建数据库后
提供缓存失效入口（`invalidate`），避免出现"刚 build 完但检索还是旧数据"。

线程安全：FastAPI 的同步路由跑在线程池里，因此缓存字典加锁。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.certificates import Certificate, Subject, resolve  # noqa: E402


class ServiceContainer:
    """按 (certificate_id, subject_id) 缓存重对象"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._retrievers: Dict[Tuple[str, str], Any] = {}
        self._answers: Dict[Tuple[str, str], Any] = {}
        self._evaluators: Dict[Tuple[str, str], Any] = {}
        self._predictors: Dict[bool, Any] = {}
        self._planners: Dict[bool, Any] = {}
        # 每个缓存条目的写入时刻（monotonic），用于 TTL 过期判断
        self._stamps: Dict[int, float] = {}

    # ---------------- 缓存管理 ----------------
    def _get_or_create(
        self, cache: Dict[Any, Any], key: Any, factory: Callable[[], Any]
    ) -> Any:
        """
        带 TTL 的惰性缓存取用。

        `Config.SERVICE_CACHE_TTL > 0` 时，条目超过存活时间即重建；
        否则（默认 0）沿用旧行为，仅在 build 后由 `invalidate` 显式失效。
        加 TTL 的原因：数据更新若忘记调用 invalidate，
        缓存会一直返回旧索引，这类问题很隐蔽（读到的还是"正确格式"的旧数据）。
        """
        now = time.monotonic()
        ttl = Config.SERVICE_CACHE_TTL
        with self._lock:
            obj = cache.get(key)
            if obj is not None:
                stamp = self._stamps.get(id(obj), now)
                if ttl and ttl > 0 and (now - stamp) > ttl:
                    cache.pop(key, None)
                    self._stamps.pop(id(obj), None)
                    obj = None
            if obj is None:
                obj = factory()
                cache[key] = obj
                self._stamps[id(obj)] = now
            return obj

    def invalidate(self, certificate_id: Optional[str] = None) -> None:
        """数据库重建后调用，丢弃缓存（可按证书粒度）"""
        with self._lock:
            if certificate_id is None:
                self._retrievers.clear()
                self._answers.clear()
                self._evaluators.clear()
                self._stamps.clear()
                return
            for cache in (self._retrievers, self._answers, self._evaluators):
                for key in [k for k in cache if k[0] == certificate_id]:
                    obj = cache.pop(key, None)
                    if obj is not None:
                        self._stamps.pop(id(obj), None)
    # ---------------- 解析 ----------------
    @staticmethod
    def resolve(certificate: str, subject: str) -> Tuple[Certificate, Subject]:
        """把用户输入解析成 (证书, 科目)，非法时抛 ValueError（由路由转 400）"""
        return resolve(certificate, subject)

    # ---------------- 检索 ----------------
    def retriever(
        self,
        certificate_id: str,
        subject_id: str,
        enable_vector: bool = False,
    ) -> Any:
        from src.loaders.rag.retriever import HybridRetriever

        key = (certificate_id, subject_id)
        return self._get_or_create(
            self._retrievers,
            key,
            lambda: HybridRetriever(
                certificate_id, subject_id, enable_vector=enable_vector
            ),
        )

    # ---------------- 回答 ----------------
    def answer_agent(
        self,
        certificate_id: str,
        subject_id: str,
        use_llm: bool = True,
        enable_vector: bool = False,
    ) -> Any:
        """
        取回答 Agent。

        ⚠️ 缓存键必须包含 `use_llm`：AnswerAgent 在构造时就决定了
        `self.llm` 是否存在。若只按 (证书, 科目) 缓存，
        先请求 use_llm=false 的调用会把"无 LLM 实例"缓存下来，
        之后的 use_llm=true 请求会静默拿到它并退化为 evidence-only
        （实测踩到过）。
        """
        from src.answer import AnswerAgent

        key = (certificate_id, subject_id, use_llm)
        return self._get_or_create(
            self._answers,
            key,
            lambda: AnswerAgent(
                certificate_id,
                subject_id,
                use_llm=use_llm,
                enable_vector=enable_vector,
            ),
        )

    # ---------------- 测评 ----------------
    def evaluator(self, certificate: Certificate, subject: Subject, seed: Optional[int] = None) -> Any:
        from src.agents.evaluator import UserEvaluator

        key = (certificate.id, subject.id)
        # seed 只影响抽题，不缓存到评估器内部；这里缓存的是数据装载结果
        return self._get_or_create(
            self._evaluators,
            key,
            lambda: UserEvaluator(certificate, subject, seed=seed),
        )

    # ---------------- 预测 / 计划 ----------------
    def predictor(self, use_llm: bool = True) -> Any:
        from src.agents.predictor import PredictorAgent

        return self._get_or_create(
            self._predictors, use_llm, lambda: PredictorAgent(use_llm=use_llm)
        )

    def planner(self, use_llm: bool = True) -> Any:
        from src.agents.planner import StudyPlanner

        return self._get_or_create(
            self._planners, use_llm, lambda: StudyPlanner(use_llm=use_llm)
        )

    # ---------------- 状态 ----------------
    @staticmethod
    def library_status() -> List[Dict[str, Any]]:
        from src.library import library_status as _status

        out = []
        for st in _status():
            out.append(
                {
                    "certificate_id": st.certificate.id,
                    "certificate": st.certificate.name,
                    "subject_id": st.subject.id,
                    "subject": st.subject.name,
                    "textbook_files": st.textbook_files,
                    "exam_files": st.exam_files,
                    "chunks": st.chunks,
                    "questions": st.questions,
                    "years": st.years,
                    "option_coverage": round(st.option_coverage, 4),
                    "answer_coverage": round(st.answer_coverage, 4),
                }
            )
        return out

    @staticmethod
    def llm_ready() -> bool:
        return Config.has_llm_credentials()


# 进程内单例
container = ServiceContainer()
