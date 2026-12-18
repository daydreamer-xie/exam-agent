# src/graph/state.py
"""
LangGraph 编排层的状态定义

为什么把状态单独抽出来：
  LangGraph 的核心是「共享状态 + 节点增量更新 + 条件边」。
  状态字段一旦散落在各节点里，图就会退化成"带名字的 if/else"，
  检查点、中断恢复、可观测性全部无从谈起。

设计约束（都是踩坑换来的）：
  1. **状态必须可序列化**：检查点后端（SQLite / 内存）会对状态做
     msgpack/json 序列化。因此这里只放 dict / list / str / int / bool / None，
     不放 dataclass、Path、LLM 客户端等对象。重对象由节点按需构建或由
     runner 以闭包注入。
  2. **追加型字段用 reducer**：`trace`、`stages`、`queries` 需要跨节点累积，
     用 `Annotated[..., reducer]` 声明合并规则；其余字段是"覆盖型"，
     节点返回的新值直接替换旧值。
  3. **区分致命错误与可降级告警**：`failed/error` 是覆盖型，决定路由走向
     （失败即走 finalize 收口）；`notes` 是按节点键控的字典，某个节点
     重跑时只覆盖自己那一项，不会把上一轮的告警带进新一轮。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


# ----------------------------------------------------------------------
# Reducer：决定同一字段被多个节点更新时如何合并
# ----------------------------------------------------------------------
def append_list(left: Optional[List[Any]], right: Optional[List[Any]]) -> List[Any]:
    """追加合并（trace / queries 用）。None 视为空列表。"""
    return list(left or []) + list(right or [])


def merge_dict(left: Optional[Dict[str, Any]], right: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """浅合并（stages / notes 用）。右侧同键覆盖左侧。"""
    merged: Dict[str, Any] = dict(left or {})
    merged.update(right or {})
    return merged


# ----------------------------------------------------------------------
# 学习闭环图状态
# ----------------------------------------------------------------------
class StudyState(TypedDict, total=False):
    # ---------- 输入（调用方提供） ----------
    certificate: str                 # 证书 id / 全称 / 简称
    subject: str                     # 科目 id / 名称
    target_year: Optional[int]       # 预测目标年份，None 则自动取最新年份 + 1
    use_llm: bool                    # 是否调用大模型（False 走统计基线，零费用）
    user_profile: Dict[str, Any]     # daily_hours / days_to_exam / level ...
    answers: List[Dict[str, Any]]    # 外部传入作答（question_uid + user_answer）
    auto_evaluate: bool              # 无作答时是否自动模拟作答跑通测评
    run_review: bool                 # 是否执行真题复核（LLM 补解析，较慢）
    window: int                      # 段落热度统计窗口（年）
    top_n: int                       # 候选段落数
    eval_num: int                    # 测评抽题数量
    eval_seed: int                   # 抽题随机种子（保证 interrupt 重放时题目一致）
    max_plan_retries: int            # 计划质量门禁不通过时的最大重试次数
    interactive: bool                # True 时在测评节点 interrupt，等待人工作答

    # ---------- 解析后的规范标识（prepare 写入） ----------
    certificate_id: str
    subject_id: str
    certificate_name: str
    subject_name: str

    # ---------- 各阶段产物 ----------
    review: Dict[str, Any]           # 复核摘要（问题统计 / 修复数）
    predictions: Dict[str, Any]      # 预测结果（段落级优先，可降级章节级）
    evaluation: Dict[str, Any]       # 测评结果（得分 / 薄弱章节）
    plan: Dict[str, Any]             # 学习计划（时间分配 + 三阶段）
    quality: Dict[str, Any]          # 质量门禁结论 {ok, checks, issues}

    # ---------- 路由与观测 ----------
    failed: bool                     # 是否出现致命错误（覆盖型，决定路由）
    error: str                       # 致命错误信息（覆盖型）
    plan_retries: int                # 计划已重试次数（覆盖型）
    notes: Annotated[Dict[str, Any], merge_dict]     # 节点级告警/说明
    stages: Annotated[Dict[str, Any], merge_dict]    # 节点级执行摘要
    trace: Annotated[List[Dict[str, Any]], append_list]  # 执行轨迹（审计）

    # ---------- 最终输出 ----------
    result: Dict[str, Any]


# ----------------------------------------------------------------------
# 问答图状态（Corrective RAG）
# ----------------------------------------------------------------------
class QAState(TypedDict, total=False):
    # ---------- 输入 ----------
    certificate: str
    subject: str
    question: str
    top_k: int
    use_llm: bool
    enable_vector: bool
    chapter: Optional[str]
    max_rewrites: int                # 证据不足时最多改写查询几次

    # ---------- 解析后的规范标识 ----------
    certificate_id: str
    subject_id: str
    certificate_name: str
    subject_name: str

    # ---------- 检索与判定 ----------
    queries: Annotated[List[str], append_list]   # 查询序列（原问题 + 改写）
    hits: List[Dict[str, Any]]                   # 当前命中的证据块
    evidence_ok: bool                            # 证据相关性是否达标
    relevance: Dict[str, Any]                    # 相关性评分明细
    rewrite_rounds: int                          # 已改写轮次

    # ---------- 生成与校验 ----------
    answer: str
    citations: List[Dict[str, Any]]
    grounded: bool
    visual_note: str
    generated_by: str
    verification: Dict[str, Any]                 # 回答校验结论
    answer_retries: int

    # ---------- 路由与观测 ----------
    failed: bool
    error: str
    notes: Annotated[Dict[str, Any], merge_dict]
    stages: Annotated[Dict[str, Any], merge_dict]
    trace: Annotated[List[Dict[str, Any]], append_list]

    # ---------- 最终输出 ----------
    result: Dict[str, Any]


# ----------------------------------------------------------------------
# 构造与工具
# ----------------------------------------------------------------------
def trace_entry(node: str, status: str = "ok", **extra: Any) -> Dict[str, Any]:
    """统一的轨迹条目结构，便于前端/审计按字段消费"""
    entry: Dict[str, Any] = {"node": node, "status": status}
    entry.update({k: v for k, v in extra.items() if v is not None})
    return entry


def initial_study_state(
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
    max_plan_retries: int = 1,
    interactive: bool = False,
) -> StudyState:
    """构造学习闭环图的初始状态（显式给全默认值，避免节点里散落 get 默认）"""
    return StudyState(
        certificate=certificate,
        subject=subject,
        target_year=target_year,
        use_llm=use_llm,
        user_profile=dict(user_profile or {}),
        answers=list(answers or []),
        auto_evaluate=auto_evaluate,
        run_review=run_review,
        window=window,
        top_n=top_n,
        eval_num=eval_num,
        eval_seed=eval_seed,
        max_plan_retries=max_plan_retries,
        interactive=interactive,
        failed=False,
        error="",
        plan_retries=0,
        notes={},
        stages={},
        trace=[],
    )


def initial_qa_state(
    certificate: str,
    subject: str,
    question: str,
    *,
    top_k: int = 6,
    use_llm: bool = True,
    enable_vector: bool = False,
    chapter: Optional[str] = None,
    max_rewrites: int = 1,
) -> QAState:
    """构造问答图的初始状态"""
    return QAState(
        certificate=certificate,
        subject=subject,
        question=question,
        top_k=top_k,
        use_llm=use_llm,
        enable_vector=enable_vector,
        chapter=chapter,
        max_rewrites=max_rewrites,
        queries=[question],
        rewrite_rounds=0,
        answer_retries=0,
        failed=False,
        error="",
        notes={},
        stages={},
        trace=[],
    )


def state_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成可落盘的运行摘要（去掉大字段，避免审计文件膨胀）。

    完整证据/预测明细仍在各业务产物文件里；这里只保留
    路由结论、阶段耗时摘要与错误信息，用于排障与审计。
    """
    stages = state.get("stages") or {}
    return {
        "certificate_id": state.get("certificate_id"),
        "subject_id": state.get("subject_id"),
        "failed": bool(state.get("failed")),
        "error": state.get("error") or "",
        "stages": stages,
        "notes": state.get("notes") or {},
        "quality": state.get("quality") or {},
        "plan_retries": state.get("plan_retries", 0),
        "trace": state.get("trace") or [],
    }
