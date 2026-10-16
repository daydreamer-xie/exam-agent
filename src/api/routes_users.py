# src/api/routes_users.py
"""
用户与学习进度接口

单独成文件的原因：`routes.py` 已经承载了核心业务接口，
用户/进度是一块独立领域（本地 JSON 存储、未来可能换成数据库），
拆开后两者互不干扰，也便于按需关闭。

SSE 流式问答放在这里一起暴露（`/api/ask/stream`）——
它需要 `StreamingResponse`，与普通 CRUD 的写法差别较大。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.api import schemas as S  # noqa: E402
from src.api.services import container  # noqa: E402
from src.progress import store as user_store  # noqa: E402

router = APIRouter()


# ----------------------------------------------------------------------
# 用户
# ----------------------------------------------------------------------
@router.get("/users", tags=["用户"])
def list_users() -> List[Dict[str, Any]]:
    """列出全部学习者（含完成度摘要）"""
    return user_store.list_users()


@router.post("/users", tags=["用户"])
def create_user(req: S.CreateUserRequest) -> Dict[str, Any]:
    """新建学习者。会自动按该科目教材章节目录生成课程清单。"""
    try:
        user = user_store.create(
            name=req.name,
            certificate=req.certificate,
            subject=req.subject,
            daily_hours=req.daily_hours,
            exam_date=req.exam_date,
            user_id=req.user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data = user.as_dict()
    if not data["lessons"]:
        data["warning"] = (
            "该科目尚无教材数据，课程清单为空。请先在「文档入库」上传教材并重建，"
            "然后调用 /api/users/{id}/rebuild-lessons。"
        )
    return data


@router.get("/users/{user_id}", tags=["用户"])
def get_user(user_id: str) -> Dict[str, Any]:
    """取用户详情：含课程清单、逐章进度、统计与连续学习天数"""
    user = user_store.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    return user.as_dict()


@router.patch("/users/{user_id}", tags=["用户"])
def update_user(user_id: str, req: S.UpdateUserRequest) -> Dict[str, Any]:
    """更新每日可用时长 / 考试日期 / 昵称"""
    user = user_store.update_profile(
        user_id,
        daily_hours=req.daily_hours,
        exam_date=req.exam_date,
        name=req.name,
    )
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    return user.as_dict()


@router.delete("/users/{user_id}", tags=["用户"])
def delete_user(user_id: str) -> Dict[str, Any]:
    if not user_store.delete(user_id):
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    return {"deleted": user_id}


@router.post("/users/{user_id}/switch-subject", tags=["用户"])
def switch_subject(user_id: str, req: S.SwitchSubjectRequest) -> Dict[str, Any]:
    """切换目标证书/科目，并按新章节重建课程清单（原进度保留）"""
    try:
        user = user_store.switch_subject(user_id, req.certificate, req.subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    return user.as_dict()


@router.post("/users/{user_id}/rebuild-lessons", tags=["用户"])
def rebuild_lessons(user_id: str) -> Dict[str, Any]:
    """
    按当前教材章节目录重建课程清单。

    用途：先建用户、后上传教材的顺序下，课程清单需要刷新一次。
    """
    user = user_store.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    from src.progress import build_lessons

    user.lessons = build_lessons(user.certificate, user.subject)
    user_store.save(user)
    return {"lessons": len(user.lessons), "detail": user.lessons[:5]}


@router.get("/users/{user_id}/progress", tags=["用户"])
def get_progress(user_id: str) -> Dict[str, Any]:
    """逐章进度 + 汇总（完成度、总时长、连续天数、距考试天数）"""
    user = user_store.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    rows = []
    for lesson in user.lessons:
        rec = user.progress.get(lesson["id"]) or {}
        rows.append(
            {
                **lesson,
                "status": rec.get("status", "not_started"),
                "mastery": rec.get("mastery"),
                "minutes_spent": rec.get("minutes_spent", 0),
                "attempts": rec.get("attempts", 0),
                "correct": rec.get("correct", 0),
                "updated_at": rec.get("updated_at"),
            }
        )
    return {
        "user_id": user.id,
        "certificate": user.certificate,
        "subject": user.subject,
        "completion": round(user.completion, 4),
        "done_lessons": user.done_lessons,
        "total_lessons": user.total_lessons,
        "total_minutes": user.total_minutes,
        "streak": user.recent_streak(),
        "days_to_exam": user.days_to_exam,
        "lessons": rows,
    }


@router.post("/users/{user_id}/progress", tags=["用户"])
def update_progress(user_id: str, req: S.UpdateProgressRequest) -> Dict[str, Any]:
    """更新某章进度（状态 / 学习分钟 / 掌握度）"""
    try:
        rec = user_store.update_progress(
            user_id,
            req.lesson_id,
            status=req.status,
            minutes=req.minutes,
            mastery=req.mastery,
            correct=req.correct,
            attempts=req.attempts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if rec is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    return rec


@router.post("/users/{user_id}/progress/from-evaluation", tags=["用户"])
def progress_from_evaluation(
    user_id: str, req: S.ProgressFromEvaluationRequest
) -> Dict[str, Any]:
    """
    把一次测评结果落成章节掌握度（测评 → 进度 → 计划 闭环）。

    `use_saved=true` 时读取该证书/科目的最近一次测评；否则用请求体里的 details。
    """
    user = user_store.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")

    evaluation: Optional[Dict[str, Any]] = None
    if req.use_saved:
        from config import Config

        path = Config.evaluation_path(user.certificate, user.subject)
        if path.exists():
            try:
                evaluation = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                evaluation = None
    if evaluation is None and req.details:
        evaluation = {"details": req.details}
    if evaluation is None:
        raise HTTPException(
            status_code=404,
            detail="没有可用的测评结果。请先调用 /api/evaluate/submit，"
                   "或在请求体里提供 details。",
        )
    result = user_store.apply_evaluation(user_id, evaluation)
    return result or {}


@router.get("/users/{user_id}/events", tags=["用户"])
def get_events(user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
    """学习事件流水（最近 N 条），用于画学习趋势"""
    user = user_store.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"用户不存在：{user_id}")
    return user.events[-max(1, min(limit, 2000)):]


# ----------------------------------------------------------------------
# 流式问答（SSE）
# ----------------------------------------------------------------------
def _sse(event: str, data: Any) -> str:
    """SSE 帧格式：event 名 + data（JSON，必须单行）"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/ask/stream", tags=["问答"])
async def ask_stream(request: Request, req: S.AskStreamRequest) -> StreamingResponse:
    """
    流式问答（Server-Sent Events）。

    为什么不直接用 `?question=` 的 GET：
      问题可能很长且含特殊字符，POST + JSON body 更稳妥。

    事件序列：
      event: meta   -> {grounded, citations, visual_note, generated_by}
      event: delta  -> {"text": "增量文字"}（多次）
      event: done   -> {grounded, generated_by, usage?}
      event: error  -> {"detail": "..."}（发生异常时）

    实现说明：底层是同步生成器（OpenAI SDK 的流式迭代器是同步的），
    这里用 `iterate_in_threadpool` 把它包成异步生成器，
    既复用同步代码又不阻塞事件循环。

    客户端断开检测：每推送一帧前检查 `request.is_disconnected()`，
    用户关闭页面/取消请求后立即停止生成，避免大模型继续空跑、白花 API 费用。
    """
    from starlette.concurrency import iterate_in_threadpool

    cert, subj = container.resolve(req.certificate, req.subject)
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key（.env 中的 DEEPSEEK_API_KEY）。"
                   "可设 use_llm=false 只取证据。",
        )
    agent = container.answer_agent(
        cert.id, subj.id, use_llm=req.use_llm, enable_vector=req.vector
    )
    if not agent.retriever.chunks:
        raise HTTPException(
            status_code=409,
            detail=f"{cert.name}/{subj.name} 尚无教材分块，请先 build",
        )

    def gen():
        try:
            for kind, payload in agent.answer_stream(req.question, top_k=req.top_k):
                if kind == "delta":
                    yield _sse("delta", {"text": payload})
                else:
                    yield _sse(kind, payload)
        except Exception as exc:  # noqa: BLE001
            yield _sse("error", {"detail": f"{type(exc).__name__}: {exc}"})

    async def event_gen():
        stream = iterate_in_threadpool(gen())
        try:
            async for chunk in stream:
                if await request.is_disconnected():
                    break
                yield chunk
        finally:
            # 提前退出时关闭底层同步生成器，触发其内部的清理逻辑
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # 关闭反向代理缓冲，否则流式会被攒成一坨再返回
            "X-Accel-Buffering": "no",
        },
    )
