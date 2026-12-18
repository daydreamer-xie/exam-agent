# src/api/routes.py
"""
REST 路由

设计要点：
  1. **重对象复用**：检索器/Agent 走 `services.container` 缓存，
     避免每个请求重建 BM25 索引（实测可省 0.7–1.0s/请求）。
  2. **同步路由 + 线程池**：底层是同步的（pdfplumber/Tesseract/OpenAI SDK），
     因此路由声明为普通 `def`，由 FastAPI 自动丢到线程池，
     不阻塞事件循环（比在 async 里直接调同步代码更安全）。
  3. **错误语义**：业务错误统一转成带 `detail` 的 4xx，并在缺数据时
     给出**可执行的下一步**（例如"请先 build"）。
  4. **上传落盘**：文件按「证书/科目」写入 raw 目录，随后可一键 build。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.api import schemas as S  # noqa: E402
from src.api.services import container  # noqa: E402
from src.certificates import all_certificates  # noqa: E402

router = APIRouter()

API_VERSION = "1.0.0"

# 允许上传的扩展名（与 universal_loader 保持一致）
_ALLOWED_SUFFIXES = {
    ".docx", ".doc", ".pdf", ".txt", ".md",
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff",
}
_MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 单文件 200MB


def _resolve(certificate: str, subject: str):
    """解析证书/科目，失败转 400（带可用选项提示）"""
    try:
        return container.resolve(certificate, subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ----------------------------------------------------------------------
# 基础信息
# ----------------------------------------------------------------------
@router.get("/health", response_model=S.HealthResponse, tags=["基础"])
def health() -> S.HealthResponse:
    """健康检查：同时告诉你 LLM 是否配好、数据目录在哪"""
    return S.HealthResponse(
        version=API_VERSION,
        llm_ready=container.llm_ready(),
        data_dir=Config.DATA_DIR,
        certificates=len(all_certificates()),
    )


@router.get("/certificates", response_model=List[S.CertificateInfo], tags=["基础"])
def list_certificates() -> List[S.CertificateInfo]:
    """列出已登记的证书类型及其科目"""
    return [
        S.CertificateInfo(
            id=c.id,
            name=c.name,
            short_name=c.short_name,
            subjects=[{"id": s.id, "name": s.name} for s in c.subjects],
            notes=c.notes,
        )
        for c in all_certificates()
    ]


@router.get("/status", response_model=List[S.StatusRow], tags=["基础"])
def status() -> List[S.StatusRow]:
    """每个「证书/科目」的数据完备度（块数/题数/年份/覆盖率）"""
    return [S.StatusRow(**row) for row in container.library_status()]


# ----------------------------------------------------------------------
# 检索
# ----------------------------------------------------------------------
@router.post("/retrieve", response_model=S.RetrieveResponse, tags=["检索"])
def retrieve(req: S.RetrieveRequest) -> S.RetrieveResponse:
    """教材检索（BM25 + 可选向量 + RRF），返回带章节出处的证据块"""
    cert, subj = _resolve(req.certificate, req.subject)
    r = container.retriever(cert.id, subj.id, enable_vector=req.vector)
    if not r.chunks:
        raise HTTPException(
            status_code=409,
            detail=(
                f"{cert.name}/{subj.name} 尚无教材分块。"
                f"请先执行：python -m src.cli build --cert {cert.id} --subject {subj.id}"
            ),
        )
    hits = r.search(req.query, top_k=req.top_k, chapter=req.chapter)
    return S.RetrieveResponse(
        query=req.query,
        certificate=cert.name,
        subject=subj.name,
        total_chunks=len(r.chunks),
        results=[
            S.RetrievedChunk(
                rank=i,
                content=h.content,
                chapter=h.metadata.get("chapter"),
                breadcrumb=h.metadata.get("breadcrumb"),
                block_types=list(h.metadata.get("block_types") or []),
                has_table=h.has_table,
                has_image=h.has_image,
                score=h.score,
                source=h.source,
            )
            for i, h in enumerate(hits, 1)
        ],
    )


# ----------------------------------------------------------------------
# 问答
# ----------------------------------------------------------------------
@router.post("/ask", response_model=S.AskResponse, tags=["问答"])
def ask(req: S.AskRequest) -> S.AskResponse:
    """
    基于教材检索回答问题。

    严格限定在检索到的证据内；证据不足时 `grounded=false` 并明确说明，
    不让模型自由发挥。`use_llm=false` 可零费用返回证据摘要。
    """
    cert, subj = _resolve(req.certificate, req.subject)
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key（.env 中的 DEEPSEEK_API_KEY）。可改用 use_llm=false 只取证据。",
        )
    agent = container.answer_agent(
        cert.id, subj.id, use_llm=req.use_llm, enable_vector=req.vector
    )
    if not agent.retriever.chunks:
        raise HTTPException(
            status_code=409,
            detail=f"{cert.name}/{subj.name} 尚无教材分块，请先 build",
        )
    result = agent.answer(req.question, top_k=req.top_k)
    return S.AskResponse(
        question=result["question"],
        answer=result["answer"],
        grounded=result["grounded"],
        generated_by=result.get("generated_by", ""),
        citations=[S.Citation(**c) for c in result.get("citations", [])],
        visual_note=result.get("visual_note", ""),
        usage=result.get("usage", {}),
    )


# ----------------------------------------------------------------------
# 考点预测
# ----------------------------------------------------------------------
@router.post("/predict", response_model=S.PredictResponse, tags=["预测"])
def predict(req: S.PredictRequest) -> S.PredictResponse:
    """
    次年考点预测。

    在**官方教材范围内**推理：先按真题统计出「年份 × 章节」矩阵，
    再检索候选章节的教材原文作为证据，要求模型只依据证据作答。
    """
    cert, subj = _resolve(req.certificate, req.subject)
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key。可设 use_llm=false 只取统计基线。",
        )
    agent = container.predictor(use_llm=req.use_llm)
    result = agent.predict(cert, subj, target_year=req.target_year)
    if "error" in result:
        raise HTTPException(status_code=409, detail=result["error"])
    return S.PredictResponse(
        certificate=cert.name,
        subject=subj.name,
        target_year=result["target_year"],
        based_on_years=result.get("based_on_years", []),
        generated_by=result.get("generated_by", ""),
        data_warnings=result.get("data_warnings", []),
        predictions=result.get("predictions", []),
        priority=result.get("priority", []),
        study_tips=result.get("study_tips", ""),
        reasoning=result.get("reasoning", ""),
        usage=result.get("usage", {}),
    )


# ----------------------------------------------------------------------
# 题库数据库 / 段落级预测
# ----------------------------------------------------------------------
@router.get("/db/stats", tags=["数据库"])
def db_stats() -> List[Dict[str, Any]]:
    """题库数据库统计：教材段落、表格/图片、真题量与段落归因覆盖率"""
    from src.db.builder import database_stats

    return database_stats()


@router.post(
    "/predict/paragraph",
    response_model=S.ParagraphPredictResponse,
    tags=["预测"],
)
def predict_paragraph(req: S.ParagraphPredictRequest) -> S.ParagraphPredictResponse:
    """
    段落级考点预测。

    与 `/api/predict` 的区别：输出精确到**教材自然段**，每条预测都附带：
      - 段落原文（quote）
      - 教材定位（章/节/小节/段序）
      - 该段落历年命中的真题与答案
      - 可派生的具体知识点（knowledge_points）

    依赖 `python -m src.cli db build` 生成的题库数据库。
    """
    from src.agents.paragraph_predictor import ParagraphPredictor

    cert, subj = _resolve(req.certificate, req.subject)
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key。可设 use_llm=false 只取统计基线。",
        )

    agent = ParagraphPredictor(use_llm=req.use_llm)
    result = agent.predict(
        cert,
        subj,
        target_year=req.target_year,
        window=req.window,
        top_n=req.top_n,
    )
    if "error" in result:
        raise HTTPException(status_code=409, detail=result["error"])
    return S.ParagraphPredictResponse(
        certificate=cert.name,
        subject=subj.name,
        target_year=result["target_year"],
        based_on_years=result.get("based_on_years", []),
        scope_summary=result.get("scope_summary", {}),
        section_hotspots=result.get("section_hotspots", []),
        predictions=result.get("predictions", []),
        generated_by=result.get("generated_by", ""),
        reasoning=result.get("reasoning", ""),
        study_tips=result.get("study_tips", ""),
        usage=result.get("usage", {}),
    )


# ----------------------------------------------------------------------
# 测评
# ----------------------------------------------------------------------
@router.post("/evaluate/generate", response_model=S.GenerateTestResponse, tags=["测评"])
def generate_test(req: S.GenerateTestRequest) -> S.GenerateTestResponse:
    """生成测评题（不含答案，避免前端泄露）"""
    cert, subj = _resolve(req.certificate, req.subject)
    ev = container.evaluator(cert, subj, seed=req.seed)
    if not ev.choice_questions:
        raise HTTPException(
            status_code=409,
            detail=f"{cert.name}/{subj.name} 没有可用的选择题（需先 build 真题数据）",
        )
    qs = ev.generate_test(
        num_questions=req.num_questions, strategy=req.strategy
    )
    if not qs:
        raise HTTPException(status_code=409, detail="抽题失败，请检查真题数据")
    return S.GenerateTestResponse(
        certificate=cert.name,
        subject=subj.name,
        total=len(qs),
        questions=[
            S.TestQuestion(
                uid=q["_uid"],
                index=q.get("index"),
                year=q.get("year"),
                type=q.get("type"),
                content=q.get("content", ""),
                options=q.get("options", []),
            )
            for q in qs
        ],
    )


@router.post("/evaluate/submit", response_model=S.EvaluateResponse, tags=["测评"])
def submit_evaluation(req: S.EvaluateRequest) -> S.EvaluateResponse:
    """
    提交作答并评分。

    评分用题目在数据中的**唯一位置**（question_uid）定位，
    避免旧实现按 `index` 查找导致跨年份撞号、判错题。
    """
    cert, subj = _resolve(req.certificate, req.subject)
    ev = container.evaluator(cert, subj)
    if not req.answers:
        raise HTTPException(status_code=400, detail="answers 不能为空")
    payload = [
        {"question_uid": a.question_uid, "user_answer": a.user_answer}
        for a in req.answers
    ]
    result = ev.evaluate(payload)
    if result["total_questions"] == 0:
        raise HTTPException(
            status_code=400,
            detail="没有任何答案匹配到题目，请检查 question_uid 是否正确",
        )
    ev.save_result(result)
    return S.EvaluateResponse(
        certificate=cert.name,
        subject=subj.name,
        score=result["score"],
        level=result["level"],
        correct=result["correct"],
        total_questions=result["total_questions"],
        weak_points=result["weak_points"],
        details=result["details"],
    )


# ----------------------------------------------------------------------
# 学习计划
# ----------------------------------------------------------------------
@router.post("/plan", response_model=S.PlanResponse, tags=["计划"])
def create_plan(req: S.PlanRequest) -> S.PlanResponse:
    """
    制定学习计划。

    时间分配由「预测热度 × 掌握度缺口」算出（可解释），
    大模型只负责把预算写成可执行计划；并会校正模型自相矛盾的数字。
    """
    import json

    cert, subj = _resolve(req.certificate, req.subject)
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key。可设 use_llm=false 只取时间分配表。",
        )

    prediction = evaluation = None
    if req.use_saved_prediction:
        p = Config.prediction_path(cert.id, subj.id)
        if p.exists():
            prediction = json.loads(p.read_text(encoding="utf-8"))
    if req.use_saved_evaluation:
        e = Config.evaluation_path(cert.id, subj.id)
        if e.exists():
            evaluation = json.loads(e.read_text(encoding="utf-8"))

    planner = container.planner(use_llm=req.use_llm)
    result = planner.create_plan(
        cert,
        subj,
        user_profile={
            "daily_hours": req.daily_hours,
            "days_to_exam": req.days_to_exam,
        },
        prediction=prediction,
        evaluation=evaluation,
    )
    planner.save_plan(result)
    return S.PlanResponse(
        certificate=cert.name,
        subject=subj.name,
        user_level=result["user_level"],
        total_hours=result["total_hours"],
        generated_by=result["generated_by"],
        allocation=result.get("allocation", []),
        plan=result.get("plan", {}),
    )


# ----------------------------------------------------------------------
# 文档入库
# ----------------------------------------------------------------------
@router.post("/probe", response_model=List[S.ProbeItem], tags=["入库"])
async def probe(files: List[UploadFile] = File(...)) -> List[S.ProbeItem]:
    """
    上传文件并**预检**（不入库）。

    用于投喂前判断资料质量：是扫描件还是文本 PDF、
    教材里有多少表格/图片、OCR 是否可用。
    """
    import json
    import tempfile

    from src.loaders.universal_loader import probe_document

    out: List[S.ProbeItem] = []
    for uf in files:
        suffix = Path(uf.filename or "").suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            out.append(
                S.ProbeItem(file=uf.filename or "?", error=f"不支持的类型 {suffix}")
            )
            continue
        data = await uf.read()
        if len(data) > _MAX_UPLOAD_BYTES:
            out.append(
                S.ProbeItem(file=uf.filename or "?", error="文件超过 200MB 上限")
            )
            continue
        tmp = Path(tempfile.mkdtemp()) / (uf.filename or "upload")
        tmp.write_bytes(data)
        try:
            info = probe_document(str(tmp))
            info.pop("file", None)
            out.append(S.ProbeItem(file=uf.filename or "?", **info))
        except Exception as exc:  # noqa: BLE001
            out.append(S.ProbeItem(file=uf.filename or "?", error=str(exc)))
    return out


@router.post("/ingest", response_model=S.IngestResponse, tags=["入库"])
async def ingest(
    files: List[UploadFile] = File(...),
    certificate: str = Form("一建"),
    subject: str = Form("管理"),
    kind: str = Form("textbook", pattern="^(textbook|exams)$"),
    rebuild: bool = Form(False),
) -> S.IngestResponse:
    """
    上传文档并归档到对应「证书/科目」的 raw 目录；可选立即重建数据库。

    这是"投喂文档 → 形成数据库"的 Web 入口：
      kind=textbook 放到 raw/textbook/，kind=exams 放到 raw/exams/。
    rebuild=true 时立即构建分块/结构化题库并让缓存失效。
    """
    cert, subj = _resolve(certificate, subject)
    target_dir = (
        Config.textbook_raw_dir(cert.id, subj.id)
        if kind == "textbook"
        else Config.exam_raw_dir(cert.id, subj.id)
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: List[str] = []
    for uf in files:
        name = Path(uf.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"不支持的文件类型：{name}")
        data = await uf.read()
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"{name} 超过 200MB 上限")
        dest = target_dir / name
        dest.write_bytes(data)
        saved.append(name)

    chunks = questions = None
    message = f"已保存 {len(saved)} 个文件到 {target_dir.name}/"
    if rebuild:
        try:
            if kind == "textbook":
                from src.loaders.textbook_loader import build_textbook_chunks

                recs = build_textbook_chunks(cert, subj, raw_dir=target_dir)
                chunks = len(recs)
                message += f"；已重建教材分块（{chunks} 块）"
            else:
                from src.loaders.exam_loader import process_all_exams

                qs = process_all_exams(
                    str(target_dir),
                    str(Config.subject_dir(cert.id, subj.id) / Config.LAYOUT_PROCESSED_EXAMS),
                    certificate=cert,
                    subject=subj,
                )
                questions = len(qs)
                message += f"；已重建题库（{questions} 题）"
            container.invalidate(cert.id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=500, detail=f"文件已保存但重建失败：{exc}"
            ) from exc

    return S.IngestResponse(
        certificate=cert.name,
        subject=subj.name,
        saved=saved,
        chunks=chunks,
        questions=questions,
        message=message,
    )


@router.post("/build", tags=["入库"])
def build(
    certificate: str = Query("一建"),
    subject: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """
    重建某证书（可指定科目）的教材分块与题库，并让检索缓存失效。

    注意：会重新解析原始文档（含 OCR），可能较慢。
    """
    from src.library import build_library

    try:
        results = build_library(certificate, subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not results:
        raise HTTPException(
            status_code=404,
            detail=f"未找到 {certificate} 的可构建数据，请先上传文档或执行 migrate",
        )
    container.invalidate()
    return {
        "built": [
            {
                "certificate": st.certificate.name,
                "subject": st.subject.name,
                "chunks": st.chunks,
                "questions": st.questions,
            }
            for st in results
        ]
    }


# ----------------------------------------------------------------------
# LangGraph 编排层（/api/graph/*）
# ----------------------------------------------------------------------
@router.post("/graph/study", response_model=S.GraphStudyResponse, tags=["LangGraph"])
def graph_study(req: S.GraphStudyRequest) -> S.GraphStudyResponse:
    """
    学习闭环图：预测 → 测评 → 计划。

    与 /api/predict + /api/evaluate + /api/plan 串行调用的区别：
      - 一次请求内共享同一份状态，测评结果直接进入计划的时间分配；
      - 预测缺段落库时自动降级章节级（图上显式分支）；
      - 计划产出后经过质量门禁（小时守恒等），不达标自动重试一次；
      - 每个节点耗时与执行轨迹随响应返回，thread_id 可查检查点与历史。
    """
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key。可设 use_llm=false 只走统计基线与时间分配。",
        )

    from src.graph import get_runner

    result = get_runner().run_study(
        req.certificate,
        req.subject,
        target_year=req.target_year,
        use_llm=req.use_llm,
        user_profile={
            "daily_hours": req.daily_hours,
            "days_to_exam": req.days_to_exam,
        },
        auto_evaluate=req.auto_evaluate,
        run_review=req.run_review,
        thread_id=req.thread_id,
    )
    if result.get("status") == "failed":
        code = 409 if result.get("certificate_id") else 400
        raise HTTPException(
            status_code=code, detail=result.get("error") or "学习闭环执行失败"
        )
    return S.GraphStudyResponse(
        status=result["status"],
        thread_id=result["thread_id"],
        certificate=result.get("certificate"),
        subject=result.get("subject"),
        target_year=result.get("target_year"),
        predictions=result.get("predictions") or {},
        evaluation=result.get("evaluation") or {},
        plan=result.get("plan") or {},
        quality=result.get("quality") or {},
        notes=result.get("notes") or {},
        stages=result.get("stages") or {},
        trace=result.get("trace") or [],
        generated_by=result.get("generated_by", "langgraph"),
    )


@router.post("/graph/qa", response_model=S.GraphQAResponse, tags=["LangGraph"])
def graph_qa(req: S.GraphQARequest) -> S.GraphQAResponse:
    """
    问答图（Corrective RAG）：检索 → 相关性判定 →（改写 → 再检索）→ 生成 → 校验。

    相关性不达标且无法改写时，返回 grounded=false 的明确说明，
    而不是把弱相关片段当作依据硬答。
    """
    if req.use_llm and not container.llm_ready():
        raise HTTPException(
            status_code=503,
            detail="未配置大模型 API Key。可设 use_llm=false 只返回检索证据摘要。",
        )

    from src.graph import get_runner

    result = get_runner().run_qa(
        req.certificate,
        req.subject,
        req.question,
        top_k=req.top_k,
        use_llm=req.use_llm,
        enable_vector=req.vector,
        chapter=req.chapter,
    )
    if result.get("status") == "failed":
        code = 409 if result.get("certificate_id") else 400
        raise HTTPException(
            status_code=code, detail=result.get("error") or "问答执行失败"
        )
    return S.GraphQAResponse(
        status=result["status"],
        thread_id=result["thread_id"],
        question=result.get("question", req.question),
        answer=result.get("answer", ""),
        grounded=bool(result.get("grounded")),
        generated_by=result.get("generated_by", ""),
        citations=[S.Citation(**c) for c in result.get("citations", [])],
        visual_note=result.get("visual_note", ""),
        relevance=result.get("relevance") or {},
        verification=result.get("verification") or {},
        trace=result.get("trace") or [],
        usage=result.get("usage") or {},
    )


@router.get("/graph/runs/{thread_id}", tags=["LangGraph"])
def graph_run(
    thread_id: str,
    kind: str = Query("study", pattern="^(study|qa)$"),
) -> Dict[str, Any]:
    """查询某线程的检查点状态、待处理中断与执行历史（审计/排障用）"""
    from src.graph import get_runner

    runner = get_runner()
    state = runner.get_state(thread_id, kind=kind)
    if state is None:
        raise HTTPException(status_code=404, detail=f"未找到线程 {thread_id} 的检查点")
    return {
        **state,
        "history": runner.history(thread_id, kind=kind, limit=20),
    }
