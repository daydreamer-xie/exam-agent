# src/api/schemas.py
"""
API 请求/响应模型（Pydantic v2）

显式建模的价值：
  - 参数类型与范围由框架校验，非法输入直接 422，不必在每个路由里重复写 if；
  - 响应结构固定，前端与外部调用方有稳定契约；
  - `/docs` 自动生成可交互文档，省去手写 API 文档。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------
# 通用
# ----------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    llm_ready: bool = Field(description="是否已配置 DEEPSEEK_API_KEY")
    data_dir: str
    certificates: int


class CertificateInfo(BaseModel):
    id: str
    name: str
    short_name: str
    subjects: List[Dict[str, str]]
    notes: str = ""


class StatusRow(BaseModel):
    certificate_id: str
    certificate: str
    subject_id: str
    subject: str
    chunks: int
    questions: int
    years: List[int] = []
    option_coverage: float = 0.0
    answer_coverage: float = 0.0


# ----------------------------------------------------------------------
# 检索
# ----------------------------------------------------------------------
class RetrieveRequest(BaseModel):
    certificate: str = Field(default="一建", description="id/全称/简称")
    subject: str = Field(default="管理")
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=30)
    chapter: Optional[str] = Field(default=None, description="限定章节（子串匹配）")
    vector: bool = Field(default=False, description="是否启用向量检索（需已构建向量库）")


class RetrievedChunk(BaseModel):
    rank: int
    content: str
    chapter: Optional[str] = None
    breadcrumb: Optional[str] = None
    block_types: List[str] = []
    has_table: bool = False
    has_image: bool = False
    score: float
    source: str


class RetrieveResponse(BaseModel):
    query: str
    certificate: str
    subject: str
    total_chunks: int
    results: List[RetrievedChunk]


# ----------------------------------------------------------------------
# 问答
# ----------------------------------------------------------------------
class AskRequest(BaseModel):
    certificate: str = "一建"
    subject: str = "管理"
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    use_llm: bool = Field(default=True, description="false 时只返回证据摘要，不产生 API 费用")
    vector: bool = False


class Citation(BaseModel):
    index: int
    chapter: Optional[str] = None
    breadcrumb: Optional[str] = None
    source: Optional[str] = None
    type: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool = Field(description="是否有检索依据；false 表示资料内未找到")
    generated_by: str
    citations: List[Citation] = []
    visual_note: str = ""
    usage: Dict[str, Any] = {}


# ----------------------------------------------------------------------
# 预测
# ----------------------------------------------------------------------
class PredictRequest(BaseModel):
    certificate: str = "一建"
    subject: str = "管理"
    target_year: Optional[int] = Field(default=None, ge=2000, le=2100)
    use_llm: bool = True


class PredictionItem(BaseModel):
    topic: str
    chapter: Optional[str] = None
    probability: Optional[str] = None
    reason: Optional[str] = None
    evidence_quote: Optional[str] = None
    confidence_score: Optional[float] = None
    trend: Optional[str] = None
    recent_questions: Optional[int] = None


class PredictResponse(BaseModel):
    certificate: str
    subject: str
    target_year: int
    based_on_years: List[int] = []
    generated_by: str
    data_warnings: List[str] = []
    predictions: List[Dict[str, Any]] = []
    priority: List[str] = []
    study_tips: str = ""
    reasoning: str = ""
    usage: Dict[str, Any] = {}


class ParagraphPredictRequest(BaseModel):
    """段落级预测请求（默认粒度精确到教材自然段）"""
    certificate: str = "一建"
    subject: str = "管理"
    target_year: Optional[int] = Field(default=None, ge=2000, le=2100)
    use_llm: bool = True
    window: int = Field(default=3, ge=1, le=10, description="热度统计时间窗口（年）")
    top_n: int = Field(default=18, ge=5, le=50, description="候选段落数")


class ParagraphPredictResponse(BaseModel):
    certificate: str
    subject: str
    target_year: int
    granularity: str = "paragraph"
    based_on_years: List[int] = []
    scope_summary: Dict[str, Any] = {}
    section_hotspots: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    generated_by: str
    reasoning: str = ""
    study_tips: str = ""
    usage: Dict[str, Any] = {}


# ----------------------------------------------------------------------
# 测评
# ----------------------------------------------------------------------
class GenerateTestRequest(BaseModel):
    certificate: str = "一建"
    subject: str = "管理"
    num_questions: int = Field(default=10, ge=1, le=50)
    strategy: str = Field(default="stratified", pattern="^(stratified|recent|random)$")
    seed: Optional[int] = None


class TestQuestion(BaseModel):
    uid: str
    index: Optional[int] = None
    year: Optional[int] = None
    type: Optional[str] = None
    content: str
    options: List[Dict[str, str]] = []


class GenerateTestResponse(BaseModel):
    certificate: str
    subject: str
    total: int
    questions: List[TestQuestion]


class UserAnswer(BaseModel):
    question_uid: str
    user_answer: str = ""


class EvaluateRequest(BaseModel):
    certificate: str = "一建"
    subject: str = "管理"
    answers: List[UserAnswer]


class EvaluateResponse(BaseModel):
    certificate: str
    subject: str
    score: float
    level: str
    correct: int
    total_questions: int
    weak_points: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []


# ----------------------------------------------------------------------
# 学习计划
# ----------------------------------------------------------------------
class PlanRequest(BaseModel):
    certificate: str = "一建"
    subject: str = "管理"
    daily_hours: float = Field(default=2.0, gt=0, le=16)
    days_to_exam: int = Field(default=60, ge=1, le=1000)
    use_llm: bool = True
    use_saved_prediction: bool = Field(
        default=True, description="若已存在预测结果则优先使用"
    )
    use_saved_evaluation: bool = Field(
        default=True, description="若已存在测评结果则据此定制"
    )


class PlanResponse(BaseModel):
    certificate: str
    subject: str
    user_level: str
    total_hours: float
    generated_by: str
    allocation: List[Dict[str, Any]] = []
    plan: Dict[str, Any] = {}


# ----------------------------------------------------------------------
# 文档入库
# ----------------------------------------------------------------------
class IngestResponse(BaseModel):
    certificate: str
    subject: str
    saved: List[str]
    chunks: Optional[int] = None
    questions: Optional[int] = None
    message: str


class ProbeItem(BaseModel):
    file: str
    kind: Optional[str] = None
    size: Optional[int] = None
    paragraphs: Optional[int] = None
    tables: Optional[int] = None
    images: Optional[int] = None
    chars: Optional[int] = None
    pages: Optional[int] = None
    is_scanned: Optional[bool] = None
    ocr_available: Optional[bool] = None
    error: Optional[str] = None


# ----------------------------------------------------------------------
# 流式问答
# ----------------------------------------------------------------------
class AskStreamRequest(BaseModel):
    """流式问答请求（SSE，见 /api/ask/stream）"""

    certificate: str = "一建"
    subject: str = "管理"
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    use_llm: bool = True
    vector: bool = False


# ----------------------------------------------------------------------
# 用户与学习进度
# ----------------------------------------------------------------------
class CreateUserRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    certificate: str = "一建"
    subject: str = "管理"
    daily_hours: float = Field(default=2.0, gt=0, le=16)
    exam_date: Optional[str] = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD"
    )
    user_id: Optional[str] = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]{1,32}$", description="可自定义 id"
    )


class UpdateUserRequest(BaseModel):
    name: Optional[str] = Field(default=None, max_length=40)
    daily_hours: Optional[float] = Field(default=None, gt=0, le=16)
    exam_date: Optional[str] = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )


class SwitchSubjectRequest(BaseModel):
    certificate: str
    subject: str


class UpdateProgressRequest(BaseModel):
    lesson_id: str
    status: Optional[str] = Field(
        default=None, pattern="^(not_started|in_progress|done)$"
    )
    minutes: int = Field(default=0, ge=0, le=24 * 60)
    mastery: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    correct: Optional[int] = Field(default=None, ge=0)
    attempts: Optional[int] = Field(default=None, ge=0)


class ProgressFromEvaluationRequest(BaseModel):
    use_saved: bool = Field(
        default=True, description="读取该证书/科目最近一次测评结果"
    )
    details: List[Dict[str, Any]] = Field(
        default_factory=list, description="use_saved=false 时直接提供逐题明细"
    )


# ----------------------------------------------------------------------
# LangGraph 编排层（/api/graph/*）
# ----------------------------------------------------------------------
class GraphStudyRequest(BaseModel):
    """学习闭环图请求（预测 → 测评 → 计划）"""

    certificate: str = "一建"
    subject: str = "管理"
    target_year: Optional[int] = None
    use_llm: bool = True
    daily_hours: float = Field(default=2.0, gt=0, le=16)
    days_to_exam: int = Field(default=60, ge=1, le=720)
    auto_evaluate: bool = Field(
        default=True, description="无作答时是否自动模拟作答跑通测评"
    )
    run_review: bool = Field(default=False, description="是否执行真题复核（较慢）")
    thread_id: Optional[str] = Field(
        default=None, description="复用已有线程（检查点/审计）；不传则自动生成"
    )


class GraphStudyResponse(BaseModel):
    status: str = Field(description="completed / failed")
    thread_id: str
    certificate: Optional[str] = None
    subject: Optional[str] = None
    target_year: Optional[int] = None
    predictions: Dict[str, Any] = {}
    evaluation: Dict[str, Any] = {}
    plan: Dict[str, Any] = {}
    quality: Dict[str, Any] = {}
    notes: Dict[str, Any] = {}
    stages: Dict[str, Any] = {}
    trace: List[Dict[str, Any]] = []
    generated_by: str = "langgraph"


class GraphQARequest(BaseModel):
    """问答图请求（检索 → 相关性判定 → 改写/生成 → 校验）"""

    certificate: str = "一建"
    subject: str = "管理"
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    use_llm: bool = True
    vector: bool = False
    chapter: Optional[str] = None


class GraphQAResponse(BaseModel):
    status: str
    thread_id: str
    question: str
    answer: str
    grounded: bool
    generated_by: str = ""
    citations: List[Citation] = []
    visual_note: str = ""
    relevance: Dict[str, Any] = {}
    verification: Dict[str, Any] = {}
    trace: List[Dict[str, Any]] = []
    usage: Dict[str, Any] = {}
