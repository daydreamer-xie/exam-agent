# config.py
"""
全局配置管理

设计原则：
1. 所有路径基于项目根目录解析（不再依赖当前工作目录），避免 import 时崩溃。
2. 通过 CertificateRegistry 支持多证书类型，数据按「证书/科目」分层。
3. 大模型客户端为惰性创建，缺少 API Key 时不会在 import 阶段抛错。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# 项目根目录（本文件所在目录）
PROJECT_ROOT = Path(__file__).resolve().parent

# 显式加载项目根目录下的 .env，避免受 CWD 影响
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    """读取环境变量，兼容多种历史命名。"""
    aliases = {
        "DEEPSEEK_API_KEY": ("DEEPSEEK_API_KEY", "API_KEY", "OPENAI_API_KEY"),
        "DEEPSEEK_BASE_URL": ("DEEPSEEK_BASE_URL", "BASE_URL", "OPENAI_BASE_URL"),
    }
    for key in aliases.get(name, (name,)):
        value = os.getenv(key)
        if value:
            return value
    return default


class Config:
    """系统配置类"""

    # ========== 路径根 ==========
    PROJECT_ROOT: Path = PROJECT_ROOT
    # 数据根目录可用 EXAM_AGENT_DATA 覆盖（绝对路径，或相对项目根目录）。
    # 用途：受限环境/CI 下把构建产物放到别处，或让多人共享同一份数据库。
    _data_env = os.getenv("EXAM_AGENT_DATA")
    _data_path = Path(_data_env) if _data_env else (PROJECT_ROOT / "data")
    if not _data_path.is_absolute():
        _data_path = PROJECT_ROOT / _data_path
    DATA_DIR: str = str(_data_path)
    RAW_DIR: str = str(_data_path / "raw")

    # ========== 大模型配置 ==========
    DEEPSEEK_API_KEY = _env("DEEPSEEK_API_KEY")
    DEEPSEEK_BASE_URL = _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-chat")

    # 经济性：预测/规划等长文本任务使用较小 max_tokens，
    # 并通过缓存避免重复调用（见 src/utils/llm_cache.py）
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
    LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
    LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

    # 是否启用 LLM 缓存（显著降低重复调用的费用）
    ENABLE_LLM_CACHE = os.getenv("ENABLE_LLM_CACHE", "1") not in ("0", "false", "False")
    # 缓存容量上限：超过后按「最近最少使用」淘汰旧文件，避免磁盘无限膨胀。
    # 0 表示不限制（旧行为）。
    LLM_CACHE_MAX_FILES = int(os.getenv("LLM_CACHE_MAX_FILES", "2000"))

    # Web 层重对象缓存（检索器/Agent）的存活时间（秒）。
    # 0 表示不按时间过期，仅依赖 build 后的显式 invalidate（旧行为）。
    SERVICE_CACHE_TTL = float(os.getenv("SERVICE_CACHE_TTL", "0"))

    # ========== 默认证书类型 ==========
    DEFAULT_CERTIFICATE = os.getenv("DEFAULT_CERTIFICATE", "yijian")

    # ========== 目录布局（相对 data/） ==========
    # 新的分层结构：data/<certificate>/<subject>/{textbook,exams,index}
    LAYOUT_RAW_TEXTBOOK = "raw/textbook"
    LAYOUT_RAW_EXAMS = "raw/exams"
    LAYOUT_PROCESSED_TEXTBOOK = "processed/textbook"
    LAYOUT_PROCESSED_EXAMS = "processed/exams"
    LAYOUT_INDEX = "index"

    # 向量库与索引
    # 注意：全部基于 DATA_DIR（而非 PROJECT_ROOT/"data"），
    # 否则 EXAM_AGENT_DATA 一旦覆盖，只有部分路径跟随、另一部分仍指向旧位置，
    # 会出现"读得到数据、写不进缓存"这类难以定位的问题。
    CHROMA_DB_PATH = str(_data_path / "index" / "chroma_db")
    CHROMA_PERSIST_DIRECTORY = CHROMA_DB_PATH  # 兼容旧命名
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "exam_textbook")
    BM25_INDEX_DIR = str(_data_path / "index" / "bm25")

    # 题库数据库（教材段落 + 真题 + 归因），单库多证书共存
    DATABASE_PATH = str(_data_path / "exam_agent.db")

    # ========== 段落热度题型权重 ==========
    # 一次案例题的分量远大于一道单选：案例题往往是综合应用，
    # 若按命中次数同权统计，单选题会淹没真正的大分值考点。
    # 格式 "题型:权重"，可用环境变量 QTYPE_WEIGHTS 覆盖。
    QTYPE_WEIGHTS = {
        "单选题": 1.0,
        "多选题": 1.5,
        "判断题": 1.0,
        "案例题": 2.0,
        "案例分析题": 2.0,
        "实务操作题": 2.0,
    }

    # ========== LangGraph 编排层 ==========
    # 检查点（断点续跑/人工介入恢复）与运行记录（审计追溯）的落盘位置。
    # 统一放在 DATA_DIR 下，跟随 EXAM_AGENT_DATA 覆盖。
    GRAPH_DIR = str(_data_path / "graph")
    GRAPH_CHECKPOINT_PATH = str(_data_path / "graph" / "checkpoints.sqlite")
    GRAPH_RUN_DIR = str(_data_path / "graph" / "runs")

    # 输出路径
    PREDICTION_DIR = str(_data_path / "processed" / "predictions")
    PLAN_DIR = str(_data_path / "processed" / "plans")
    EVALUATION_DIR = str(_data_path / "processed" / "evaluations")
    CACHE_DIR = str(_data_path / ".cache")

    # ========== 教材分块参数 ==========
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))          # 目标块字符数
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))    # 块间重叠
    MIN_CHUNK_LENGTH = int(os.getenv("MIN_CHUNK_LENGTH", "80"))  # 过短的块丢弃

    # ========== 检索参数 ==========
    RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "8"))       # 最终返回
    RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "30"))  # 每路召回
    RRF_K = int(os.getenv("RRF_K", "60"))                          # RRF 平滑常数
    ENABLE_VECTOR_SEARCH = os.getenv("ENABLE_VECTOR_SEARCH", "1") not in ("0", "false", "False")

    # 向量模型（本地免费，首次使用会自动下载）
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")

    # ========== 数据质量阈值 ==========
    MIN_CONTENT_LENGTH = 10          # 题干最短长度
    MIN_OPTIONS_COUNT = 2            # 最少选项数
    VALID_ANSWER_PATTERN = r'^[A-E]+$'  # 有效答案格式

    # ========== 验证规则 ==========
    SAMPLE_RATE = 0.1                # 抽检比例
    SIMILARITY_THRESHOLD = 0.9       # 相似度阈值
    LENGTH_DIFF_THRESHOLD = 0.1      # 字符数差异阈值

    # ========== 预测参数 ==========
    PREDICTION_YEARS_WINDOW = int(os.getenv("PREDICTION_YEARS_WINDOW", "5"))  # 使用最近N年

    # ------------------------------------------------------------------
    # 路径助手
    # ------------------------------------------------------------------
    @classmethod
    def certificate_root(cls, certificate: str) -> Path:
        """某证书的数据根目录：data/<certificate>"""
        return Path(cls.DATA_DIR) / certificate

    @classmethod
    def subject_dir(cls, certificate: str, subject: str) -> Path:
        """某证书某科目的数据目录：data/<certificate>/<subject>"""
        return cls.certificate_root(certificate) / subject

    @classmethod
    def textbook_raw_dir(cls, certificate: str, subject: str) -> Path:
        return cls.subject_dir(certificate, subject) / cls.LAYOUT_RAW_TEXTBOOK

    @classmethod
    def exam_raw_dir(cls, certificate: str, subject: str) -> Path:
        return cls.subject_dir(certificate, subject) / cls.LAYOUT_RAW_EXAMS

    @classmethod
    def textbook_chunks_path(cls, certificate: str, subject: str) -> Path:
        """教材分块结果：.../processed/textbook/chunks.json"""
        return cls.subject_dir(certificate, subject) / cls.LAYOUT_PROCESSED_TEXTBOOK / "chunks.json"

    @classmethod
    def exam_questions_path(cls, certificate: str, subject: str) -> Path:
        """真题结构化结果：.../processed/exams/questions.json"""
        return cls.subject_dir(certificate, subject) / cls.LAYOUT_PROCESSED_EXAMS / "questions.json"

    @classmethod
    def exam_reviewed_path(cls, certificate: str, subject: str) -> Path:
        """复核后的真题：.../processed/exams/questions_reviewed.json"""
        return cls.subject_dir(certificate, subject) / cls.LAYOUT_PROCESSED_EXAMS / "questions_reviewed.json"

    @classmethod
    def prediction_path(cls, certificate: str, subject: str) -> Path:
        return Path(cls.PREDICTION_DIR) / certificate / f"{subject}_prediction.json"

    @classmethod
    def paragraph_prediction_path(cls, certificate: str, subject: str) -> Path:
        """段落级预测结果（与章节级预测并存，便于对比）"""
        return Path(cls.PREDICTION_DIR) / certificate / f"{subject}_paragraph_prediction.json"

    @classmethod
    def plan_path(cls, certificate: str, subject: str) -> Path:
        return Path(cls.PLAN_DIR) / certificate / f"{subject}_plan.json"

    @classmethod
    def evaluation_path(cls, certificate: str, subject: str) -> Path:
        return Path(cls.EVALUATION_DIR) / certificate / f"{subject}_result.json"

    @classmethod
    def report_path(cls, certificate: str, subject: str) -> Path:
        return cls.subject_dir(certificate, subject) / cls.LAYOUT_INDEX / "extraction_report.json"

    # ------------------------------------------------------------------
    # 大模型
    # ------------------------------------------------------------------
    @classmethod
    def has_llm_credentials(cls) -> bool:
        return bool(cls.DEEPSEEK_API_KEY)

    @classmethod
    def get_llm_client(cls):
        """获取大模型客户端（惰性，缺 Key 时给出明确错误）"""
        if not cls.DEEPSEEK_API_KEY:
            raise ValueError(
                "❌ 未找到大模型 API Key。请在项目根目录 .env 中配置 "
                "DEEPSEEK_API_KEY=sk-xxxx"
            )
        from openai import OpenAI

        return OpenAI(
            base_url=cls.DEEPSEEK_BASE_URL,
            api_key=cls.DEEPSEEK_API_KEY,
            timeout=cls.LLM_TIMEOUT,
            max_retries=cls.LLM_MAX_RETRIES,
        )

    @classmethod
    def validate(cls, require_llm: bool = True):
        """校验配置完整性"""
        if require_llm and not cls.DEEPSEEK_API_KEY:
            raise ValueError(
                "❌ 请在项目根目录 .env 中配置 DEEPSEEK_API_KEY（可参考 .env.example）"
            )
        return True
