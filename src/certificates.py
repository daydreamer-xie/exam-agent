# src/certificates.py
"""
证书类型注册表（Certificate Registry）

这是"支持不同证书类型"的唯一事实来源。每新增一个证书，只需在此登记一条配置，
数据库分层、文件命名、解析规则、索引与检索过滤都会自动生效。

数据布局约定（由 config.Config 中的路径助手生成）：
    data/<cert_id>/<subject>/raw/textbook/     官方教材（.docx/.pdf/.txt/.doc）
    data/<cert_id>/<subject>/raw/exams/        历年真题
    data/<cert_id>/<subject>/processed/textbook/chunks.json
    data/<cert_id>/<subject>/processed/exams/questions.json
    data/<cert_id>/<subject>/index/            提取报告、检索索引

向后兼容：
    旧布局 data/raw/教材/一建管理教材.docx 与 data/raw/真题/一建管理历年真题.docx
    仍可被识别；`exam-agent migrate` 可将其迁入新布局。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config import Config


@dataclass(frozen=True)
class Subject:
    """一个科目"""

    id: str                     # 稳定标识，如 "management"
    name: str                   # 显示名，如 "管理"
    aliases: Tuple[str, ...] = ()   # 文件名中可能出现的其他写法
    # 该科目试卷的题型构成（用于解析与统计校验）
    question_types: Tuple[str, ...] = ("单选题", "多选题", "案例题")

    def matches(self, token: str) -> bool:
        token = (token or "").strip()
        if not token:
            return False
        return token == self.name or token == self.id or token in self.aliases


@dataclass(frozen=True)
class Certificate:
    """一个证书类型"""

    id: str                                   # 稳定标识，如 "yijian"
    name: str                                 # 显示名，如 "一级建造师"
    short_name: str                           # 简称，如 "一建"
    aliases: Tuple[str, ...] = ()             # 文件名前缀的其他写法
    subjects: Tuple[Subject, ...] = ()
    # 教材中标记章节的关键词，用于容错匹配目录索引
    chapter_patterns: Tuple[str, ...] = (
        r"^第[一二三四五六七八九十百零〇\d]+[章节课]",
        r"^\d+(\.\d+)+\s*\S",
        r"^[一二三四五六七八九十]+[、.]\s*\S",
    )
    # 预测年份偏移（相对最新真题年份）
    predict_year_offset: int = 1
    notes: str = ""

    # ---------------- 查询辅助 ----------------
    def get_subject(self, token: str) -> Optional[Subject]:
        """按名称/别名/id 查找科目"""
        for subject in self.subjects:
            if subject.matches(token):
                return subject
        return None

    @property
    def subject_names(self) -> List[str]:
        return [s.name for s in self.subjects]

    def matches_prefix(self, text: str) -> bool:
        """判断文件名前缀是否属于本证书（如 '一建'）"""
        if not text:
            return False
        return any(text.startswith(a) for a in (self.short_name, self.name, *self.aliases))


# ----------------------------------------------------------------------
# 内置证书定义
# ----------------------------------------------------------------------
YIJIAN = Certificate(
    id="yijian",
    name="一级建造师",
    short_name="一建",
    aliases=("一级建造师", "1建", "一建"),
    subjects=(
        Subject("management", "管理", ("项目管理", "建设工程项目管理", "施工管理")),
        Subject("law", "法规", ("法规及相关知识", "工程法规", "建设法规")),
        Subject("economics", "经济", ("工程经济", "建设工程经济")),
        Subject("mechanics", "机电", ("机电工程", "机电实务", "机电工程管理与实务")),
        Subject("construction", "建筑", ("建筑工程", "建筑实务")),
        Subject("municipal", "市政", ("市政公用", "市政实务")),
        Subject("highway", "公路", ("公路工程", "公路实务")),
        Subject("water", "水利", ("水利水电", "水利实务")),
        Subject("communication", "通信", ("通信与广电", "通信实务")),
    ),
    notes="公共课为管理/法规/经济，其余为专业实务课。当前工作区已有：管理、法规、经济、机电。",
)

ERJIAN = Certificate(
    id="erjian",
    name="二级建造师",
    short_name="二建",
    aliases=("二级建造师", "2建", "二建"),
    subjects=(
        Subject("management", "管理", ("施工管理", "建设工程施工管理")),
        Subject("law", "法规", ("工程法规", "建设法规")),
        Subject("construction", "建筑", ("建筑工程", "建筑实务")),
        Subject("municipal", "市政", ("市政公用", "市政实务")),
        Subject("mechanics", "机电", ("机电工程", "机电实务")),
        Subject("highway", "公路", ("公路工程", "公路实务")),
        Subject("water", "水利", ("水利水电", "水利实务")),
    ),
    notes="与一建共享科目名，但教材/真题数据库完全独立（按 cert_id 分层）。",
)

ZAOJIA = Certificate(
    id="zaojia",
    name="一级造价工程师",
    short_name="造价",
    aliases=("一级造价工程师", "造价工程师", "一造"),
    subjects=(
        Subject("management", "管理", ("造价管理", "建设工程造价管理")),
        Subject("pricing", "计价", ("工程计价", "建设工程计价")),
        Subject("technology", "计量", ("技术与计量", "建设工程技术与计量")),
        Subject("case", "案例", ("造价案例", "建设工程造价案例分析")),
    ),
)

XIAOFANG = Certificate(
    id="xiaofang",
    name="一级注册消防工程师",
    short_name="消防",
    aliases=("一级消防工程师", "注册消防工程师", "一消"),
    subjects=(
        Subject("technology", "技术实务", ("消防安全技术实务",)),
        Subject("comprehensive", "综合能力", ("消防安全综合能力", "综合能力")),
        Subject("case", "案例分析", ("消防安全案例分析",)),
    ),
)

JIANLI = Certificate(
    id="jianli",
    name="监理工程师",
    short_name="监理",
    aliases=("注册监理工程师", "监理工程师", "监理"),
    subjects=(
        Subject("contract", "合同管理", ("建设工程合同管理",)),
        Subject("control", "三控", ("建设工程目标控制", "质量投资进度控制")),
        Subject("law", "法规", ("建设工程监理基本理论与相关法规", "监理概论")),
        Subject("case", "案例分析", ("建设工程监理案例分析",)),
    ),
    notes="土木建筑工程专业。交通/水利专业的科目名不同，可后续追加。",
)

RUANKAO = Certificate(
    id="ruankao",
    name="软件水平考试（软考）",
    short_name="软考",
    aliases=("软件水平考试", "计算机技术与软件专业技术资格", "软考", "计算机软考"),
    subjects=(
        Subject("gaoxiang", "信息系统项目管理师", ("高项", "信息系统项目管理师")),
        Subject("xiguan", "系统集成项目管理工程师", ("中项", "系统集成")),
        Subject(
            "system_architect",
            "系统架构设计师",
            ("架构", "系统架构设计师"),
            question_types=("单选题", "案例题", "论文题"),
        ),
        Subject("software_designer", "软件设计师", ("软设", "软件设计师")),
        Subject("network_engineer", "网络工程师", ("网工", "网络工程师")),
        Subject("database_engineer", "数据库系统工程师", ("数据库工程师",)),
    ),
)

JIAOSHI = Certificate(
    id="jiaoshi",
    name="教师资格证",
    short_name="教资",
    aliases=("教师资格证", "教师资格", "教资"),
    subjects=(
        Subject("comprehensive_primary", "综合素质(小学)", ("小学综合素质",)),
        Subject("knowledge_primary", "教育教学知识与能力(小学)", ("小学教育知识",)),
        Subject("comprehensive_secondary", "综合素质(中学)", ("中学综合素质",)),
        Subject("knowledge_secondary", "教育知识与能力(中学)", ("中学教育知识",)),
        Subject("comprehensive_kinder", "综合素质(幼儿园)", ("幼教综合素质",)),
        Subject("knowledge_kinder", "保教知识与能力", ("保教知识",)),
    ),
    notes="笔试部分。学科知识与教学能力（如语文/数学）可按需追加科目。",
)

KUAIJI = Certificate(
    id="kuaiji",
    name="会计职称",
    short_name="会计",
    aliases=("会计职称", "初级会计", "中级会计", "会计专业技术资格"),
    subjects=(
        Subject("primary_practice", "初级会计实务", ("初级实务",)),
        Subject("primary_law", "经济法基础", ("初级经济法",)),
        Subject("mid_practice", "中级会计实务", ("中级实务",)),
        Subject("mid_finance", "财务管理", ("中级财管", "财管")),
        Subject("mid_law", "经济法", ("中级经济法",)),
    ),
    notes="同时包含初级与中级科目，通过科目 id 区分。",
)

YISHI = Certificate(
    id="yishi",
    name="执业医师 / 护士资格",
    short_name="医卫",
    aliases=("执业医师", "医师资格", "护士资格", "护士执业资格", "医卫"),
    subjects=(
        Subject("clinical", "临床执业医师", ("临床医师",)),
        Subject("tcm", "中医执业医师", ("中医医师",)),
        Subject("stomatology", "口腔执业医师", ("口腔医师",)),
        Subject("public_health", "公共卫生执业医师", ("公卫医师",)),
        Subject("nurse", "护士执业资格", ("护士资格", "护资")),
    ),
)

GONGWU = Certificate(
    id="gongwu",
    name="公务员 / 事业单位",
    short_name="公考",
    aliases=("公务员考试", "国考", "省考", "事业单位", "公考"),
    subjects=(
        Subject("xingce", "行政职业能力测验", ("行测",)),
        Subject("shenlun", "申论", ("申论",)),
        Subject("interview", "面试", ("结构化面试",)),
        Subject("public_basic", "公共基础知识", ("公基",)),
    ),
    notes="申论/面试多为主观题，题型与客观题不同，解析时会标记为案例题。",
)


# 注册表：新增证书只需在此追加
_CERTIFICATES: Dict[str, Certificate] = {
    c.id: c
    for c in (
        YIJIAN,
        ERJIAN,
        ZAOJIA,
        XIAOFANG,
        JIANLI,
        RUANKAO,
        JIAOSHI,
        KUAIJI,
        YISHI,
        GONGWU,
    )
}


# ----------------------------------------------------------------------
# 注册表访问 API
# ----------------------------------------------------------------------
def all_certificates() -> List[Certificate]:
    return list(_CERTIFICATES.values())


def get_certificate(token: str) -> Certificate:
    """
    按 id / 名称 / 简称 / 别名解析证书。
    无法识别时抛出 ValueError 并给出可用选项，避免静默用错证书。
    """
    if not token:
        raise ValueError(
            f"未指定证书类型。可用：{', '.join(_CERTIFICATES)}"
        )
    token = token.strip()
    if token in _CERTIFICATES:
        return _CERTIFICATES[token]

    for cert in _CERTIFICATES.values():
        if token in (cert.name, cert.short_name, *cert.aliases):
            return cert
    # 宽松匹配：包含关系
    for cert in _CERTIFICATES.values():
        if token in cert.name or cert.name in token or token in cert.short_name:
            return cert

    raise ValueError(
        f"未知证书类型: {token!r}。可用："
        + ", ".join(f"{c.id}({c.short_name})" for c in _CERTIFICATES.values())
    )


def try_get_certificate(token: str) -> Optional[Certificate]:
    """不抛异常的版本，供文件名推断使用。"""
    try:
        return get_certificate(token)
    except ValueError:
        return None


def infer_from_filename(filename: str) -> Tuple[Optional[Certificate], Optional[Subject]]:
    """
    从文件名推断 (证书, 科目)。

    例：
        '一建管理历年真题.docx'        -> (YIJIAN, 管理)
        '二级建造师-建设工程法规.pdf'   -> (ERJIAN, 法规)
        '造价管理教材.docx'            -> (ZAOJIA, 管理)

    推断失败返回 (None, None)，调用方应要求显式指定而不是猜错。
    """
    if not filename:
        return None, None

    stem = filename
    for suffix in (".docx", ".doc", ".pdf", ".txt", ".md"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    cert: Optional[Certificate] = None
    # 优先匹配更长的名称，避免"一建"误匹配到"一级建造师"之外的情况
    candidates = sorted(
        _CERTIFICATES.values(),
        key=lambda c: -max(len(c.name), len(c.short_name), *(len(a) for a in c.aliases)),
    )
    for c in candidates:
        if any(tag in stem for tag in (c.name, c.short_name, *c.aliases)):
            cert = c
            break

    subject: Optional[Subject] = None
    pool = cert.subjects if cert else tuple(
        s for c in _CERTIFICATES.values() for s in c.subjects
    )
    # 最长名称优先，避免"机电"被"电"之类误匹配
    best_len = 0
    for s in pool:
        for token in (s.name, s.id, *s.aliases):
            if token and token in stem and len(token) > best_len:
                subject, best_len = s, len(token)

    # 若证书未定但科目已定，尝试用科目唯一性反推证书
    if cert is None and subject is not None:
        owners = [c for c in _CERTIFICATES.values() if subject in c.subjects]
        if len(owners) == 1:
            cert = owners[0]

    return cert, subject


def resolve(certificate: str = None, subject: str = None) -> Tuple[Certificate, Subject]:
    """
    统一的解析入口：把用户输入（可能是 id/名称/简称）解析成 (Certificate, Subject)。
    未指定证书时使用 Config.DEFAULT_CERTIFICATE。
    """
    cert = get_certificate(certificate or Config.DEFAULT_CERTIFICATE)
    if not subject:
        raise ValueError(
            f"未指定科目。{cert.name} 可用科目：{', '.join(cert.subject_names)}"
        )
    subj = cert.get_subject(subject)
    if subj is None:
        raise ValueError(
            f"{cert.name} 下未找到科目 {subject!r}。可用：{', '.join(cert.subject_names)}"
        )
    return cert, subj
