# src/prompts.py
"""
集中管理各 Agent 的提示词（prompt）模板。

为什么外置
----------
此前提示词内联在 answer / predictor / planner / reviewer 里：
  - 调优措辞要翻遍业务代码，且"改一处漏一处"极易造成
    同一问题在流式/非流式路径下答案质量漂移；
  - 无法统一审阅、难以对比不同版本效果。

集中到本模块后：
  - 改提示词不用碰业务逻辑；
  - 所有 system 角色与硬性约束一目了然，便于团队评审；
  - 配合 LLM 缓存（key 含 prompt 内容），调优天然可回溯。

约定：本模块只放"字符串与格式化函数"，不引入任何业务依赖，
避免与 Agent 之间产生循环导入。
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# system 角色
# ----------------------------------------------------------------------
SYSTEM_DEFAULT = "你是一位专业的中文考试备考助手。"
SYSTEM_ANSWER = "你只依据给定教材证据作答，证据不足时明确说明，绝不臆造。"
SYSTEM_PREDICT = "你是严谨的考试命题研究专家，只依据给定证据推理，不臆造。"
SYSTEM_PLAN = "你是个性化学习规划专家，擅长把时间预算转成可执行的备考计划。"


def review_system(certificate_label: str) -> str:
    """真题复核 Agent 的 system 角色（证书名动态注入，不写死"一建"）"""
    return f"你是{certificate_label}考试教研员，解析必须严格依据教材表述。"


# ----------------------------------------------------------------------
# 问答
# ----------------------------------------------------------------------
ANSWER_PROMPT = """你是一位严谨的考试辅导老师。请**只依据下面提供的教材证据**回答问题。

【问题】
{question}

【教材证据】（按相关度排序，[表格]/[图片] 标注该证据的类型）
{evidence_text}

【硬性要求】
1. 只能使用上面证据中的信息，禁止使用证据之外的知识或凭经验补充；
2. 每个结论后标注引用编号，如 [证据1]；
3. 如果证据不足以回答，直接说明"教材资料中未找到依据"，不要猜测；
4. 用中文回答，条理清晰，控制在 400 字以内；
5. 如果是选择题式的问题，请指出正确选项并说明依据；
6. 证据中含表格时，必须严格按表格的行列关系解读，
   不得把不同行的数值混用；若表格数据不足以回答，请明确说明；
7. 证据中出现 [图片] 标记表示该处为图形，若问题依赖图形而证据中没有
   图形细节，请说明需要结合原图。

请直接输出回答正文。"""


def answer_prompt(question: str, evidence_text: str) -> str:
    """问答提示词（非流式 answer 与流式 answer_stream 共用同一处）"""
    return ANSWER_PROMPT.format(question=question, evidence_text=evidence_text)


# ----------------------------------------------------------------------
# 考点预测
# ----------------------------------------------------------------------
PREDICT_PROMPT = """你是{cert_name}考试命题研究专家。
请基于**官方教材范围内的证据**与历年真题统计，预测 {target_year} 年考点。

【硬性约束】
1. 只能从下列「教材章节证据」覆盖的范围内提出考点，不得引入范围外知识；
2. 每个考点必须引用给出的教材原文片段作为依据；
3. 证据不足以支撑的考点，请降低置信度，不要编造。

【科目】{subject}
【真题年份】{years}
【总题量】{total_questions}
【题型分布】{type_distribution}

【历年章节分布】
{trend_lines}

【教材章节证据】
{evidence_text}

【输出要求】
只输出 JSON，不要任何解释文字或 Markdown 围栏：
{{
  "predictions": [
    {{
      "topic": "考点名称（落到具体知识点，而非仅章名）",
      "chapter": "所属教材章节",
      "probability": "高|中|低",
      "reason": "预测理由，须结合历年题量与趋势",
      "evidence_quote": "所依据的教材原文片段（20-80字）",
      "confidence_score": 0.0
    }}
  ],
  "priority": ["按重要性排序的考点名称"],
  "reasoning": "整体推理过程（150字内）",
  "study_tips": "针对该科目的备考建议（150字内）"
}}

请给出 6-10 个考点，按可能性从高到低排列。"""


def predict_prompt(
    cert_name: str,
    target_year: int,
    subject: str,
    years,
    total_questions: int,
    type_distribution,
    trend_lines,
    evidence_text: str,
) -> str:
    return PREDICT_PROMPT.format(
        cert_name=cert_name,
        target_year=target_year,
        subject=subject,
        years=years,
        total_questions=total_questions,
        type_distribution=type_distribution,
        trend_lines=trend_lines,
        evidence_text=evidence_text,
    )


# ----------------------------------------------------------------------
# 学习计划
# ----------------------------------------------------------------------
PLAN_PROMPT = """你是一位资深备考规划师。请为下面这位考生制定可执行的学习计划。

【科目】{subject}
【当前水平】{level}
【薄弱环节】{weak_points}
【每日可用】{daily_hours} 小时
【距考试】{days} 天
【总时长】{total_hours} 小时

【已按"预测热度 × 掌握度缺口"算好的各章时间分配】
{alloc_lines}

【要求】
1. 严格遵守上面的时间分配（小时数不要自行改动），把它们落到具体阶段；
2. 分三阶段：基础期、强化期、冲刺期，给出各阶段天数与目标；
3. 每条任务要具体到"看哪一章的什么内容 + 做什么练习"；
4. 针对薄弱环节要有专门的补救安排。

只输出 JSON，不要任何解释或 Markdown 围栏：
{{
  "phases": [
    {{
      "phase": "基础期",
      "days": 27,
      "hours": 54.0,
      "goal": "本阶段目标",
      "tasks": [
        {{"chapter": "章节名", "priority": "高", "minutes_per_day": 60,
          "action": "具体做什么"}}
      ]
    }}
  ],
  "weekly_focus": ["第1周：...", "第2周：..."],
  "notes": "整体注意事项与复习策略（150字内）"
}}"""


def plan_prompt(
    subject: str,
    level: str,
    weak_points: str,
    daily_hours: float,
    days: int,
    total_hours: float,
    alloc_lines: str,
) -> str:
    return PLAN_PROMPT.format(
        subject=subject,
        level=level,
        weak_points=weak_points,
        daily_hours=daily_hours,
        days=days,
        total_hours=total_hours,
        alloc_lines=alloc_lines,
    )


# ----------------------------------------------------------------------
# 段落级考点预测
# ----------------------------------------------------------------------
PARAGRAPH_PREDICT_PROMPT = """你是{cert_name}考试命题研究专家。
下面给出教材中「近年真题命中最多」的 {n} 个**段落**（含原文与命中真题）。
请据此预测 {target_year} 年该科目最可能考查的**具体知识点**。

【硬性约束】
1. 只能从给定段落中选取，必须用 ref 字段标明出处（如 "P3"），不得虚构段落；
2. topic 要落到可作答的具体知识点（如"水泥项目最低资本金比例为35%"），
   禁止只写章名/节名/泛泛主题；
3. knowledge_points 必须是该段原文能直接支撑的事实、数字、条件或分类；
4. 若某段落证据不足以支撑预测，就不要选它——宁缺毋滥；
5. 每个段落都标注了「题型构成」与「加权热度」（案例题 2.0、多选 1.5、
   单选 1.0）。**同等命中次数下，出过案例题/多选题的段落优先级更高**，
   因为其单题分值更大；reason 中应说明这一点。

【科目】{subject}
【真题年份】{years}｜总题量 {total_questions}
【段落候选】
{paragraph_blocks}

【输出要求】
只输出 JSON，不要任何解释文字或 Markdown 围栏：
{{
  "predictions": [
    {{
      "ref": "P3",
      "topic": "具体知识点（一句话，可独立成题）",
      "knowledge_points": ["该段可考的具体事实/数字/条件"],
      "probability": "高|中|低",
      "reason": "结合该段历年命中情况与命题趋势说明理由",
      "confidence_score": 0.0
    }}
  ],
  "reasoning": "整体推理过程（150字内）",
  "study_tips": "针对这些段落的背诵与练习建议（150字内）"
}}

请给出 8-15 条，按可能性从高到低排列。"""


def paragraph_predict_prompt(
    cert_name: str,
    target_year: int,
    subject: str,
    years,
    total_questions: int,
    paragraph_blocks: str,
    n: int,
) -> str:
    """段落级预测提示词（ref 机制避免模型编造不存在的段落 ID）"""
    return PARAGRAPH_PREDICT_PROMPT.format(
        cert_name=cert_name,
        target_year=target_year,
        subject=subject,
        years=years,
        total_questions=total_questions,
        paragraph_blocks=paragraph_blocks,
        n=n,
    )


# ----------------------------------------------------------------------
# 真题复核
# ----------------------------------------------------------------------
REVIEW_ANALYSIS_PROMPT = """以下是{cert_label}考试的真题，缺少解析。请依据教材原文写出简洁解析。

【题目】{content}
【选项】{options}
【答案】{answer}
【教材原文（如有）】
{evidence}

要求：只输出解析正文，80-200字，不要标题、不要复述题目。"""


def review_analysis_prompt(
    cert_label: str, content: str, options: str, answer: str, evidence: str
) -> str:
    return REVIEW_ANALYSIS_PROMPT.format(
        cert_label=cert_label,
        content=content,
        options=options,
        answer=answer,
        evidence=evidence or "（未检索到教材原文）",
    )


REVIEW_INFER_ANSWER_PROMPT = """题目：{content}

选项：
{options}

请判断正确答案，只输出选项字母（如 A 或 ABE）。"""


def review_infer_answer_prompt(content: str, options: str) -> str:
    return REVIEW_INFER_ANSWER_PROMPT.format(content=content, options=options)
