# src/agents/base.py
"""
Agent 公共基础设施

集中处理各 Agent 都会用到的事情，避免旧代码里到处重复且口径不一：
  - 读取某「证书/科目」的真题（优先复核版，其次结构化版）；
  - 统一的保存路径与落盘；
  - 统一的控制台小节标题。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402


def load_exam_questions(
    certificate_id: str,
    subject_id: str,
    prefer_reviewed: bool = True,
) -> List[Dict[str, Any]]:
    """
    读取真题数据。

    优先使用复核版 `questions_reviewed.json`，其次 `questions.json`；
    旧实现把复核结果写到 data/cleaned/ 而 evaluator 去读另一个路径，
    两者永远对不上（data/cleaned 一直是空的）。现在统一走 Config 的路径助手。
    """
    candidates: List[Path] = []
    if prefer_reviewed:
        candidates.append(Config.exam_reviewed_path(certificate_id, subject_id))
    candidates.append(Config.exam_questions_path(certificate_id, subject_id))

    for path in candidates:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data:
                    return data
            except (json.JSONDecodeError, OSError):
                continue
    return []


def save_json(data: Any, path: Path | str) -> str:
    """统一落盘：建父目录 + UTF-8 + 不转义中文"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(path)


def banner(title: str, width: int = 70) -> None:
    """统一的控制台标题"""
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def require_data(data: List[Any], what: str, hint: str = "") -> bool:
    """数据缺失时给出可执行的下一步提示"""
    if data:
        return True
    print(f"❌ 未找到{what}。{hint}")
    return False
