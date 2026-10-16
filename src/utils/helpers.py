# src/utils/helpers.py
"""
通用工具函数

历史上 `save_json` / `load_json` 在本模块与 `src/agents/base.py` 各有一份，
口径不一致（打印文案、返回类型不同），容易出现"改一处漏一处"。

为消除重复，这里改为**转发到 base 的单一实现**：
  - `save_json` 复用 `src.agents.base.save_json`（返回写入路径）；
  - `load_json` / `truncate_text` 仅在此处使用，保留实现。

新代码请优先直接从 `src.agents.base` 导入 `save_json`。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agents.base import save_json  # noqa: E402,F401  单一实现，转发导出


def load_json(input_path: str):
    """加载 JSON 文件（UTF-8）"""
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def truncate_text(text: str, max_length: int = 100) -> str:
    """截断文本"""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
