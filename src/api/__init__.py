# src/api/__init__.py
"""
Web 层（FastAPI）

对外提供：
  - REST 接口（自动生成 /docs 交互文档）
  - 轻量 Web 页面（Jinja2 + 原生 JS，无需 npm 构建）

启动：
    python -m src.api.app            # 默认 127.0.0.1:8000
    python -m src.api.app --port 8080 --reload
"""

from src.api.app import app, create_app  # noqa: F401

__all__ = ["app", "create_app"]
