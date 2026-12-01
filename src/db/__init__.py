# src/db/__init__.py
"""
备考数据库（SQLite）

把「教材段落 + 历年真题 + 真题→段落归因」落成关系型数据库，
使预测可以下沉到**段落**粒度，而不是停在章节级。

模块划分：
  schema.py      建表与连接（WAL、外键、Row 工厂）
  builder.py     从 raw 文档构建库（教材段落、真题、归因）
  repository.py  面向预测的查询（段落热度矩阵、段落上下文、命中真题）
"""

from src.db.schema import connect, ensure_schema, db_path, reset_scope  # noqa: F401

__all__ = ["connect", "ensure_schema", "db_path", "reset_scope"]
