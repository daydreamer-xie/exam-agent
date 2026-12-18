# src/graph/checkpoint.py
"""
检查点（Checkpoint）与运行记录

LangGraph 的 checkpointer 解决三件事：
  1. **断点续跑**：节点执行到一半失败/进程退出，下次可从最后一个成功节点恢复；
  2. **人工介入（Human-in-the-loop）**：节点内 `interrupt()` 挂起，把控制权交给用户，
     用户提交输入后从挂起点恢复，而不是从头重跑；
  3. **审计回放**：每个超步（super-step）都落一个检查点，可查看执行历史。

后端选择：
  - `sqlite`（默认，跨进程持久化，适合生产/本地服务）；
  - `memory`（进程内，测试或一次性运行用，退出即丢）；
  - `auto`：优先 sqlite，缺少 `langgraph-checkpoint-sqlite` 时退回 memory。
    —— 降级而不是崩溃，保证未安装可选依赖时核心链路仍可用。

⚠️ 一个容易忽略的事实：LangGraph 在执行节点前会先写检查点。
   若图在节点内 `interrupt()`，恢复时**该节点会从头重新执行**，
   因此 interrupt 之前的代码必须具备确定性（例如抽题要固定随机种子），
   否则恢复后看到的题目与挂起时展示的题目可能不是同一套。
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402


class CheckpointManager:
    """检查点后端与运行记录的薄封装"""

    def __init__(
        self,
        kind: str = "auto",
        path: Optional[str] = None,
    ):
        self.kind = (kind or "auto").lower()
        self.path = str(path or Config.GRAPH_CHECKPOINT_PATH)
        self._conn = None
        self._closed = False
        self._write_lock = threading.Lock()
        self.saver = self._build_saver()

    # ------------------------------------------------------------------
    # 后端构建
    # ------------------------------------------------------------------
    def _build_saver(self):
        if self.kind in ("auto", "sqlite"):
            try:
                import sqlite3

                from langgraph.checkpoint.sqlite import SqliteSaver

                p = Path(self.path)
                p.parent.mkdir(parents=True, exist_ok=True)
                # check_same_thread=False：FastAPI 同步路由在线程池中执行，
                # 连接会被不同线程使用；SqliteSaver 内部自带锁 + WAL，
                # 能保证并发读写安全。
                self._conn = sqlite3.connect(str(p), check_same_thread=False)
                saver = SqliteSaver(self._conn)
                self.kind = "sqlite"
                return saver
            except ImportError as exc:
                if self.kind == "sqlite":
                    raise RuntimeError(
                        "未安装 langgraph-checkpoint-sqlite，无法使用 SQLite 检查点。"
                        "请执行 pip install langgraph-checkpoint-sqlite，"
                        "或改用 kind='memory'。"
                    ) from exc
                self.kind = "memory"

        from langgraph.checkpoint.memory import InMemorySaver

        self.kind = "memory"
        return InMemorySaver()

    def close(self) -> None:
        """释放 SQLite 连接（进程退出或切换后端时调用）"""
        if self._closed:
            return
        self._closed = True
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None

    # ------------------------------------------------------------------
    # 运行记录（审计）
    # ------------------------------------------------------------------
    @staticmethod
    def run_record_path(thread_id: str) -> Path:
        safe = "".join(c for c in str(thread_id) if c.isalnum() or c in "-_.") or "run"
        return Path(Config.GRAPH_RUN_DIR) / f"{safe}.json"

    @classmethod
    def save_run_record(cls, thread_id: str, record: Dict[str, Any]) -> str:
        """
        原子写入运行记录（先写临时文件再 os.replace）。

        与项目内用户数据的落盘策略一致：中途失败不会留下半截 JSON。
        """
        path = cls.run_record_path(thread_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with cls._lock_for(path):
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp, path)
        return str(path)

    @classmethod
    def load_run_record(cls, thread_id: str) -> Optional[Dict[str, Any]]:
        path = cls.run_record_path(thread_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    # 同一进程内多线程写同一 thread 记录时串行化
    _locks: Dict[str, threading.Lock] = {}
    _locks_guard = threading.Lock()

    @classmethod
    def _lock_for(cls, path: Path) -> threading.Lock:
        key = str(path)
        with cls._locks_guard:
            lock = cls._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                cls._locks[key] = lock
            return lock
