# src/loaders/rag/vector_store.py
"""
教材向量库（Chroma 持久化）

修复的旧问题：
  1. `from config import CHROMA_PERSIST_DIRECTORY, COLLECTION_NAME`
     —— config 中并无这两个名字，模块 ImportError，向量检索从未可用；
  2. 只接受 {title, content} 的旧版章节 JSON，无法承载新的分块元数据；
  3. 没有"已存在则复用"的加载路径，且无法区分"集合不存在"与"加载失败"。

设计要点（经济性）：
  - embedding 用本地 sentence-transformers，CPU 推理，零 API 费用；
  - 首次使用才下载模型，可用 HF_ENDPOINT 走国内镜像；
  - 模型不可用时由上层降级为关键词检索（BM25 本身已很强），
    不会让整条链路失败。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import Config

# 必须在导入 sentence-transformers 之前设置镜像端点
os.environ.setdefault("HF_ENDPOINT", Config.HF_ENDPOINT)


class TextbookVectorStore:
    """按「证书/科目」分集合的教材向量库"""

    def __init__(
        self,
        certificate_id: str = "yijian",
        subject_id: str = "management",
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.certificate_id = certificate_id
        self.subject_id = subject_id
        # 每个「证书/科目」独立集合，避免跨证书、跨科目召回串味
        self.collection_name = collection_name or (
            f"{Config.COLLECTION_NAME}_{certificate_id}_{subject_id}"
        )
        self.persist_dir = persist_dir or Config.CHROMA_PERSIST_DIRECTORY
        self._embeddings = None
        self.vector_store = None

    # ---------------- embeddings ----------------
    @property
    def embeddings(self):
        if self._embeddings is None:
            from langchain_community.embeddings import HuggingFaceEmbeddings

            self._embeddings = HuggingFaceEmbeddings(
                model_name=Config.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    # ---------------- 构建 ----------------
    def build(
        self,
        chunks: Optional[List[Dict[str, Any]]] = None,
        force_rebuild: bool = False,
    ):
        """
        从教材分块构建向量库；chunks 为 None 时自动读取该证书/科目的 chunks.json。
        返回构建好的 store；无数据时返回 None。
        """
        from langchain_chroma import Chroma
        from langchain_core.documents import Document

        if chunks is None:
            chunks = self._load_chunk_records()
        if not chunks:
            print("❌ 没有教材分块数据，请先执行 build（教材分块）")
            return None

        if force_rebuild:
            self.reset()

        docs: List[Document] = []
        for rec in chunks:
            content = rec.get("content") or ""
            if len(content) < 20:
                continue
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "certificate_id": rec.get("certificate_id", self.certificate_id),
                        "subject_id": rec.get("subject_id", self.subject_id),
                        "chapter": rec.get("chapter", ""),
                        "section": rec.get("section", ""),
                        "subsection": rec.get("subsection", ""),
                        "breadcrumb": rec.get("breadcrumb", ""),
                        "chunk_index": rec.get("chunk_index", 0),
                        "source": rec.get("source", ""),
                    },
                )
            )
        if not docs:
            print("❌ 分块内容过短，无可用文档")
            return None

        print(f"🚀 构建向量库 {self.collection_name}（{len(docs)} 块）...")
        self.vector_store = Chroma.from_documents(
            documents=docs,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
            collection_metadata={"hnsw:space": "cosine"},
        )
        try:
            count = self.vector_store._collection.count()
            print(f"✅ 向量库构建完成，共 {count} 个向量 -> {self.persist_dir}")
        except Exception:  # noqa: BLE001
            print(f"✅ 向量库构建完成 -> {self.persist_dir}")
        return self.vector_store

    def _load_chunk_records(self) -> List[Dict[str, Any]]:
        from src.loaders.textbook_loader import load_chunks

        return load_chunks(self.certificate_id, self.subject_id)

    # ---------------- 加载 ----------------
    def load_if_exists(self, require_non_empty: bool = True):
        """
        加载已存在的集合；不存在（或为空）时返回 None。

        旧实现没有这个方法，调用方只能 try/except 包 Chroma()，
        既无法区分"集合不存在"与"加载失败"，也容易拿到空库。
        """
        if not Path(self.persist_dir).exists():
            return None
        try:
            from langchain_chroma import Chroma

            store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings,
                collection_name=self.collection_name,
            )
            if require_non_empty:
                try:
                    count = store._collection.count()
                except Exception:  # noqa: BLE001
                    count = 0
                if count == 0:
                    return None
            self.vector_store = store
            return store
        except Exception as exc:  # noqa: BLE001
            print(f"  ℹ️ 向量库加载失败：{exc}")
            return None

    def reset(self) -> None:
        """删除本集合的持久化目录"""
        if Path(self.persist_dir).exists():
            shutil.rmtree(self.persist_dir, ignore_errors=True)
            print("🧹 已清理旧向量库")

    # ---------------- 检索 ----------------
    def search(self, query: str, k: int = 5):
        store = self.vector_store or self.load_if_exists()
        if store is None:
            return []
        results = store.similarity_search_with_score(query, k=k)
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "distance": float(score),
            }
            for doc, score in results
        ]


def build_textbook_vector_store(
    certificate_id: str = "yijian",
    subject_id: str = "management",
    force_rebuild: bool = False,
):
    """便捷入口"""
    store = TextbookVectorStore(certificate_id, subject_id)
    store.build(force_rebuild=force_rebuild)
    return store
