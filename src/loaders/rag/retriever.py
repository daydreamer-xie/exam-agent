# src/loaders/rag/retriever.py
"""
混合检索器（向量 + 关键词 BM25 + RRF 融合）

旧实现的问题：
  1. `vector_store.py` 因 `from config import CHROMA_PERSIST_DIRECTORY` 直接
     ImportError，整条向量检索链路从未跑通（chroma 里 embeddings = 0）；
  2. 旧的"关键词检索"用 `re.findall(r'[\\u4e00-\\u9fa5a-zA-Z]+', query)` 把整句
     当成一个超长 token（如 "网络计划的关键线路怎么算"），再做 `if kw in combined`
     —— 几乎永远匹配不上，等于没有检索；
  3. 章节块过大（一章 46k 字符），检索粒度太粗。

本模块：
  - 中文分词：优先 jieba，缺失时退化为字符 bigram/trigram（无需联网或安装）；
  - 关键词路：标准 BM25（k1/b 可调），标题/章节名命中加权；
  - 向量路：Chroma + 本地 embedding（可选，模型缺失时自动降级）；
  - 融合：RRF（Reciprocal Rank Fusion），对两路排名做无参数融合，稳定、免调权重；
  - 过滤：按 certificate_id / subject_id（必选）与 chapter / section（可选）过滤，
    从根上避免不同证书、不同科目的知识串味。
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config import Config  # noqa: E402
from src.loaders.textbook_loader import load_chunks  # noqa: E402

# ----------------------------------------------------------------------
# 分词
# ----------------------------------------------------------------------
_JIEBA = None
_JIEBA_TRIED = False
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")

# 中文停用词：检索场景下区分度低，去掉可提升 BM25 精度
_STOPWORDS = frozenset(
    """的 了 和 是 在 有 与 及 或 也 都 而 但 并 就 这 那 其 之 为 以 于 对 从 到 被 把 让
    下列 关于 说法 正确 错误 的是 属于 包括 可以 应当 不得 一个 一种 进行 通过 由于 因此
    什么 哪些 哪项 如何 怎么 以下 该项 本题 请 说明 理由 简述 分别 以及 及其
    多少 时间 单位 数值 结果 计算""".split()
)


def _get_jieba():
    """惰性加载 jieba；未安装返回 None（不报错，走降级分词）"""
    global _JIEBA, _JIEBA_TRIED
    if not _JIEBA_TRIED:
        _JIEBA_TRIED = True
        try:
            import jieba  # type: ignore

            jieba.setLogLevel(60)
            _JIEBA = jieba
        except Exception:  # noqa: BLE001
            _JIEBA = None
    return _JIEBA


def tokenize(text: str, use_bigram_fallback: bool = True) -> List[str]:
    """
    中文友好的分词。

    有 jieba 用 jieba 精确模式；否则退化为中文单字 + bigram + trigram。
    bigram/trigram 能在无词典时保住大部分召回，代价是索引略大。
    """
    if not text:
        return []
    text = text.lower()
    tokens: List[str] = []

    jieba = _get_jieba()
    if jieba is not None:
        for tok in jieba.lcut(text):
            tok = tok.strip()
            if not tok:
                continue
            if _CJK_RE.search(tok):
                if len(tok) == 1:
                    tokens.append(tok)
                else:
                    tokens.append(tok)
                    # 长词补 bigram，缓解分词边界错误导致的漏召
                    if len(tok) >= 3:
                        tokens.extend(tok[i : i + 2] for i in range(len(tok) - 1))
            else:
                tokens.extend(m.group() for m in _TOKEN_RE.finditer(tok))
        return [t for t in tokens if t not in _STOPWORDS]

    for m in _TOKEN_RE.finditer(text):
        tokens.append(m.group())
    if use_bigram_fallback:
        for run in re.findall(r"[\u4e00-\u9fff]+", text):
            n = len(run)
            if n == 1:
                tokens.append(run)
                continue
            tokens.extend(run[i : i + 2] for i in range(n - 1))
            if n >= 3:
                tokens.extend(run[i : i + 3] for i in range(n - 2))
    return [t for t in tokens if t not in _STOPWORDS]


# ----------------------------------------------------------------------
# BM25
# ----------------------------------------------------------------------
class BM25Index:
    """
    纯 Python BM25（k1=1.5, b=0.75）。

    自己实现而非引入 rank_bm25：避免额外依赖，并便于把"标题/章节名命中"
    纳入字段权重 —— 这对教材检索准确率很关键。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, title_boost: float = 2.0):
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.doc_ids: List[str] = []
        self.doc_len: List[int] = []
        self.avg_len: float = 1.0
        self.df: Dict[str, int] = defaultdict(int)
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._id_to_idx: Dict[str, int] = {}
        self._n = 0
        # 同步路由跑在线程池里，索引会被并发读（检索）与写（增量入库），
        # 这里加可重入锁保证 postings/doc_len 的一致性。
        self._lock = threading.RLock()

    def add(self, doc_id: str, text: str, title_text: str = "", meta: Optional[Dict] = None):
        """新增一篇文档。已存在的 doc_id 会被跳过（幂等，避免重复计数）。"""
        with self._lock:
            if doc_id in self._id_to_idx:
                return self._id_to_idx[doc_id]
            idx = len(self.doc_ids)
            tokens = tokenize(text)
            title_tokens = tokenize(title_text) if title_text else []
            counts = Counter(tokens)
            # 标题词加权：命中章节名的文档在同类问题下应排更前
            for t in set(title_tokens):
                counts[t] = counts.get(t, 0) + self.title_boost
            self.doc_ids.append(doc_id)
            self.doc_len.append(max(len(tokens), 1))
            self._meta[doc_id] = meta or {}
            self._id_to_idx[doc_id] = idx
            for term, tf in counts.items():
                self.df[term] += 1
                self.postings[term].append((idx, tf))
            # 增量新增后 avg_len / n 会失真，这里即时修正，
            # 使得"finalize 之后继续 add"也能保持检索质量。
            self._n = len(self.doc_ids)
            self.avg_len = (sum(self.doc_len) / self._n) if self._n else 1.0
            return idx

    def add_many(self, docs: Iterable[Tuple[str, str, str, Dict]]) -> int:
        """
        批量新增，返回实际新增条数。

        每条为 (doc_id, text, title_text, meta)。批量场景只在末尾统一
        重算一次统计量，避免逐条重算 avg_len 的重复开销。
        """
        added = 0
        with self._lock:
            for doc_id, text, title_text, meta in docs:
                if doc_id in self._id_to_idx:
                    continue
                idx = len(self.doc_ids)
                tokens = tokenize(text)
                title_tokens = tokenize(title_text) if title_text else []
                counts = Counter(tokens)
                for t in set(title_tokens):
                    counts[t] = counts.get(t, 0) + self.title_boost
                self.doc_ids.append(doc_id)
                self.doc_len.append(max(len(tokens), 1))
                self._meta[doc_id] = meta or {}
                self._id_to_idx[doc_id] = idx
                for term, tf in counts.items():
                    self.df[term] += 1
                    self.postings[term].append((idx, tf))
                added += 1
            self._n = len(self.doc_ids)
            self.avg_len = (sum(self.doc_len) / self._n) if self._n else 1.0
        return added

    def finalize(self):
        with self._lock:
            n = len(self.doc_ids)
            self.avg_len = (sum(self.doc_len) / n) if n else 1.0
            self._n = n

    @property
    def n(self) -> int:
        return self._n

    def search(self, query: str, top_k: int = 30) -> List[Tuple[str, float]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        with self._lock:
            if not self.doc_ids:
                return []
            scores: Dict[int, float] = defaultdict(float)
            for term in set(q_tokens):
                posting = self.postings.get(term)
                if not posting:
                    continue
                df = self.df[term]
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                for doc_idx, tf in posting:
                    dl = self.doc_len[doc_idx]
                    denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                    scores[doc_idx] += idf * (tf * (self.k1 + 1)) / denom
            ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
            return [(self.doc_ids[i], s) for i, s in ranked]

    # ---------------- 持久化 ----------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "title_boost": self.title_boost,
            "doc_ids": self.doc_ids,
            "doc_len": self.doc_len,
            "avg_len": self.avg_len,
            "df": dict(self.df),
            "postings": {k: [list(x) for x in v] for k, v in self.postings.items()},
            "meta": self._meta,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        with open(path, "r", encoding="utf-8") as f:
            p = json.load(f)
        obj = cls(p["k1"], p["b"], p["title_boost"])
        obj.doc_ids = p["doc_ids"]
        obj.doc_len = p["doc_len"]
        obj.avg_len = p["avg_len"]
        obj.df = defaultdict(int, {k: int(v) for k, v in p["df"].items()})
        obj.postings = defaultdict(
            list, {k: [tuple(x) for x in v] for k, v in p["postings"].items()}
        )
        obj._meta = p["meta"]
        obj._n = len(obj.doc_ids)
        obj._id_to_idx = {doc_id: i for i, doc_id in enumerate(obj.doc_ids)}
        return obj


# ----------------------------------------------------------------------
# 检索器
# ----------------------------------------------------------------------
@dataclass
class RetrievalResult:
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str = "keyword"          # keyword / vector / hybrid
    keyword_score: float = 0.0
    vector_score: float = 0.0
    # 该块是否含表格/图片。回答时需要据此判断"是否必须结合原表/原图"，
    # 否则模型会把表格里零散的文字当成完整论述来引用。
    has_table: bool = False
    has_image: bool = False

    @property
    def needs_visual(self) -> bool:
        """该块是否依赖图表（回答时应附提醒）"""
        return self.has_table or self.has_image


def _rrf(rank: int, k: int) -> float:
    """Reciprocal Rank Fusion 的单路贡献"""
    return 1.0 / (k + rank + 1)


# 查询中指向表格/图片的线索，用于对含图表块做小幅加权
_TABLE_CUE_RE = re.compile(
    r"(表\s*\d|下表|如下表|表格|对比表|参数表|清单|数据表|计算表)"
)
_IMAGE_CUE_RE = re.compile(
    r"(图\s*\d|下图|如下图|图示|示意图|网络图|横道图|流程图|结构图|"
    r"直方图|排列图|因果图|控制图|散布图|组织图)"
)
# 图表类型加权：命中类型时把对应块排前（权重很小，避免压过语义相关性）
_TYPE_BOOST = 0.006


class HybridRetriever:
    """
    混合检索器。

        r = HybridRetriever("yijian", "management")
        hits = r.search("网络计划关键线路", top_k=5)
    """

    def __init__(
        self,
        certificate_id: str,
        subject_id: str,
        chunks: Optional[List[Dict[str, Any]]] = None,
        enable_vector: Optional[bool] = None,
    ):
        self.certificate_id = certificate_id
        self.subject_id = subject_id
        self.enable_vector = (
            Config.ENABLE_VECTOR_SEARCH if enable_vector is None else enable_vector
        )
        self.chunks: List[Dict[str, Any]] = (
            chunks if chunks is not None else load_chunks(certificate_id, subject_id)
        )
        self.chunk_by_id: Dict[str, Dict[str, Any]] = {}
        self.bm25 = BM25Index()
        self._vector_store = None
        self._vector_ready = False
        self._lookup_cache: Optional[Dict[Tuple[Any, Any], str]] = None
        # 保护 chunks / chunk_by_id / 反查表的一致性
        self._lock = threading.RLock()
        self._build_keyword_index()

    # ---------------- 索引 ----------------
    def _chunk_id(self, i: int) -> str:
        return f"{self.certificate_id}:{self.subject_id}:{i}"

    def _build_keyword_index(self) -> None:
        with self._lock:
            for i, rec in enumerate(self.chunks):
                cid = self._chunk_id(i)
                rec["_chunk_id"] = cid
                self.chunk_by_id[cid] = rec
                title = rec.get("breadcrumb") or rec.get("chapter") or ""
                body = rec.get("content", "") or ""
                self.bm25.add(cid, body, title_text=title, meta=rec)
            self.bm25.finalize()

    def extend_chunks(self, new_chunks: List[Dict[str, Any]]) -> int:
        """
        增量追加分块，避免为新数据重建整个 BM25 索引。

        返回实际新增的块数。同一位置若已存在相同 chunk_id 会被跳过，
        保证多次调用幂等（例如"每次 build 后追加新增章节"）。
        """
        if not new_chunks:
            return 0
        added = 0
        with self._lock:
            base = len(self.chunks)
            for offset, rec in enumerate(new_chunks):
                cid = self._chunk_id(base + offset)
                if cid in self.chunk_by_id:
                    continue
                rec["_chunk_id"] = cid
                self.chunks.append(rec)
                self.chunk_by_id[cid] = rec
                title = rec.get("breadcrumb") or rec.get("chapter") or ""
                body = rec.get("content", "") or ""
                self.bm25.add(cid, body, title_text=title, meta=rec)
                added += 1
            if added:
                self.bm25.finalize()
                # 反查表（供向量路使用）失效，下次访问时惰性重建
                self._lookup_cache = None
        return added

    # ---------------- 向量路 ----------------
    def _ensure_vector(self) -> bool:
        if self._vector_ready:
            return self._vector_store is not None
        self._vector_ready = True
        if not self.enable_vector:
            return False
        try:
            from src.loaders.rag.vector_store import TextbookVectorStore

            store = TextbookVectorStore()
            self._vector_store = store.load_if_exists()
        except Exception as exc:  # noqa: BLE001
            print(f"  ℹ️ 向量检索不可用，降级为关键词检索：{exc}")
            self._vector_store = None
        return self._vector_store is not None

    # ---------------- 检索 ----------------
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        candidates: Optional[int] = None,
        chapter: Optional[str] = None,
        section: Optional[str] = None,
    ) -> List[RetrievalResult]:
        # 读索引期间加锁，避免与 extend_chunks 的写入交叉导致读到半更新状态
        with self._lock:
            return self._search_impl(query, top_k, candidates, chapter, section)

    def _search_impl(
        self,
        query: str,
        top_k: Optional[int] = None,
        candidates: Optional[int] = None,
        chapter: Optional[str] = None,
        section: Optional[str] = None,
    ) -> List[RetrievalResult]:
        top_k = top_k or Config.RETRIEVAL_TOP_K
        candidates = candidates or Config.RETRIEVAL_CANDIDATES

        kw_hits = self.bm25.search(query, top_k=max(candidates, top_k))
        kw_hits = [
            (cid, s)
            for cid, s in kw_hits
            if self._passes_filter(self.chunk_by_id[cid], chapter, section)
        ]
        kw_scores = dict(kw_hits)

        vec_hits: List[Tuple[str, float]] = []
        if self._ensure_vector():
            vec_hits = self._vector_search(query, candidates, chapter, section)
        vec_scores = dict(vec_hits)

        # ---- RRF 融合 ----
        fused: Dict[str, float] = defaultdict(float)
        for rank, (cid, _) in enumerate(kw_hits):
            fused[cid] += _rrf(rank, Config.RRF_K)
        for rank, (cid, _) in enumerate(vec_hits):
            fused[cid] += _rrf(rank, Config.RRF_K)

        if not fused:
            return []

        # 查询指向表格/图片时，对相应类型的块做小幅加权，
        # 避免"见下表"这类问题的答案被纯文字段落挤掉。
        wants_table = bool(_TABLE_CUE_RE.search(query))
        wants_image = bool(_IMAGE_CUE_RE.search(query))

        max_kw = max(kw_scores.values()) if kw_scores else 1.0
        max_vec = max(vec_scores.values()) if vec_scores else 1.0

        results: List[RetrievalResult] = []
        for cid, score in sorted(fused.items(), key=lambda x: -x[1]):
            rec = self.chunk_by_id.get(cid, {})
            types = rec.get("block_types") or ["text"]
            has_table = bool(rec.get("has_table")) or "table" in types
            has_image = bool(rec.get("has_image")) or "image" in types
            if wants_table and has_table:
                score += _TYPE_BOOST
            if wants_image and has_image:
                score += _TYPE_BOOST
            in_kw = cid in kw_scores
            in_vec = cid in vec_scores
            source = "hybrid" if (in_kw and in_vec) else ("keyword" if in_kw else "vector")
            results.append(
                RetrievalResult(
                    chunk_id=cid,
                    content=rec.get("content", ""),
                    metadata={
                        k: rec.get(k)
                        for k in (
                            "chapter",
                            "section",
                            "subsection",
                            "breadcrumb",
                            "source",
                            "certificate_id",
                            "subject_id",
                            "block_types",
                        )
                    },
                    score=round(score, 6),
                    source=source,
                    keyword_score=(
                        round(kw_scores.get(cid, 0.0) / max_kw, 4) if max_kw else 0.0
                    ),
                    vector_score=(
                        round(vec_scores.get(cid, 0.0) / max_vec, 4) if max_vec else 0.0
                    ),
                    has_table=has_table,
                    has_image=has_image,
                )
            )
        # 加权重排后重新排序，再截断到 top_k
        results.sort(key=lambda r: -r.score)
        return results[:top_k]

    def _vector_search(
        self,
        query: str,
        candidates: int,
        chapter: Optional[str],
        section: Optional[str],
    ) -> List[Tuple[str, float]]:
        """向量检索：按元数据过滤后把命中的 chunk 映射回 chunk_id 排名"""
        try:
            where = {
                "$and": [
                    {"certificate_id": self.certificate_id},
                    {"subject_id": self.subject_id},
                ]
            }
            raw = self._vector_store.similarity_search_with_score(
                query, k=candidates, filter=where
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  ℹ️ 向量检索失败，仅用关键词路：{exc}")
            return []

        hits: List[Tuple[str, float]] = []
        for doc, distance in raw:
            meta = doc.metadata or {}
            key = (meta.get("chapter"), meta.get("chunk_index"))
            cid = self._index_lookup.get(key)
            if cid is None:
                continue
            rec = self.chunk_by_id.get(cid, {})
            if not self._passes_filter(rec, chapter, section):
                continue
            # chroma 返回距离：越小越相似，转成越大越好
            hits.append((cid, 1.0 / (1.0 + float(distance))))
        return hits

    def _passes_filter(
        self, rec: Dict[str, Any], chapter: Optional[str], section: Optional[str]
    ) -> bool:
        if chapter and chapter not in (rec.get("chapter") or ""):
            return False
        if section and section not in (rec.get("section") or ""):
            return False
        return True

    @property
    def _index_lookup(self) -> Dict[Tuple[Any, Any], str]:
        """(chapter, chunk_index) -> chunk_id，供向量路反查"""
        if self._lookup_cache is None:
            self._lookup_cache = {
                (r.get("chapter"), r.get("chunk_index")): r["_chunk_id"]
                for r in self.chunks
            }
        return self._lookup_cache

    # ---------------- 便捷方法 ----------------
    def search_text(self, query: str, top_k: int = 5, max_chars: int = 4000) -> str:
        """
        返回拼接好的上下文文本，受 max_chars 限制。
        保留出处标注，便于核验"在教材范围内"。
        """
        hits = self.search(query, top_k=top_k)
        parts: List[str] = []
        total = 0
        for i, h in enumerate(hits, 1):
            header = h.metadata.get("breadcrumb") or ""
            piece = f"[{i}] {header}\n{h.content}"
            if total + len(piece) > max_chars:
                break
            parts.append(piece)
            total += len(piece)
        return "\n\n".join(parts)


def build_simple_retriever(certificate_id: str = "yijian", subject_id: str = "management"):
    """向后兼容入口"""
    return HybridRetriever(certificate_id, subject_id)


# 旧类名保留，避免外部引用断裂
SimpleTextbookRetriever = HybridRetriever
