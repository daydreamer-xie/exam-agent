# src/llm.py
"""
大模型调用层

集中解决旧代码里散落的几个问题：
  1. 每处各自 `Config.get_llm_client()`，无重试、无超时控制；
  2. 预测/计划的返回是**字符串**，下游 `predictions.get("predictions")` 拿到 str
     后静默失败（旧 planner 即如此），预测 JSON 从未被真正解析；
  3. 重复调用相同 prompt 全额付费，浪费（经济性）。

本模块提供：
  - `LLMClient.complete()`：带指数退避重试、超时、可选的本地缓存；
  - `LLMClient.complete_json()`：在 complete 基础上做健壮的 JSON 解析
    （剥离 ```json 围栏、截断修复、按大括号配平提取），解析失败返回 None
    而不是把字符串往上抛；
  - 缓存 key = sha256(model + messages + temperature)，落在 data/.cache。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402


@dataclass
class LLMUsage:
    """令牌用量累计（用于成本核算）"""

    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failures: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "calls": self.calls,
            "cached": self.cached,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "failures": self.failures,
        }


# ----------------------------------------------------------------------
# JSON 解析：大模型输出经常不是干净 JSON
# ----------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def extract_json(text: str) -> Optional[Any]:
    """
    从模型输出中稳健地提取 JSON。

    依次尝试：
      1. 直接 json.loads；
      2. 去掉 ```json 代码围栏后解析；
      3. 按括号配平扫描出第一个完整对象/数组；
      4. 截断修复（补齐未闭合的 } / ]）。
    """
    if not text:
        return None
    text = text.strip()

    def _try(s: str) -> Optional[Any]:
        try:
            return json.loads(s)
        except (json.JSONDecodeError, TypeError):
            return None

    result = _try(text)
    if result is not None:
        return result

    fence = _FENCE_RE.search(text)
    if fence:
        result = _try(fence.group(1))
        if result is not None:
            return result

    # 按括号配平提取
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start < 0:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    result = _try(candidate)
                    if result is not None:
                        return result
                    break

    # 截断修复：从第一个 { 或 [ 开始，统计未闭合的括号并补齐
    start = min(
        (i for i in (text.find("{"), text.find("[")) if i >= 0),
        default=-1,
    )
    if start >= 0:
        body = text[start:]
        depth_brace = depth_bracket = 0
        in_str = False
        esc = False
        for ch in body:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace -= 1
            elif ch == "[":
                depth_bracket += 1
            elif ch == "]":
                depth_bracket -= 1
        if in_str:
            body += '"'
        # 数组先闭合，再闭合对象（与常见嵌套顺序一致）
        fixed = body + "]" * max(depth_bracket, 0) + "}" * max(depth_brace, 0)
        # 去掉尾随逗号（如 {"a":1,} 或 [1,2,]）
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        result = _try(fixed)
        if result is not None:
            return result
    return None


# ----------------------------------------------------------------------
# 客户端
# ----------------------------------------------------------------------
class LLMClient:
    """带重试、超时、缓存与用量统计的大模型客户端"""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        enable_cache: Optional[bool] = None,
    ):
        self._client = None
        self.usage = LLMUsage()
        self.enable_cache = (
            Config.ENABLE_LLM_CACHE if enable_cache is None else enable_cache
        )
        self.cache_dir = Path(cache_dir or Config.CACHE_DIR)
        # 同步路由跑在线程池里，缓存与用量计数都会被并发读写，
        # 因此这里显式加锁，避免"读到半个 JSON"与计数丢失。
        self._cache_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        if self.enable_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def client(self):
        if self._client is None:
            self._client = Config.get_llm_client()
        return self._client

    def _bump(self, **deltas: int) -> None:
        """线程安全地累加用量计数"""
        with self._usage_lock:
            for name, delta in deltas.items():
                setattr(self.usage, name, getattr(self.usage, name) + delta)

    # ---------------- 缓存 ----------------
    def _cache_key(self, payload: Dict[str, Any]) -> str:
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_read(self, key: str) -> Optional[str]:
        if not self.enable_cache:
            return None
        path = self.cache_dir / f"{key}.json"
        with self._cache_lock:
            if not path.exists():
                return None
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = json.load(f).get("content")
            except (json.JSONDecodeError, OSError):
                return None
            if content is not None:
                # 命中即刷新访问时间，使淘汰策略成为真正的 LRU
                # （按 mtime 排序删除最久未使用者）。
                try:
                    os.utime(path, None)
                except OSError:
                    pass
            return content

    def _cache_write(self, key: str, content: str, meta: Dict[str, Any]) -> None:
        if not self.enable_cache:
            return
        path = self.cache_dir / f"{key}.json"
        with self._cache_lock:
            try:
                tmp = path.with_suffix(".json.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"content": content, "meta": meta}, f, ensure_ascii=False)
                # 原子替换：并发读方永远不会看到写了一半的文件。
                os.replace(tmp, path)
            except OSError:
                return
            self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        """
        缓存文件数超过上限时，按「最近最少使用」淘汰最旧的文件。

        为什么需要：缓存目录此前只增不减，长期运行会堆积大量过期条目
        （prompt 微调后旧 key 永远不会再命中），既占磁盘也拖慢目录遍历。
        """
        limit = Config.LLM_CACHE_MAX_FILES
        if not limit or limit <= 0:
            return
        try:
            files = list(self.cache_dir.glob("*.json"))
        except OSError:
            return
        if len(files) <= limit:
            return
        try:
            files.sort(key=lambda p: p.stat().st_mtime)
        except OSError:
            return
        # 多删一点，避免每次写入都触发一轮扫描
        for stale in files[: len(files) - limit]:
            try:
                stale.unlink()
            except OSError:
                pass

    # ---------------- 调用 ----------------
    def complete(
        self,
        prompt: str,
        system: str = "你是一位专业的中文考试备考助手。",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: Optional[int] = None,
        use_cache: bool = True,
    ) -> str:
        """单轮补全，失败时指数退避重试；返回空串表示彻底失败。"""
        temperature = Config.TEMPERATURE if temperature is None else temperature
        max_tokens = Config.MAX_TOKENS if max_tokens is None else max_tokens
        retries = Config.LLM_MAX_RETRIES if retries is None else retries

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        payload = {
            "model": Config.MODEL_NAME,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        key = self._cache_key(payload)

        if use_cache:
            cached = self._cache_read(key)
            if cached is not None:
                self._bump(cached=1)
                return cached

        last_error: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(**payload)
                content = response.choices[0].message.content or ""
                self._bump(calls=1)
                usage = getattr(response, "usage", None)
                if usage is not None:
                    self._bump(
                        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    )
                if use_cache and content:
                    self._cache_write(
                        key, content, {"model": Config.MODEL_NAME, "prompt": prompt[:200]}
                    )
                return content
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self._bump(failures=1)
                if attempt < retries:
                    sleep_s = min(2 ** attempt, 8)
                    print(f"  ⚠️ 大模型调用失败（第 {attempt+1} 次），{sleep_s}s 后重试：{exc}")
                    time.sleep(sleep_s)

        print(f"  ❌ 大模型调用最终失败：{last_error}")
        return ""

    def stream(
        self,
        prompt: str,
        system: str = "你是一位专业的中文考试备考助手。",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        """
        流式补全，逐段 yield 文本增量（供 Web 层的 SSE 推送使用）。

        与 `complete` 的差异：
          - **不走缓存**：流式内容在首个 token 到达前无法确定是否命中缓存，
            强行缓存会把"半个结果"写进去；问答场景对重复请求也不敏感。
          - 仍然累计 token 用量，便于成本核算。
        失败时抛出异常，由调用方决定降级为证据摘要还是报错。
        """
        temperature = Config.TEMPERATURE if temperature is None else temperature
        max_tokens = Config.MAX_TOKENS if max_tokens is None else max_tokens

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        stream = self.client.chat.completions.create(
            model=Config.MODEL_NAME,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        self._bump(calls=1)
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = getattr(choices[0], "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    yield piece
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                self._bump(
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                )

    def complete_json(
        self,
        prompt: str,
        system: str = "你是一位专业的中文考试备考助手。",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: Optional[int] = None,
    ) -> Optional[Any]:
        """
        要求模型输出 JSON，并稳健解析。

        解析失败时返回 None（调用方据此走降级路径），
        绝不会把"字符串形式的 JSON"当对象返回 —— 那正是旧 planner 静默失效的原因。
        """
        raw = self.complete(
            prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
        )
        if not raw:
            return None
        parsed = extract_json(raw)
        if parsed is None:
            print("  ⚠️ 大模型返回内容无法解析为 JSON，已降级")
        return parsed


_default_client: Optional[LLMClient] = None
_default_client_lock = threading.Lock()


def get_llm() -> LLMClient:
    """进程内共享的默认客户端（缓存与用量统计才有意义）"""
    global _default_client
    if _default_client is None:
        with _default_client_lock:
            if _default_client is None:  # 双重检查，避免并发构造多个实例
                _default_client = LLMClient()
    return _default_client
