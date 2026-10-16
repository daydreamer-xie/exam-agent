# src/api/security.py
"""
API 鉴权与访问控制层

解决的问题：`/api/*` 此前**没有任何鉴权**。一旦服务被暴露到本机之外
（例如误用 `--host 0.0.0.0` 或部署到公网），任何人都能调用
`/api/ask`、`/api/predict` 等接口，**消耗你的大模型额度**（即"Key 被刷用"），
或通过 `/api/ingest` 写入文件、读取 `/api/status` 泄露数据规模。

本模块提供三层防护：

1. **访问令牌（Bearer / X-API-Key）**
   设置 `API_AUTH_TOKEN` 后，除页面与静态资源外的所有路径
   （含 `/api/*`、`/docs`、`/openapi.json`）都要求携带令牌；
   用 `hmac.compare_digest` 做**常量时间**比较，避免时序侧信道。

2. **速率限制**
   按客户端 IP 的滑动窗口计数，超限返回 429。
   设置了令牌时默认 120 次/分钟（可用 `API_RATE_LIMIT` 调整，0=关闭），
   用于遏制暴力猜测令牌与异常高频调用。

3. **安全绑定守卫**
   `assert_safe_bind()` 在启动时校验：若监听非回环地址却没配令牌，
   直接拒绝启动（除非显式 `ALLOW_INSECURE=1`），从源头避免"裸奔"。

设计取舍：令牌未配置时行为**完全向后兼容**（本地开发无需令牌），
因此既有测试与本地用法不受影响；只有主动配置令牌才会启用强制鉴权。
"""

from __future__ import annotations

import hmac
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 页面与静态资源始终公开：
# 页面本身不含数据，且用户必须能打开它才能填写访问令牌。
_PUBLIC_EXACT = {"/", "/favicon.ico"}
_PUBLIC_PREFIXES = ("/static",)
# 文档路径：默认在配置了令牌时一并保护（可通过 API_PROTECT_DOCS=0 放开）
_DOC_PATHS = {"/docs", "/openapi.json", "/redoc"}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def auth_token() -> str:
    """当前配置的访问令牌（空串表示未启用鉴权）"""
    return os.getenv("API_AUTH_TOKEN", "").strip()


def _rate_limit() -> int:
    """
    每分钟每 IP 的请求上限。

    未显式配置时：设置了令牌则默认 120（开启保护），未设置则默认 0（关闭，
    保持本地开发与测试的零配置体验）。
    """
    raw = os.getenv("API_RATE_LIMIT")
    if raw is None:
        return 120 if auth_token() else 0
    try:
        return max(int(raw), 0)
    except ValueError:
        return 0


def _protect_docs() -> bool:
    return _env_bool("API_PROTECT_DOCS", bool(auth_token()))


def is_loopback(host: str) -> bool:
    """判断监听地址是否仅限本机（TestClient 的 testclient 也视为本机）"""
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def assert_safe_bind(host: str) -> Optional[str]:
    """
    启动前校验绑定安全性，返回错误信息（None 表示通过）。

    规则：监听非回环地址时必须配置令牌；否则任何人可访问并消耗 API 额度。
    确需无令牌对外暴露时，设 `ALLOW_INSECURE=1` 显式放行。
    """
    if is_loopback(host) or auth_token():
        return None
    if _env_bool("ALLOW_INSECURE", False):
        print(
            f"⚠️  已按 ALLOW_INSECURE=1 在 {host} 上无令牌启动。"
            f"任何能访问该地址的人都会消耗你的大模型额度，请自行确认网络边界。"
        )
        return None
    return (
        f"❌ 拒绝启动：即将监听 {host}（非本机地址），但未配置访问令牌。\n"
        f"   这会让任何人都能调用 /api/* 并消耗你的大模型额度。\n"
        f"   请任选其一：\n"
        f"     1) 设置令牌：在 .env 中写入 API_AUTH_TOKEN=<随机长字符串>\n"
        f"       生成示例：python -c \"import secrets;print(secrets.token_urlsafe(32))\"\n"
        f"     2) 仅本机使用：改用 --host 127.0.0.1\n"
        f"     3) 明确接受风险：设置 ALLOW_INSECURE=1 后重试"
    )


class RateLimiter:
    """按 key（客户端 IP）的滑动窗口计数，线程安全。"""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._hits: Dict[str, List[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            arr = [t for t in self._hits.get(key, []) if now - t < self.window]
            if len(arr) >= self.limit:
                self._hits[key] = arr
                return False
            arr.append(now)
            self._hits[key] = arr
            # 简单清理，避免长期运行下 key 无限累积
            if len(self._hits) > 10000:
                for k in [k for k, v in self._hits.items() if not v]:
                    self._hits.pop(k, None)
            return True


def _extract_token(request: Request) -> str:
    """从 Authorization: Bearer 或 X-API-Key 头中取令牌"""
    auth = request.headers.get("authorization", "")
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        # 兼容直接放裸令牌的写法
        if len(parts) == 1:
            return parts[0].strip()
    return request.headers.get("x-api-key", "").strip()


def _is_public(path: str, protect_docs: bool) -> bool:
    if path in _PUBLIC_EXACT or any(path.startswith(p) for p in _PUBLIC_PREFIXES):
        return True
    if path in _DOC_PATHS and not protect_docs:
        return True
    return False


def install_security(app: FastAPI) -> None:
    """把鉴权、速率限制中间件与 OpenAPI 安全方案挂到应用上"""
    limiter = RateLimiter(_rate_limit())

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        path = request.url.path
        token = auth_token()  # 每次请求读取，便于运行期切换（测试友好）
        protect_docs = _protect_docs()
        public = _is_public(path, protect_docs)

        if not public:
            limiter.limit = _rate_limit()  # 动态生效，无需重启
            client = request.client.host if request.client else "unknown"
            if not limiter.allow(client):
                return JSONResponse(
                    status_code=429,
                    content={"detail": "请求过于频繁，请稍后再试"},
                    headers={"Retry-After": str(int(limiter.window))},
                )

        if token and not public:
            provided = _extract_token(request)
            # compare_digest：常量时间比较，避免通过响应耗时逐字节猜令牌
            if not provided or not hmac.compare_digest(provided, token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "未授权：缺少或无效的访问令牌"},
                    headers={"WWW-Authenticate": "Bearer"},
                )

        return await call_next(request)

    # 在 /docs 里显示 Authorize 按钮，方便带令牌调试
    if auth_token():
        from fastapi.openapi.utils import get_openapi

        def custom_openapi():
            if app.openapi_schema:
                return app.openapi_schema
            schema = get_openapi(
                title=app.title,
                version=app.version,
                description=app.description,
                routes=app.routes,
            )
            components = schema.setdefault("components", {})
            components.setdefault("securitySchemes", {})["BearerAuth"] = {
                "type": "http",
                "scheme": "bearer",
            }
            schema["security"] = [{"BearerAuth": []}]
            app.openapi_schema = schema
            return schema

        app.openapi = custom_openapi  # type: ignore[assignment]
