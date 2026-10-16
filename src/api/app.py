# src/api/app.py
"""
FastAPI 应用

组装顺序：路由 -> 静态资源 -> 页面 -> 异常处理 -> 启动脚本。

若干刻意的选择：
  1. **页面与 API 同源**：页面用原生 fetch 调同服务的 /api/*，
     不引入前端构建链（Node/Vite），部署只需一个进程。
  2. **统一异常出口**：未捕获异常返回结构化 JSON 而不是 HTML 堆栈，
     便于前端提示与排查。
  3. **`/docs` 保留**：FastAPI 自带交互文档，本身就是可用的调试界面。
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402
from src.api.routes import API_VERSION, router  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

DESCRIPTION = """
考证智能备考系统的 Web 接口。

**能力**
- 教材检索：BM25 + 向量 + RRF 融合，带章节出处与图表类型标记
- 教材问答：严格限定在检索到的证据内，证据不足时明确说明而非猜测
- 考点预测：在官方教材范围内推理，每个考点附教材原文依据
- 水平测评：抽题、评分、章节级薄弱点归因
- 学习计划：按「预测热度 × 掌握度缺口」分配时间并生成可执行计划
- 文档入库：上传多格式文档（含扫描件 OCR）并重建数据库

**常用约定**
- `certificate` / `subject` 接受 id、全称或简称（`yijian` / `一建` / `一级建造师`）
- 需要大模型的接口在未配置 Key 时返回 503，并提示可改用 `use_llm=false`
"""


def create_app() -> FastAPI:
    app = FastAPI(
        title="考证智能备考系统 API",
        description=DESCRIPTION,
        version=API_VERSION,
        docs_url="/docs",
        redoc_url=None,
    )

    # ---------------- 鉴权与访问控制 ----------------
    # ⚠️ 必须在 CORS 之前安装：Starlette 中**后添加的中间件更靠外层**，
    # 只有让 CORS 在最外层，401/429 这些由鉴权层提前返回的响应才会带上
    # CORS 头；否则浏览器只会看到一个不含详情的跨源错误，无法提示"令牌无效"。
    from src.api.security import install_security

    install_security(app)

    # ---------------- CORS ----------------
    # 为什么需要：用户很可能**直接双击打开** src/api/templates/index.html
    # （file:// 协议）。此时浏览器把页面源当作 `null`，对 /api/* 的跨源
    # 请求会被 CORS 拦住；而且相对地址 /api/status 在 file:// 下根本无法解析，
    # 浏览器会直接报 "Failed to parse URL from /api/status"。
    # 本服务定位为本地工具，因此默认放开跨源；如需收紧可用环境变量指定来源。
    from fastapi.middleware.cors import CORSMiddleware

    origins_env = os.getenv("API_CORS_ORIGINS", "").strip()
    allow_origins = (
        [o.strip() for o in origins_env.split(",") if o.strip()]
        if origins_env
        else ["*"]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,  # 与 allow_origins=["*"] 搭配时必须为 False
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------------- API ----------------
    app.include_router(router, prefix="/api")
    # 用户与进度单独挂载，便于单独演进/关闭
    from src.api.routes_users import router as users_router

    app.include_router(users_router, prefix="/api")

    # ---------------- 静态资源 ----------------
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    templates = (
        Jinja2Templates(directory=str(TEMPLATES_DIR)) if TEMPLATES_DIR.exists() else None
    )

    # ---------------- 页面 ----------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index(request: Request):
        if templates is None:
            return HTMLResponse(
                "<h1>考证智能备考系统</h1>"
                "<p>Web 页面未安装。接口文档见 <a href='/docs'>/docs</a></p>"
            )
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "version": API_VERSION,
                "llm_ready": Config.has_llm_credentials(),
                "data_dir": Config.DATA_DIR,
            },
        )

    # ---------------- 异常出口 ----------------
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        """
        未捕获异常统一返回 JSON。

        默认行为会返回 HTML 堆栈，前端 fetch 解析会失败；
        这里保留错误信息（便于自助排查）但不暴露完整堆栈。
        """
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"服务器内部错误：{type(exc).__name__}: {exc}",
                "path": str(request.url.path),
            },
        )

    return app


app = create_app()


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="启动考证智能备考系统 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="代码变更自动重载（开发用）")
    args = parser.parse_args()

    # 安全守卫：监听非本机地址却无令牌时拒绝启动，避免额度被任意消耗
    from src.api.security import assert_safe_bind, auth_token

    problem = assert_safe_bind(args.host)
    if problem:
        print(problem)
        return 2

    print("=" * 70)
    print("🎓 考证智能备考系统 Web 服务")
    print("=" * 70)
    print(f"  接口文档 : http://{args.host}:{args.port}/docs")
    print(f"  Web 页面 : http://{args.host}:{args.port}/")
    print(f"  数据目录 : {Config.DATA_DIR}")
    print(f"  大模型   : {'已配置' if Config.has_llm_credentials() else '未配置（可用 use_llm=false）'}")
    print(f"  访问令牌 : {'已启用（/api/* 需携带令牌）' if auth_token() else '未启用（仅限本机使用）'}")
    print("=" * 70)

    uvicorn.run(
        "src.api.app:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
