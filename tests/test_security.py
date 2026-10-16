r"""
API 鉴权层测试

覆盖 `src/api/security.py` 的核心行为：
  1. 未配置令牌时**完全向后兼容**（/api/* 可匿名访问）；
  2. 配置令牌后，/api/* 与 /docs 必须携带有效令牌，否则 401；
  3. Bearer 与 X-API-Key 两种携带方式都支持；
  4. 错误令牌被拒绝；
  5. 速率限制超限返回 429；
  6. 页面与静态资源始终公开（否则无法打开页面填令牌）；
  7. 启动守卫：非本机地址 + 无令牌 → 拒绝启动。

运行：
    .\.venv\Scripts\python.exe tests\test_security.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 用独立的测试数据根，避免污染 data/
_DATA = Path(os.environ.get("SEC_TEST_DATA", ROOT / "_sec_test_data"))
_DATA.mkdir(parents=True, exist_ok=True)
os.environ["EXAM_AGENT_DATA"] = str(_DATA)

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.api.security import assert_safe_bind, install_security  # noqa: E402

client = TestClient(create_app())

TOKEN = "test-token-abcdefghijklmnopqrstuvwxyz"


def _clear_env():
    for k in ("API_AUTH_TOKEN", "API_RATE_LIMIT", "API_PROTECT_DOCS", "ALLOW_INSECURE"):
        os.environ.pop(k, None)


def test_no_token_is_open():
    """未配置令牌：/api/* 匿名可访问（向后兼容）"""
    _clear_env()
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    print("✅ test_no_token_is_open")


def test_token_required_when_configured():
    """配置令牌后：无令牌访问 /api/* 返回 401"""
    _clear_env()
    os.environ["API_AUTH_TOKEN"] = TOKEN
    r = client.get("/api/health")
    assert r.status_code == 401, r.text
    assert "WWW-Authenticate" in r.headers
    _clear_env()
    print("✅ test_token_required_when_configured")


def test_bearer_and_api_key_headers():
    """正确令牌：Bearer 与 X-API-Key 均可通过"""
    _clear_env()
    os.environ["API_AUTH_TOKEN"] = TOKEN
    r1 = client.get("/api/health", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r1.status_code == 200, r1.text
    r2 = client.get("/api/health", headers={"X-API-Key": TOKEN})
    assert r2.status_code == 200, r2.text
    _clear_env()
    print("✅ test_bearer_and_api_key_headers")


def test_wrong_token_rejected():
    """错误令牌被拒绝"""
    _clear_env()
    os.environ["API_AUTH_TOKEN"] = TOKEN
    r = client.get("/api/health", headers={"Authorization": "Bearer wrong-token"})
    assert r.status_code == 401, r.text
    _clear_env()
    print("✅ test_wrong_token_rejected")


def test_docs_protected_by_default():
    """/docs 默认随令牌一起保护；API_PROTECT_DOCS=0 可放开"""
    _clear_env()
    os.environ["API_AUTH_TOKEN"] = TOKEN
    assert client.get("/docs").status_code == 401
    os.environ["API_PROTECT_DOCS"] = "0"
    assert client.get("/docs").status_code == 200
    _clear_env()
    print("✅ test_docs_protected_by_default")


def test_root_page_always_public():
    """页面与静态资源始终公开（否则无法打开页面填令牌）"""
    _clear_env()
    os.environ["API_AUTH_TOKEN"] = TOKEN
    assert client.get("/").status_code == 200
    _clear_env()
    print("✅ test_root_page_always_public")


def test_rate_limit_returns_429():
    """速率限制：超过阈值返回 429"""
    _clear_env()
    os.environ["API_AUTH_TOKEN"] = TOKEN
    os.environ["API_RATE_LIMIT"] = "5"
    h = {"Authorization": f"Bearer {TOKEN}"}
    codes = [client.get("/api/health", headers=h).status_code for _ in range(8)]
    assert 429 in codes, codes
    assert codes.count(200) <= 5, codes
    _clear_env()
    print("✅ test_rate_limit_returns_429")


def test_safe_bind_guard():
    """启动守卫：非本机 + 无令牌 → 拒绝；有令牌或本机 → 通过"""
    _clear_env()
    assert assert_safe_bind("127.0.0.1") is None
    assert assert_safe_bind("0.0.0.0") is not None
    os.environ["API_AUTH_TOKEN"] = TOKEN
    assert assert_safe_bind("0.0.0.0") is None
    _clear_env()
    os.environ["ALLOW_INSECURE"] = "1"
    assert assert_safe_bind("0.0.0.0") is None
    _clear_env()
    print("✅ test_safe_bind_guard")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = failed = 0
    print("=" * 66)
    print(f"运行 {len(tests)} 个鉴权测试")
    print("=" * 66)
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    print("=" * 66)
    print(f"鉴权测试：通过 {passed} / {len(tests)}，失败 {failed}")
    print("=" * 66)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
