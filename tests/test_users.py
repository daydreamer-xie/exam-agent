r"""
用户 / 学习进度 / SSE 流式问答 测试

覆盖：
  1. 证书类型扩充（软考/教资/会计/医卫/公考/监理）与"新证书可直接上传资料"
  2. 用户建档、课程清单自动生成、进度更新、测评→掌握度闭环、科目切换
  3. SSE 流式问答的事件序列与真流式（多个 delta 帧）
  4. 页面关键元素与 CORS（直接双击打开 HTML 的 file:// 场景）

数据准备：构建到 ``_user_test_data``，测完自动清理，不触碰 data/。

运行：
    .\.venv\Scripts\python.exe tests\test_users.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_DATA = Path(os.environ.get("USER_TEST_DATA", ROOT / "_user_test_data"))


def _prepare_data() -> None:
    """
    构建一份独立的测试数据库。

    ⚠️ 必须**先建好数据根目录**再调用 `migrate_legacy_layout()`：
    `migrate` 只负责把旧布局的文件复制过来，不会创建父目录；
    若根目录不存在，随后的 `build_library` 写文件时会因为缺少 `data/`
    而抛 FileNotFoundError（实测踩到过，且换目录时才开始复现）。
    """
    # 每次运行前清掉上次遗留的用户数据，保证测试**可重复运行**：
    # 用例里用固定的 user_id="tester"，若不清理，第二次运行会在
    # 「创建用户」一步撞到"用户已存在"而失败（旧版本正是如此）。
    users_dir = _DATA / "users"
    if users_dir.exists():
        shutil.rmtree(users_dir, ignore_errors=True)

    marker = _DATA / "yijian" / "management" / "processed" / "textbook" / "chunks.json"
    if marker.exists():
        return
    _DATA.mkdir(parents=True, exist_ok=True)
    os.environ["EXAM_AGENT_DATA"] = str(_DATA)
    from src.library import build_library, migrate_legacy_layout

    migrate_legacy_layout()
    build_library("一建")


_prepare_data()
os.environ["EXAM_AGENT_DATA"] = str(_DATA)

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import app  # noqa: E402

client = TestClient(app)

# 鉴权启用后测试客户端需携带令牌（从 .env 读取，与运行时一致）
from pathlib import Path as _Path  # noqa: E402
from dotenv import load_dotenv as _load_dotenv  # noqa: E402

_load_dotenv(_Path(__file__).resolve().parents[1] / ".env", override=False)
_TOKEN = os.getenv("API_AUTH_TOKEN")
if _TOKEN:
    client.headers.update({"Authorization": f"Bearer {_TOKEN}"})

_HEALTH = client.get("/api/health").json()
LLM = bool(_HEALTH.get("llm_ready"))


def _parse_sse(body: str):
    """把 SSE 文本解析成 [(event, data)] 列表"""
    events = []
    for frame in body.split("\n\n"):
        if not frame.strip():
            continue
        name, data = None, ""
        for line in frame.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if name:
            try:
                events.append((name, json.loads(data)))
            except json.JSONDecodeError:
                events.append((name, data))
    return events


# ======================================================================
# 1. 证书扩充
# ======================================================================
def test_certificates_expanded():
    certs = client.get("/api/certificates").json()
    ids = {c["id"] for c in certs}
    assert len(certs) >= 10, f"证书数量不足：{len(certs)}"
    for want in ("ruankao", "jiaoshi", "kuaiji", "yishi", "gongwu", "jianli"):
        assert want in ids, f"缺少证书 {want}；现有 {sorted(ids)}"
    # 每个证书都要有科目，否则前端下拉是空的
    for c in certs:
        assert c["subjects"], f"{c['id']} 没有科目"
        for s in c["subjects"]:
            assert s["id"] and s["name"], (c["id"], s)
    print(f"✅ test_certificates_expanded（{len(certs)} 个证书）")


def test_new_certificate_accepts_upload_and_builds():
    """新证书无需改代码即可上传并建库（目录自动创建）"""
    raw = _DATA / "yijian" / "management" / "raw" / "textbook"
    sample = next(raw.glob("*.docx"), None)
    assert sample is not None, "缺少可复用样本"
    blob = sample.read_bytes()
    r = client.post(
        "/api/ingest",
        files={"files": (sample.name, blob, "application/octet-stream")},
        data={
            "certificate": "软考",
            "subject": "高项",
            "kind": "textbook",
            "rebuild": "true",
        },
    )
    assert r.status_code == 200, r.text[:300]
    ing = r.json()
    assert (ing.get("chunks") or 0) > 0, ing
    # 建库后该科目应出现在 status 中
    rows = client.get("/api/status").json()
    assert any(x["certificate_id"] == "ruankao" and x["subject_id"] == "gaoxiang"
               for x in rows), [x["subject_id"] for x in rows]
    print("✅ test_new_certificate_accepts_upload_and_builds")


def test_unknown_certificate_lists_all_options():
    r = client.post("/api/retrieve", json={
        "certificate": "不存在的证书", "subject": "管理", "query": "x",
    })
    assert r.status_code == 400
    assert "软考" in r.text or "ruankao" in r.text, r.text[:200]
    print("✅ test_unknown_certificate_lists_all_options")


# ======================================================================
# 2. 用户与进度
# ======================================================================
def test_create_user_generates_lessons():
    r = client.post("/api/users", json={
        "name": "测试学员", "certificate": "一建", "subject": "管理",
        "daily_hours": 3, "exam_date": "2027-09-19", "user_id": "tester",
    })
    assert r.status_code == 200, r.text[:300]
    u = r.json()
    # 课程清单来自教材章节目录（管理 10 章）
    assert len(u["lessons"]) == 10, len(u.get("lessons", []))
    assert "completion" in u and u["total_lessons"] == 10
    assert u["days_to_exam"] and u["days_to_exam"] > 0
    # 重复 id 必须拒绝（否则会静默覆盖别人的进度）
    r2 = client.post("/api/users", json={"name": "x", "user_id": "tester"})
    assert r2.status_code == 400, r2.status_code
    print("✅ test_create_user_generates_lessons")


def test_progress_update_and_validation():
    u = client.get("/api/users/tester").json()
    lid = u["lessons"][0]["id"]
    r = client.post("/api/users/tester/progress", json={
        "lesson_id": lid, "status": "done", "minutes": 45, "mastery": 0.8,
    })
    assert r.status_code == 200, r.text[:200]
    rec = r.json()
    assert rec["status"] == "done" and rec["minutes_spent"] == 45
    assert rec["mastery"] == 0.8

    # 未知 lesson / 非法 status
    assert client.post("/api/users/tester/progress", json={
        "lesson_id": "L999", "status": "done",
    }).status_code == 400
    assert client.post("/api/users/tester/progress", json={
        "lesson_id": lid, "status": "bad",
    }).status_code == 422

    p = client.get("/api/users/tester/progress").json()
    assert p["completion"] == 0.1, p["completion"]
    assert p["streak"] >= 1, p["streak"]
    assert all("status" in x for x in p["lessons"])
    print("✅ test_progress_update_and_validation")


def test_profile_update_and_404():
    r = client.patch("/api/users/tester", json={
        "daily_hours": 4, "exam_date": "2027-10-01",
    })
    assert r.status_code == 200 and r.json()["daily_hours"] == 4
    assert client.get("/api/users/nobody").status_code == 404
    assert client.patch("/api/users/nobody", json={}).status_code == 404
    print("✅ test_profile_update_and_404")


def test_evaluation_closes_the_loop_into_progress():
    """测评结果要能落成章节掌握度（测评 → 进度 → 计划 闭环）"""
    from src.agents.evaluator import UserEvaluator
    from src.certificates import resolve

    cert, subj = resolve("一建", "管理")
    ev = UserEvaluator(cert, subj, seed=42)
    qs = ev.generate_test(12, strategy="stratified")
    client.post("/api/evaluate/submit", json={
        "certificate": "一建", "subject": "管理",
        "answers": [
            {"question_uid": q["_uid"],
             "user_answer": (q["answer"] if i % 2 == 0 else "X")}
            for i, q in enumerate(qs)
        ],
    })
    r = client.post("/api/users/tester/progress/from-evaluation",
                    json={"use_saved": True})
    assert r.status_code == 200, r.text[:200]
    assert r.json()["updated_lessons"], r.json()

    p = client.get("/api/users/tester/progress").json()
    with_mastery = [x for x in p["lessons"] if x["mastery"] is not None]
    assert with_mastery, "掌握度未落库"
    # 半对半错 -> 掌握度应在 0~1 之间而不是 0 或 1
    assert all(0.0 <= x["mastery"] <= 1.0 for x in with_mastery)
    print(f"✅ test_evaluation_closes_the_loop_into_progress"
          f"（{len(with_mastery)} 章掌握度）")


def test_switch_subject_rebuilds_lessons():
    r = client.post("/api/users/tester/switch-subject", json={
        "certificate": "软考", "subject": "高项",
    })
    assert r.status_code == 200, r.text[:200]
    assert r.json()["lessons"], "切换后课程清单不应为空"
    assert r.json()["certificate"] == "ruankao"
    print("✅ test_switch_subject_rebuilds_lessons")


def test_progress_without_evaluation_reports_404():
    client.post("/api/users", json={
        "name": "空学员", "certificate": "一建", "subject": "法规",
        "user_id": "empty_user",
    })
    r = client.post("/api/users/empty_user/progress/from-evaluation",
                    json={"use_saved": True})
    assert r.status_code == 404, r.status_code
    print("✅ test_progress_without_evaluation_reports_404")


# ======================================================================
# 3. SSE 流式问答
# ======================================================================
def test_sse_evidence_mode_streams_events():
    with client.stream("POST", "/api/ask/stream", json={
        "certificate": "一建", "subject": "管理",
        "question": "网络计划的关键线路如何确定？", "top_k": 3, "use_llm": False,
    }) as resp:
        assert resp.status_code == 200, resp.status_code
        assert "text/event-stream" in resp.headers.get("content-type", "")
        body = "".join(resp.iter_text())

    events = _parse_sse(body)
    names = [n for n, _ in events]
    assert "meta" in names and "delta" in names and "done" in names, names
    meta = next(d for n, d in events if n == "meta")
    assert meta["citations"], meta
    answer = "".join(d.get("text", "") for n, d in events if n == "delta")
    assert len(answer) > 20, len(answer)
    print("✅ test_sse_evidence_mode_streams_events")


def test_sse_llm_is_really_incremental():
    """
    有 Key 时必须是**真流式**：delta 帧数明显大于 1。

    若实现退化成"先取完整回答再一次性 yield"，帧数会是 1，
    前端就失去流式体验（用户仍要等十几秒）。
    """
    if not LLM:
        print("⏭️  跳过（未配置大模型 Key）")
        return
    with client.stream("POST", "/api/ask/stream", json={
        "certificate": "一建", "subject": "管理",
        "question": "根据表1.1-1，机场项目的最低资本金比例是多少？", "top_k": 4,
    }) as resp:
        body = "".join(resp.iter_text())
    events = _parse_sse(body)
    deltas = [d for n, d in events if n == "delta"]
    assert len(deltas) >= 3, f"delta 帧数仅 {len(deltas)}，未真正流式"
    text = "".join(d.get("text", "") for d in deltas)
    assert "25" in text, text[:150]
    print(f"✅ test_sse_llm_is_really_incremental（{len(deltas)} 个 delta 帧）")


def test_sse_no_evidence_still_terminates():
    """
    无依据时也必须走完 meta/delta/done，前端才不会一直转圈。

    注意查询词的选取：BM25 只要**任一词元**在库中出现就会返回该文档，
    因此"量子纠缠在工程索赔中的应用"仍会命中（低分）。这里用两个
    在中文语料中几乎不可能出现的无意义串，才能真正触发"零召回"。
    """
    with client.stream("POST", "/api/ask/stream", json={
        "certificate": "一建", "subject": "管理",
        "question": "zzqqxx vvyyww", "top_k": 3, "use_llm": False,
    }) as resp:
        body = "".join(resp.iter_text())
    events = _parse_sse(body)
    names = [n for n, _ in events]
    assert "done" in names, names
    meta = next(d for n, d in events if n == "meta")
    assert meta["grounded"] is False, meta
    # 拒答时也要给出可读文本，而不是空白
    answer = "".join(d.get("text", "") for n, d in events if n == "delta")
    assert "未检索到" in answer or "未找到" in answer, answer
    print("✅ test_sse_no_evidence_still_terminates")


def test_sse_missing_data_returns_409():
    r = client.post("/api/ask/stream", json={
        "certificate": "一建", "subject": "通信", "question": "x", "use_llm": False,
    })
    assert r.status_code == 409, r.status_code
    print("✅ test_sse_missing_data_returns_409")


# ======================================================================
# 4. 页面与 CORS（直接双击打开 HTML 的场景）
# ======================================================================
def test_page_handles_file_protocol():
    """
    页面必须能应对 file:// 打开：内置 API 地址设置与明确指引。
    这正是用户看到的 "Failed to parse URL from /api/status" 的修复点。
    """
    html = client.get("/").text
    assert "apiBaseInput" in html, "缺少 API 地址输入框"
    assert "apiBaseSave" in html
    assert "Failed to parse URL" in html, "缺少针对该报错的说明文案"
    assert "API_BASE" in html, "缺少可配置的 API 基址变量"
    assert "askStream" in html, "缺少流式开关"
    assert "学习进度" in html, "缺少进度页"
    print("✅ test_page_handles_file_protocol")


def test_cors_allows_null_origin_for_file_protocol():
    """file:// 打开时浏览器 Origin 为 null，预检必须放行"""
    r = client.options("/api/status", headers={
        "Origin": "null",
        "Access-Control-Request-Method": "GET",
    })
    assert r.status_code in (200, 204), r.status_code
    allow = r.headers.get("access-control-allow-origin")
    assert allow in ("*", "null"), allow
    print("✅ test_cors_allows_null_origin_for_file_protocol")


def test_subject_ready_flags_help_empty_dropdown():
    """status 必须能告诉前端哪些科目有数据，避免选了空科目干瞪眼"""
    rows = client.get("/api/status").json()
    assert rows, "status 不应为空"
    for x in rows:
        assert "certificate_id" in x and "subject_id" in x, x
        assert x["chunks"] >= 0 and x["questions"] >= 0
    print("✅ test_subject_ready_flags_help_empty_dropdown")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n用户/进度/流式测试：通过 {passed} / {len(tests)}，失败 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
