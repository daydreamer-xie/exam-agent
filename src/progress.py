# src/progress.py
"""
用户与学习进度追踪（本地 JSON 存储）

为什么用 JSON 而不是数据库：
  - 单机单用户/小团队场景，数据量在 MB 级以内，JSON 完全够用；
  - 零额外依赖、便于用户直接查看与备份（甚至可以手改）；
  - 与项目其它数据（分块/题库都是 JSON）保持一致的心智模型。
  写入统一走「读-改-写 + 原子替换」，避免中途失败留下半个文件。

核心概念
--------
user       一个学习者（含目标证书/科目、每日可学时长、考试日期）
lesson     一个「章」的学习单元（由教材章节目录自动生成）
progress   某用户在某 lesson 上的状态（未开始/学习中/已完成 + 掌握度 + 用时）
event      学习事件流水（答题、完成章节…），用于趋势与连续打卡

设计要点
--------
- **章节即课程**：lesson 直接从教材分块的章节目录生成，
  这样"学习进度"与"检索/计划"用的是同一套章节体系，不会各说各话。
- **掌握度来源可追溯**：测评产生的章节正确率会写入 progress.mastery，
  学习计划再据此分配时间，形成闭环。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402

_LOCK = threading.RLock()


# ----------------------------------------------------------------------
# 目录与原子读写
# ----------------------------------------------------------------------
def _users_dir() -> Path:
    d = Path(Config.DATA_DIR) / "users"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _user_path(user_id: str) -> Path:
    return _users_dir() / f"{user_id}.json"


def _atomic_write(path: Path, payload: Any) -> None:
    """
    原子写入：先写临时文件再替换。

    直接覆盖写若中途失败（磁盘满/进程被杀）会留下截断的 JSON，
    下次读取直接解析失败、整份用户数据不可用。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------
@dataclass
class Lesson:
    """一个学习单元（对应教材的一章）"""

    id: str
    title: str
    chapter: str
    order: int = 0
    # 该章在教材中的分块数，用于粗略估计工作量
    chunk_count: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProgressRecord:
    """某用户在某 lesson 上的进度"""

    lesson_id: str
    status: str = "not_started"      # not_started / in_progress / done
    mastery: Optional[float] = None  # 0~1，来自测评或自评
    minutes_spent: int = 0
    attempts: int = 0                # 该章相关题目作答次数
    correct: int = 0
    updated_at: str = field(default_factory=_now)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UserProfile:
    id: str
    name: str
    certificate: str = "yijian"
    subject: str = "management"
    daily_hours: float = 2.0
    exam_date: Optional[str] = None   # YYYY-MM-DD
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    lessons: List[Dict[str, Any]] = field(default_factory=list)
    progress: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    # ---------------- 派生指标 ----------------
    @property
    def total_lessons(self) -> int:
        return len(self.lessons)

    @property
    def done_lessons(self) -> int:
        return sum(
            1
            for lesson in self.lessons
            if (self.progress.get(lesson["id"]) or {}).get("status") == "done"
        )

    @property
    def completion(self) -> float:
        return self.done_lessons / self.total_lessons if self.total_lessons else 0.0

    @property
    def total_minutes(self) -> int:
        return sum(int(p.get("minutes_spent", 0)) for p in self.progress.values())

    @property
    def days_to_exam(self) -> Optional[int]:
        if not self.exam_date:
            return None
        try:
            d = datetime.strptime(self.exam_date, "%Y-%m-%d").date()
        except ValueError:
            return None
        return (d - date.today()).days

    def recent_streak(self) -> int:
        """
        连续学习天数（从今天往前数）。

        只依据 events 里的日期去重，因此一天内多次学习算 1 天。
        """
        days = sorted(
            {e.get("date") for e in self.events if e.get("date")}, reverse=True
        )
        if not days:
            return 0
        streak = 0
        cursor = date.today()
        for d in days:
            try:
                cur = datetime.strptime(d, "%Y-%m-%d").date()
            except ValueError:
                continue
            if cur == cursor:
                streak += 1
                cursor -= timedelta(days=1)
            elif cur < cursor:
                break
        return streak

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.update(
            {
                "total_lessons": self.total_lessons,
                "done_lessons": self.done_lessons,
                "completion": round(self.completion, 4),
                "total_minutes": self.total_minutes,
                "days_to_exam": self.days_to_exam,
                "streak": self.recent_streak(),
            }
        )
        return data


# ----------------------------------------------------------------------
# 课程生成
# ----------------------------------------------------------------------
def build_lessons(certificate_id: str, subject_id: str) -> List[Dict[str, Any]]:
    """
    由教材章节目录生成 lesson 列表。

    直接复用 `predictor.chapter_catalog`（与预测/检索同一套章节），
    保证"进度、检索、计划"三处说的章节是同一个东西。
    """
    try:
        from src.agents.predictor import chapter_catalog
        from src.loaders.textbook_loader import load_chunks

        catalog = chapter_catalog(certificate_id, subject_id)
        chunks = load_chunks(certificate_id, subject_id)
    except Exception:  # noqa: BLE001
        return []

    counts: Dict[str, int] = {}
    for rec in chunks:
        ch = (rec.get("chapter") or "").strip()
        if ch:
            counts[ch] = counts.get(ch, 0) + 1

    lessons: List[Dict[str, Any]] = []
    for i, title in enumerate(catalog, 1):
        lessons.append(
            Lesson(
                id=f"L{i:03d}",
                title=title,
                chapter=title,
                order=i,
                chunk_count=counts.get(title, 0),
            ).as_dict()
        )
    return lessons


# ----------------------------------------------------------------------
# 用户仓储
# ----------------------------------------------------------------------
class UserStore:
    """用户的增删改查（JSON 文件，带锁与原子写）"""

    # ---------------- 读 ----------------
    def list_users(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for path in sorted(_users_dir().glob("*.json")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                out.append(self._summary(data))
            except (json.JSONDecodeError, OSError):
                continue
        return out

    def get(self, user_id: str) -> Optional[UserProfile]:
        path = _user_path(user_id)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
        return UserProfile(
            id=data["id"],
            name=data.get("name", data["id"]),
            certificate=data.get("certificate", "yijian"),
            subject=data.get("subject", "management"),
            daily_hours=float(data.get("daily_hours", 2.0)),
            exam_date=data.get("exam_date"),
            created_at=data.get("created_at", _now()),
            updated_at=data.get("updated_at", _now()),
            lessons=data.get("lessons", []),
            progress=data.get("progress", {}),
            events=data.get("events", []),
        )

    def _summary(self, data: Dict[str, Any]) -> Dict[str, Any]:
        lessons = data.get("lessons", [])
        progress = data.get("progress", {})
        done = sum(
            1 for lesson in lessons
            if (progress.get(lesson["id"]) or {}).get("status") == "done"
        )
        total = len(lessons)
        return {
            "id": data["id"],
            "name": data.get("name", data["id"]),
            "certificate": data.get("certificate", "yijian"),
            "subject": data.get("subject", "management"),
            "completion": round(done / total, 4) if total else 0.0,
            "done_lessons": done,
            "total_lessons": total,
            "exam_date": data.get("exam_date"),
        }

    def save(self, user: UserProfile) -> UserProfile:
        with _LOCK:
            user.updated_at = _now()
            _atomic_write(_user_path(user.id), user.as_dict())
        return user

    # ---------------- 写 ----------------
    def create(
        self,
        name: str,
        certificate: str,
        subject: str,
        daily_hours: float = 2.0,
        exam_date: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> UserProfile:
        from src.certificates import resolve

        cert, subj = resolve(certificate, subject)
        uid = user_id or uuid.uuid4().hex[:12]
        if _user_path(uid).exists():
            raise ValueError(f"用户已存在：{uid}")
        user = UserProfile(
            id=uid,
            name=name or uid,
            certificate=cert.id,
            subject=subj.id,
            daily_hours=daily_hours,
            exam_date=exam_date,
            lessons=build_lessons(cert.id, subj.id),
        )
        if not user.lessons:
            # 该科目还没有教材数据：仍然建用户，但提示课程为空
            pass
        return self.save(user)

    def delete(self, user_id: str) -> bool:
        path = _user_path(user_id)
        if not path.exists():
            return False
        try:
            path.unlink()
            return True
        except OSError:
            return False

    def update_profile(
        self,
        user_id: str,
        daily_hours: Optional[float] = None,
        exam_date: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Optional[UserProfile]:
        user = self.get(user_id)
        if user is None:
            return None
        if name:
            user.name = name
        if daily_hours is not None:
            user.daily_hours = float(daily_hours)
        if exam_date is not None:
            user.exam_date = exam_date or None
        return self.save(user)

    def switch_subject(
        self, user_id: str, certificate: str, subject: str
    ) -> Optional[UserProfile]:
        """切换目标证书/科目，并按新章节重建 lesson（保留已有进度）"""
        from src.certificates import resolve

        user = self.get(user_id)
        if user is None:
            return None
        cert, subj = resolve(certificate, subject)
        user.certificate = cert.id
        user.subject = subj.id
        user.lessons = build_lessons(cert.id, subj.id)
        # 进度按 lesson_id 保留；不存在的 lesson 记录留着不碍事，
        # 便于用户切回去时找回原进度。
        return self.save(user)

    # ---------------- 进度 ----------------
    def update_progress(
        self,
        user_id: str,
        lesson_id: str,
        status: Optional[str] = None,
        minutes: int = 0,
        mastery: Optional[float] = None,
        correct: Optional[int] = None,
        attempts: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        user = self.get(user_id)
        if user is None:
            return None
        valid_ids = {lesson["id"] for lesson in user.lessons}
        if lesson_id not in valid_ids:
            raise ValueError(
                f"未知的 lesson_id: {lesson_id}（可用：{sorted(valid_ids)[:5]}…）"
            )
        if status is not None and status not in (
            "not_started", "in_progress", "done"
        ):
            raise ValueError("status 只能是 not_started / in_progress / done")

        rec = ProgressRecord(**{
            **ProgressRecord(lesson_id=lesson_id).as_dict(),
            **(user.progress.get(lesson_id) or {}),
        })
        if status is not None:
            rec.status = status
        if minutes:
            rec.minutes_spent += int(minutes)
        if mastery is not None:
            rec.mastery = max(0.0, min(1.0, float(mastery)))
        if correct is not None:
            rec.correct = int(correct)
        if attempts is not None:
            rec.attempts = int(attempts)
        rec.updated_at = _now()

        user.progress[lesson_id] = rec.as_dict()

        # 记录学习事件（用于连续打卡与趋势）
        if minutes or status or attempts:
            user.events.append(
                {
                    "date": date.today().isoformat(),
                    "at": _now(),
                    "lesson_id": lesson_id,
                    "status": rec.status,
                    "minutes": int(minutes or 0),
                }
            )
            # 事件只保留最近 2000 条，避免文件无限增长
            if len(user.events) > 2000:
                user.events = user.events[-2000:]

        self.save(user)
        return rec.as_dict()

    def apply_evaluation(
        self, user_id: str, evaluation: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        把测评结果落成章节掌握度，形成"测评 → 进度 → 计划"闭环。

        只更新有作答的章节，未测到的章节保持原值（不覆盖为 0）。
        """
        user = self.get(user_id)
        if user is None:
            return None
        by_chapter: Dict[str, List[bool]] = {}
        for d in evaluation.get("details") or []:
            ch = (d.get("chapter") or "").strip()
            if ch:
                by_chapter.setdefault(ch, []).append(bool(d.get("is_correct")))

        # 章节标题 → lesson_id
        title_to_lesson = {lesson["chapter"]: lesson["id"] for lesson in user.lessons}
        updated: List[str] = []
        for ch, results in by_chapter.items():
            lid = title_to_lesson.get(ch)
            if not lid:
                continue
            mastery = sum(1 for r in results if r) / len(results)
            self.update_progress(
                user_id,
                lid,
                status="in_progress",
                mastery=mastery,
                correct=sum(1 for r in results if r),
                attempts=len(results),
            )
            updated.append(lid)
        return {"updated_lessons": updated, "chapters": list(by_chapter)}


store = UserStore()
