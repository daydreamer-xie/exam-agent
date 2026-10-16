# src/library.py
"""
备考数据库的构建与迁移（多证书分层）

职责：
1. layout —— 打印/检查当前数据库分层结构；
2. migrate —— 把历史扁平布局 data/raw/{教材,真题} 迁移到
   data/<certificate>/<subject>/raw/{textbook,exams}，并生成映射清单；
3. build —— 从 raw 构建 processed（教材分块 + 真题结构化）；
4. status —— 汇总每个「证书/科目」的数据完备度。

设计目标是幂等：重复执行不会产生重复文件，已存在且未变化的内容会跳过。
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config  # noqa: E402
from src.certificates import (  # noqa: E402
    Certificate,
    Subject,
    all_certificates,
    get_certificate,
    infer_from_filename,
    resolve,
)

_SUPPORTED_EXT = (".docx", ".doc", ".pdf", ".txt", ".md")
_INDEX_SUFFIX = "_index.txt"


def _legacy_dirs() -> Tuple[Path, Path]:
    """
    旧扁平布局目录。

    注意：旧布局恒在项目根的 data/raw 下，因此用 PROJECT_ROOT 推导，
    不能用 Config.RAW_DIR —— 后者会随 EXAM_AGENT_DATA 覆盖而漂移，
    从而把「新布局的教材目录」误判成「旧布局」。
    """
    legacy_root = Config.PROJECT_ROOT / "data" / "raw"
    return legacy_root / "教材", legacy_root / "真题"


@dataclass
class LibraryStatus:
    certificate: Certificate
    subject: Subject
    textbook_files: int = 0
    exam_files: int = 0
    chunks: int = 0
    questions: int = 0
    years: List[int] = field(default_factory=list)
    option_coverage: float = 0.0
    answer_coverage: float = 0.0

    def as_row(self) -> str:
        years = f"{min(self.years)}-{max(self.years)}" if self.years else "-"
        return (
            f"{self.certificate.short_name}/{self.subject.name:<4} "
            f"教材{self.textbook_files} 真题{self.exam_files} "
            f"块{self.chunks:>5} 题{self.questions:>4} "
            f"年份{years:<9} 选项{self.option_coverage:>6.1%} 答案{self.answer_coverage:>6.1%}"
        )


# ----------------------------------------------------------------------
# 迁移
# ----------------------------------------------------------------------
def migrate_legacy_layout(
    dry_run: bool = False, move: bool = False
) -> Dict[str, str]:
    """
    把旧的扁平布局迁移到多证书分层布局。

    move=False（默认）用「复制」，保留原文件，安全；
    move=True 则移动并清空旧目录（谨慎使用）。

    返回 {原路径: 新路径} 映射。
    """
    mapping: Dict[str, str] = {}
    legacy_textbook_dir, legacy_exam_dir = _legacy_dirs()
    if not legacy_textbook_dir.exists() and not legacy_exam_dir.exists():
        print("ℹ️ 未发现旧布局目录，无需迁移")
        return mapping

    targets = [
        (legacy_textbook_dir, Config.textbook_raw_dir, "textbook"),
        (legacy_exam_dir, Config.exam_raw_dir, "exams"),
    ]

    for legacy_dir, path_builder, kind in targets:
        if not legacy_dir.exists():
            continue
        print(f"\n📦 迁移 {legacy_dir}")
        for path in sorted(legacy_dir.iterdir()):
            if path.is_dir() or path.name.startswith("~$") or path.name.startswith("."):
                continue
            if path.suffix.lower() not in _SUPPORTED_EXT and not path.name.endswith(
                _INDEX_SUFFIX
            ):
                continue

            cert, subject = infer_from_filename(path.name)
            if cert is None or subject is None:
                print(f"  ⚠️ 无法推断证书/科目，跳过：{path.name}")
                continue

            dest_dir = Path(path_builder(cert.id, subject.id))
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / path.name

            if dest.exists() and dest.stat().st_size == path.stat().st_size:
                mapping[str(path)] = str(dest)
                continue

            if not dry_run:
                if move:
                    shutil.move(str(path), str(dest))
                else:
                    shutil.copy2(str(path), str(dest))
            mapping[str(path)] = str(dest)
            print(f"  ✅ {path.name} -> {cert.short_name}/{subject.name}/{kind}/")

    if not dry_run and mapping:
        migration_log = Path(Config.DATA_DIR) / "migration_map.json"
        migration_log.parent.mkdir(parents=True, exist_ok=True)
        with open(migration_log, "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)
        print(f"\n💾 迁移映射已保存：{migration_log}")
    return mapping


# ----------------------------------------------------------------------
# 构建
# ----------------------------------------------------------------------
def build_library(
    certificate: str,
    subject: Optional[str] = None,
    force: bool = False,
) -> List[LibraryStatus]:
    """构建指定证书（可指定科目）的教材分块与真题结构化数据"""
    cert = get_certificate(certificate)
    subjects = [cert.get_subject(subject)] if subject else list(cert.subjects)
    subjects = [s for s in subjects if s is not None]

    results: List[LibraryStatus] = []
    for subj in subjects:
        tb_dir = Config.textbook_raw_dir(cert.id, subj.id)
        ex_dir = Config.exam_raw_dir(cert.id, subj.id)
        if not tb_dir.exists() and not ex_dir.exists():
            continue

        print("\n" + "=" * 74)
        print(f"📚 构建 {cert.name} / {subj.name}")
        print("=" * 74)

        # ---- 教材分块 ----
        if tb_dir.exists() and any(tb_dir.iterdir()):
            from src.loaders.textbook_loader import build_textbook_chunks

            build_textbook_chunks(cert, subj, raw_dir=tb_dir)

        # ---- 真题结构化 ----
        if ex_dir.exists() and any(ex_dir.iterdir()):
            from src.loaders.exam_loader import process_all_exams

            process_all_exams(
                str(ex_dir),
                str(Config.subject_dir(cert.id, subj.id) / Config.LAYOUT_PROCESSED_EXAMS),
                certificate=cert,
                subject=subj,
            )

        results.append(scan_status(cert, subj))

    return results


# ----------------------------------------------------------------------
# 状态
# ----------------------------------------------------------------------
def _count_choice_stats(questions: List[Dict[str, Any]]) -> Tuple[float, float]:
    choice = [q for q in questions if q.get("type") in ("单选题", "多选题")]
    if not questions:
        return 0.0, 0.0
    opt = (sum(1 for q in choice if q.get("options")) / len(choice)) if choice else 1.0
    ans = sum(1 for q in questions if q.get("answer")) / len(questions)
    return opt, ans


def scan_status(cert: Certificate, subj: Subject) -> LibraryStatus:
    st = LibraryStatus(certificate=cert, subject=subj)

    tb_dir = Config.textbook_raw_dir(cert.id, subj.id)
    if tb_dir.exists():
        st.textbook_files = sum(
            1 for p in tb_dir.iterdir() if p.suffix.lower() in _SUPPORTED_EXT
        )

    ex_dir = Config.exam_raw_dir(cert.id, subj.id)
    if ex_dir.exists():
        st.exam_files = sum(
            1 for p in ex_dir.iterdir() if p.suffix.lower() in _SUPPORTED_EXT
        )

    chunks_path = Config.textbook_chunks_path(cert.id, subj.id)
    if chunks_path.exists():
        try:
            with open(chunks_path, "r", encoding="utf-8") as f:
                st.chunks = len(json.load(f))
        except (json.JSONDecodeError, OSError):
            st.chunks = 0

    q_path = Config.exam_questions_path(cert.id, subj.id)
    if q_path.exists():
        try:
            with open(q_path, "r", encoding="utf-8") as f:
                questions = json.load(f)
            st.questions = len(questions)
            st.years = sorted({q["year"] for q in questions if q.get("year")})
            st.option_coverage, st.answer_coverage = _count_choice_stats(questions)
        except (json.JSONDecodeError, OSError):
            pass

    return st


def library_status() -> List[LibraryStatus]:
    """扫描全部已登记的证书/科目，输出完备度"""
    rows: List[LibraryStatus] = []
    for cert in all_certificates():
        for subj in cert.subjects:
            st = scan_status(cert, subj)
            if st.textbook_files or st.exam_files or st.chunks or st.questions:
                rows.append(st)
    return rows


def print_status() -> None:
    rows = library_status()
    if not rows:
        print("ℹ️ 数据库为空。请先执行：python -m src.cli migrate 然后 build")
        return
    print("\n" + "=" * 96)
    print("📊 备考数据库状态")
    print("=" * 96)
    for st in rows:
        print("  " + st.as_row())
    print("=" * 96)
    total_q = sum(r.questions for r in rows)
    total_c = sum(r.chunks for r in rows)
    print(f"  合计：{len(rows)} 个证书/科目，教材块 {total_c}，真题 {total_q}")


def print_layout() -> None:
    """打印分层结构，便于确认分类是否正确"""
    print("\n" + "=" * 74)
    print("🗂️  数据分层结构  data/<证书>/<科目>/")
    print("=" * 74)
    data_root = Path(Config.DATA_DIR)
    if not data_root.exists():
        print("  （data/ 不存在）")
        return
    for cert in all_certificates():
        cert_dir = data_root / cert.id
        if not cert_dir.exists():
            continue
        print(f"\n📁 {cert.id}  （{cert.name}）")
        for subj in cert.subjects:
            subj_dir = cert_dir / subj.id
            if not subj_dir.exists():
                continue
            files = sorted(
                str(p.relative_to(subj_dir))
                for p in subj_dir.rglob("*")
                if p.is_file()
            )
            print(f"   ├─ {subj.id}（{subj.name}）：{len(files)} 个文件")
            for f in files[:6]:
                print(f"   │    {f}")
            if len(files) > 6:
                print(f"   │    … 其余 {len(files)-6} 个")
