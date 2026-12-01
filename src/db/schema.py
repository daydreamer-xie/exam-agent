# src/db/schema.py
"""
SQLite 题库库表结构

设计要点：
1. **段落是一等公民**：`paragraphs` 保存教材的每一个自然段（含表格/图片块），
   带章节层级与段内序号。预测、检索、答案溯源都以段落为最小单位。
2. **真题与段落多对多**：`question_paragraphs` 记录每道题命中的候选段落及
   打分/排名/证据片段，使「某题考的是教材哪一段」可复现、可审计。
3. **按证书+科目分区**：所有业务表都带 (certificate_id, subject_id)，
   单库多证书共存，查询始终带作用域，避免跨科目串数据。
4. 幂等：`reset_scope` 只清某个「证书/科目」的数据，不影响其他科目。
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import Config  # noqa: E402

SCHEMA_VERSION = 1

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- 源文件登记：用于判断是否需要重建（大小/时间/哈希）
CREATE TABLE IF NOT EXISTS documents (
    id              INTEGER PRIMARY KEY,
    certificate_id  TEXT NOT NULL,
    subject_id      TEXT NOT NULL,
    kind            TEXT NOT NULL,            -- textbook | exam
    name            TEXT NOT NULL,
    size            INTEGER DEFAULT 0,
    mtime           REAL DEFAULT 0,
    sha256          TEXT DEFAULT '',
    paragraph_count INTEGER DEFAULT 0,
    question_count  INTEGER DEFAULT 0,
    built_at        TEXT DEFAULT '',
    UNIQUE(certificate_id, subject_id, kind, name)
);

-- 章节树：章 / 节 / 小节，breadcrumb 为唯一路径
CREATE TABLE IF NOT EXISTS chapters (
    id             INTEGER PRIMARY KEY,
    certificate_id TEXT NOT NULL,
    subject_id     TEXT NOT NULL,
    chapter        TEXT DEFAULT '',
    section        TEXT DEFAULT '',
    subsection     TEXT DEFAULT '',
    breadcrumb     TEXT NOT NULL,
    seq            INTEGER DEFAULT 0,
    UNIQUE(certificate_id, subject_id, breadcrumb)
);

-- 教材段落：预测与溯源的最小单位
CREATE TABLE IF NOT EXISTS paragraphs (
    id             INTEGER PRIMARY KEY,
    certificate_id TEXT NOT NULL,
    subject_id     TEXT NOT NULL,
    document_id    INTEGER,
    chapter_id     INTEGER,
    chapter        TEXT DEFAULT '',
    section        TEXT DEFAULT '',
    subsection     TEXT DEFAULT '',
    breadcrumb     TEXT DEFAULT '',
    kind           TEXT DEFAULT 'text',       -- text | table | image
    seq            INTEGER NOT NULL,          -- 科目内全局段落序号
    sec_seq        INTEGER DEFAULT 0,         -- 小节内序号
    text           TEXT NOT NULL,
    char_len       INTEGER DEFAULT 0,
    content_hash   TEXT DEFAULT '',
    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE,
    FOREIGN KEY(chapter_id)  REFERENCES chapters(id)  ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_para_scope   ON paragraphs(certificate_id, subject_id, seq);
CREATE INDEX IF NOT EXISTS idx_para_chapter ON paragraphs(chapter_id);
CREATE INDEX IF NOT EXISTS idx_para_section ON paragraphs(certificate_id, subject_id, section);
CREATE INDEX IF NOT EXISTS idx_para_hash    ON paragraphs(certificate_id, subject_id, content_hash);

-- 真题
CREATE TABLE IF NOT EXISTS questions (
    id             INTEGER PRIMARY KEY,
    uid            TEXT UNIQUE,               -- cert:subj:year:type:index
    certificate_id TEXT NOT NULL,
    subject_id     TEXT NOT NULL,
    year           INTEGER DEFAULT 0,
    qtype          TEXT DEFAULT '',
    q_index        INTEGER DEFAULT 0,
    content        TEXT NOT NULL,
    options_json   TEXT DEFAULT '[]',
    answer         TEXT DEFAULT '',
    analysis       TEXT DEFAULT '',
    source         TEXT DEFAULT '',
    chapter        TEXT DEFAULT '',           -- 归因后回填
    section        TEXT DEFAULT '',
    mapped         INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_q_scope ON questions(certificate_id, subject_id, year);
CREATE INDEX IF NOT EXISTS idx_q_uid   ON questions(uid);

-- 真题 ↔ 段落 归因（多对多，带排名与打分）
CREATE TABLE IF NOT EXISTS question_paragraphs (
    question_id  INTEGER NOT NULL,
    paragraph_id INTEGER NOT NULL,
    rank         INTEGER DEFAULT 1,
    score        REAL DEFAULT 0,
    match_type   TEXT DEFAULT 'bm25',         -- bm25 | title | answer
    snippet      TEXT DEFAULT '',
    PRIMARY KEY(question_id, paragraph_id),
    FOREIGN KEY(question_id)  REFERENCES questions(id)  ON DELETE CASCADE,
    FOREIGN KEY(paragraph_id) REFERENCES paragraphs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_qp_para ON question_paragraphs(paragraph_id);
CREATE INDEX IF NOT EXISTS idx_qp_q    ON question_paragraphs(question_id);
"""


def db_path(path: Optional[str] = None) -> Path:
    """数据库文件路径（默认 data/exam_agent.db）"""
    return Path(path or Config.DATABASE_PATH)


def connect(path: Optional[str] = None, readonly: bool = False) -> sqlite3.Connection:
    """
    打开数据库连接。

    - WAL 模式：允许「一边建库一边查询」，且写操作不阻塞读；
    - foreign_keys：让删除文档时级联清理段落，避免脏数据；
    - check_same_thread=False：Web 层线程池会跨线程使用连接，
      并发写入由调用方的锁与 SQLite 自身的写锁共同保证。
    """
    p = db_path(path)
    if readonly:
        if not p.exists():
            raise FileNotFoundError(f"数据库不存在：{p}（请先执行 db build）")
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if not readonly:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    """建表（幂等）并写入 schema 版本"""
    conn.executescript(DDL)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()


def reset_scope(conn: sqlite3.Connection, certificate_id: str, subject_id: str) -> None:
    """清空某「证书/科目」的全部数据（幂等重建用，不影响其他科目）"""
    conn.execute(
        "DELETE FROM question_paragraphs WHERE question_id IN "
        "(SELECT id FROM questions WHERE certificate_id=? AND subject_id=?)",
        (certificate_id, subject_id),
    )
    conn.execute(
        "DELETE FROM questions WHERE certificate_id=? AND subject_id=?",
        (certificate_id, subject_id),
    )
    conn.execute(
        "DELETE FROM paragraphs WHERE certificate_id=? AND subject_id=?",
        (certificate_id, subject_id),
    )
    conn.execute(
        "DELETE FROM chapters WHERE certificate_id=? AND subject_id=?",
        (certificate_id, subject_id),
    )
    conn.execute(
        "DELETE FROM documents WHERE certificate_id=? AND subject_id=?",
        (certificate_id, subject_id),
    )
    conn.commit()


def table_counts(conn: sqlite3.Connection) -> dict:
    """各表行数，便于快速核对建库结果"""
    out = {}
    for t in ("documents", "chapters", "paragraphs", "questions", "question_paragraphs"):
        try:
            out[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        except sqlite3.Error:
            out[t] = -1
    return out
