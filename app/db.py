"""SQLite 存储层：稿、图层、色版、签样。"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

DB_PATH = os.environ.get("LABEL_DB_PATH", os.path.join(os.getcwd(), "data", "label.db"))

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS manuscripts (
    manuscript_id INTEGER PRIMARY KEY AUTOINCREMENT,
    layer_count   INTEGER NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS layers (
    layer_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    manuscript_id INTEGER NOT NULL REFERENCES manuscripts(manuscript_id),
    stack_index   INTEGER NOT NULL,
    x0 INTEGER NOT NULL, y0 INTEGER NOT NULL,
    x1 INTEGER NOT NULL, y1 INTEGER NOT NULL,
    color    TEXT NOT NULL,
    knockout INTEGER NOT NULL,
    UNIQUE(manuscript_id, stack_index)
);

CREATE TABLE IF NOT EXISTS plates (
    plate_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    manuscript_id INTEGER NOT NULL REFERENCES manuscripts(manuscript_id),
    color        TEXT NOT NULL,
    rects_json   TEXT NOT NULL,
    region_hash  TEXT NOT NULL,
    UNIQUE(manuscript_id, color)
);

CREATE TABLE IF NOT EXISTS signoffs (
    signoff_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    proof_manuscript_id  INTEGER NOT NULL REFERENCES manuscripts(manuscript_id),
    color                TEXT NOT NULL,
    worker               TEXT NOT NULL,
    status               TEXT NOT NULL CHECK (status IN ('approved', 'returned')),
    reason               TEXT NOT NULL,
    region_hash          TEXT,
    previous_signoff_id  INTEGER REFERENCES signoffs(signoff_id),
    created_at           TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_signoffs_color_status
    ON signoffs(color, status, signoff_id);
CREATE INDEX IF NOT EXISTS idx_layers_manuscript ON layers(manuscript_id);
CREATE INDEX IF NOT EXISTS idx_plates_manuscript ON plates(manuscript_id);
"""


def connect(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    # check_same_thread=False：连接由异步依赖在事件循环线程创建/关闭，
    # 实际查询与事务在工作线程中执行，同一时刻只有一个线程使用它。
    conn = sqlite3.connect(
        path, timeout=30, isolation_level=None, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


@contextmanager
def read_snapshot(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """在一个只读事务内做多次查询，保证读到同一已提交时点的数据。

    WAL 模式下读事务快照在第一次读时确定，之后即使有签样/改稿提交，
    本事务仍返回该时点的一致结果；读事务也不阻塞并发写事务。
    """
    conn.execute("BEGIN")
    try:
        yield conn
    finally:
        if conn.in_transaction:
            # 只读事务，回滚即结束事务并释放快照；未产生任何写。
            conn.execute("ROLLBACK")


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """写事务：立即取写锁，成功才提交，异常回滚。

    提交/回滚必须与 BEGIN 在同一线程同步完成。旧实现把提交放在依赖清理
    阶段（另一个线程池线程）：大量写请求同时等待 SQLite 写锁时，线程池被占满，
    持锁请求的清理任务迟迟排不上，锁被长期占用，导致其他写请求超时失败。
    因此由处理函数自身在返回前提交。
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def init_db(db_path: str | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


async def get_conn() -> AsyncIterator[sqlite3.Connection]:
    """FastAPI 依赖：每请求一个连接，在事件循环线程创建并关闭。

    处理函数是同步函数，FastAPI 会把它放到线程池执行；异步依赖的
    enter/exit 都发生在事件循环线程，连接对象的生命周期不再因依赖清理
    被推迟到另一个工作线程，也不会与工作线程池的容量争用。
    """
    conn = connect()
    try:
        yield conn
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()
