"""SQLite 会话存储：Session 与消息表（业务会话视图）。

对应标准实现 平台侧 SessionManager：
- session 表：会话注册（session_code 幂等取/建，status 状态流转）。
- session_message 表：消息流水（role/content/status/turn_id）。
- 与 LangGraph checkpoint 分工：checkpoint 存执行状态，本表存业务会话视图。
- 同一 db 文件跨实例/进程可恢复。
"""

import sqlite3
import threading
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SessionRecord:
    """会话注册记录（对齐标准 Session 模型的核心字段）。"""
    session_code: str
    session_name: str
    session_type: str
    status: str
    agent_code: str


@dataclass
class MessageRecord:
    """一条会话消息（对齐标准 session_content 的核心字段）。"""
    id: int
    session_code: str
    role: str
    content: str
    status: str
    turn_id: str


class SQLiteSessionStore:
    """SQLite 会话存储：幂等取/建会话、状态流转、消息流水。"""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS session (
                session_code  TEXT PRIMARY KEY,
                session_name  TEXT NOT NULL DEFAULT '',
                session_type  TEXT NOT NULL DEFAULT 'agent',
                status        TEXT NOT NULL DEFAULT 'pending',
                agent_code    TEXT NOT NULL DEFAULT '',
                created_at    TEXT DEFAULT (datetime('now')),
                updated_at    TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS session_message (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                session_code TEXT NOT NULL,
                role         TEXT NOT NULL,
                content      TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'success',
                turn_id      TEXT NOT NULL DEFAULT '',
                created_at   TEXT DEFAULT (datetime('now'))
            );
            CREATE INDEX IF NOT EXISTS idx_msg_session
                ON session_message(session_code, id);
            """
        )
        self.conn.commit()

    # ---------- Session ----------

    def get_or_create_session(
        self,
        session_code: str,
        session_name: str = "",
        agent_code: str = "",
        session_type: str = "agent",
    ) -> SessionRecord:
        """幂等取/建会话（对齐标准 get_or_create_session）。"""
        with self.lock:
            self.conn.execute(
                """
                INSERT INTO session (session_code, session_name, session_type, status, agent_code)
                VALUES (?, ?, ?, 'pending', ?)
                ON CONFLICT(session_code) DO UPDATE SET
                    session_name = excluded.session_name,
                    session_type = excluded.session_type,
                    agent_code   = excluded.agent_code,
                    updated_at   = datetime('now')
                """,
                (session_code, session_name, session_type, agent_code),
            )
            self.conn.commit()
        return self.get_session(session_code)

    def get_session(self, session_code: str) -> Optional[SessionRecord]:
        row = self.conn.execute(
            "SELECT session_code, session_name, session_type, status, agent_code "
            "FROM session WHERE session_code = ?",
            (session_code,),
        ).fetchone()
        if row is None:
            return None
        return SessionRecord(row[0], row[1], row[2], row[3], row[4])

    def update_session_status(self, session_code: str, status: str) -> None:
        """更新状态（对齐标准 PUT /chat/v1/session/{code}/）。不存在的会话为 noop。"""
        with self.lock:
            self.conn.execute(
                "UPDATE session SET status = ?, updated_at = datetime('now') "
                "WHERE session_code = ?",
                (status, session_code),
            )
            self.conn.commit()

    def list_sessions(self) -> List[SessionRecord]:
        rows = self.conn.execute(
            "SELECT session_code, session_name, session_type, status, agent_code "
            "FROM session ORDER BY created_at"
        ).fetchall()
        return [SessionRecord(*row) for row in rows]

    # ---------- 消息 ----------

    def save_message(
        self,
        session_code: str,
        role: str,
        content: str,
        turn_id: str = "",
        status: str = "success",
    ) -> int:
        """保存一条消息，返回消息 id。"""
        with self.lock:
            cursor = self.conn.execute(
                "INSERT INTO session_message (session_code, role, content, status, turn_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_code, role, content, status, turn_id),
            )
            self.conn.commit()
        return cursor.lastrowid

    def list_messages(self, session_code: str) -> List[MessageRecord]:
        rows = self.conn.execute(
            "SELECT id, session_code, role, content, status, turn_id "
            "FROM session_message WHERE session_code = ? ORDER BY id",
            (session_code,),
        ).fetchall()
        return [MessageRecord(*row) for row in rows]
