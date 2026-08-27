"""SQLite 配置存储：本地持久化平台 Repository（接口与 InMemory 版完全一致）。

对应标准的平台配置库：
- 配置唯一来源是平台（本 SDK 用本地 SQLite 模拟），版本号递增。
- version=None 表示"最新版"；指定 version 取特定版本。
- 边界不变：Store 产出 raw dict → Client → ResourceManager → AgentConfig。
"""

import json
import sqlite3
import threading
from typing import Optional

from .agent_config_store import AgentConfigRecord


class SQLiteAgentConfigStore:
    """SQLite 配置存储，每次发布产生递增版本，跨实例/进程可恢复。"""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        # check_same_thread=False：HTTP 多线程场景下共享同一连接（配锁互斥）
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_config (
                agent_code   TEXT NOT NULL,
                version      INTEGER NOT NULL,
                config       TEXT NOT NULL,
                published_at TEXT DEFAULT (datetime('now')),
                PRIMARY KEY (agent_code, version)
            )
            """
        )
        self.conn.commit()

    def publish(self, agent_code: str, config: dict) -> AgentConfigRecord:
        """发布新版本，自动递增版本号。"""
        with self.lock:
            row = self.conn.execute(
                "SELECT MAX(version) FROM agent_config WHERE agent_code = ?",
                (agent_code,),
            ).fetchone()
            new_version = (row[0] or 0) + 1
            self.conn.execute(
                "INSERT INTO agent_config (agent_code, version, config) VALUES (?, ?, ?)",
                (agent_code, new_version, json.dumps(config, ensure_ascii=False)),
            )
            self.conn.commit()
        return AgentConfigRecord(agent_code, new_version, json.loads(json.dumps(config, ensure_ascii=False)))

    def get_latest(self, agent_code: str) -> AgentConfigRecord:
        """获取最新版本。"""
        row = self.conn.execute(
            "SELECT version, config FROM agent_config "
            "WHERE agent_code = ? ORDER BY version DESC LIMIT 1",
            (agent_code,),
        ).fetchone()
        if row is None:
            raise KeyError(f"agent '{agent_code}' not exist")
        return AgentConfigRecord(agent_code, row[0], json.loads(row[1]))

    def get_version(self, agent_code: str, version: int) -> AgentConfigRecord:
        """获取指定版本。"""
        row = self.conn.execute(
            "SELECT version, config FROM agent_config WHERE agent_code = ? AND version = ?",
            (agent_code, version),
        ).fetchone()
        if row is None:
            raise KeyError(f"agent '{agent_code}' and version '{version}' not exist")
        return AgentConfigRecord(agent_code, row[0], json.loads(row[1]))

    def list_agents(self) -> list:
        """列出所有已发布 agent 的 code（DISTINCT 去重，agent 可能多版本）。"""
        with self.lock:
            rows = self.conn.execute(
                "SELECT DISTINCT agent_code FROM agent_config"
            ).fetchall()
        return [row[0] for row in rows]
