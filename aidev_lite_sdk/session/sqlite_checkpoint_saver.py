"""SQLite 会话状态持久化：CheckpointSaver。

langgraph 1.0.7 无 checkpoint.sqlite 子模块，故自写：
- 继承 BaseCheckpointSaver，用标准库 sqlite3。
- 两张表：checkpoints（会话状态快照）/ writes（节点中间写入）。
- 序列化用 JsonPlusSerializer；进程内 threading.Lock 互斥。
- 同一 db 文件跨实例/进程可恢复会话（thread_id 路由）。
"""

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Optional, cast

import json
import random
import sqlite3
import threading

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.serde.types import ChannelProtocol


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    """基于 SQLite 的检查点保存器。"""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        serde: Optional[SerializerProtocol] = None,
    ) -> None:
        super().__init__(serde=serde or JsonPlusSerializer())
        self.db_path = db_path
        # check_same_thread=False：HTTP 多线程场景共享连接（配锁互斥）
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id           TEXT NOT NULL,
                checkpoint_ns       TEXT NOT NULL DEFAULT '',
                checkpoint_id       TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type                TEXT,
                checkpoint          BLOB,
                metadata            TEXT,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            );
            CREATE TABLE IF NOT EXISTS writes (
                thread_id     TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id       TEXT NOT NULL,
                task_path     TEXT NOT NULL DEFAULT '',
                idx           INTEGER NOT NULL,
                channel       TEXT NOT NULL,
                type          TEXT,
                value         BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            );
            CREATE INDEX IF NOT EXISTS idx_writes_lookup
                ON writes(thread_id, checkpoint_ns, checkpoint_id);
            """
        )
        self.conn.commit()

    # ---------- 读取 ----------

    def _row_to_tuple(self, row) -> CheckpointTuple:
        thread_id, ns, cp_id, parent_id, type_, serialized, metadata = row
        return CheckpointTuple(
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": cp_id,
                }
            },
            self.serde.loads_typed((type_, serialized)),
            cast(CheckpointMetadata, json.loads(metadata) if metadata else {}),
            (
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            self._load_writes(thread_id, ns, cp_id),
        )

    def _load_writes(self, thread_id: str, ns: str, cp_id: str):
        rows = self.conn.execute(
            "SELECT task_id, channel, type, value FROM writes "
            "WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ? "
            "ORDER BY task_id, idx",
            (thread_id, ns, cp_id),
        ).fetchall()
        return [
            (task_id, channel, self.serde.loads_typed((type_, value)))
            for task_id, channel, type_, value in rows
        ]

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """获取检查点：指定 checkpoint_id 取该版本，否则取最新。"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = get_checkpoint_id(config)
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")

        with self.lock:
            if checkpoint_id:
                row = self.conn.execute(
                    "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                    "type, checkpoint, metadata FROM checkpoints "
                    "WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
                    "type, checkpoint, metadata FROM checkpoints "
                    "WHERE thread_id = ? AND checkpoint_ns = ? "
                    "ORDER BY checkpoint_id DESC LIMIT 1",
                    (thread_id, checkpoint_ns),
                ).fetchone()

        if row is None:
            return None

        if not checkpoint_id:
            # 未指定版本 → 把真实取到的 checkpoint_id 写回 config
            config = {
                "configurable": {
                    "thread_id": row[0],
                    "checkpoint_ns": row[1],
                    "checkpoint_id": row[2],
                }
            }
        tup = self._row_to_tuple(row)
        return CheckpointTuple(config, tup.checkpoint, tup.metadata, tup.parent_config, tup.pending_writes)

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """列出检查点，按 checkpoint_id 降序（最新优先）。"""
        sql = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
            "type, checkpoint, metadata FROM checkpoints"
        )
        conds, params = [], []
        if config:
            conds.append("thread_id = ?")
            params.append(str(config["configurable"]["thread_id"]))
            ns = config["configurable"].get("checkpoint_ns")
            if ns is not None:
                conds.append("checkpoint_ns = ?")
                params.append(ns)
            cp_id = get_checkpoint_id(config)
            if cp_id:
                conds.append("checkpoint_id = ?")
                params.append(cp_id)
        if before:
            before_id = get_checkpoint_id(before)
            if before_id:
                conds.append("checkpoint_id < ?")
                params.append(before_id)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY checkpoint_id DESC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)

        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()

        for row in rows:
            tup = self._row_to_tuple(row)
            if filter and not self._matches_filter(tup.metadata, filter):
                continue
            yield tup

    @staticmethod
    def _matches_filter(metadata: dict, filter: dict) -> bool:
        for key, value in filter.items():
            if metadata.get(key) != value:
                return False
        return True

    # ---------- 写入 ----------

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """保存检查点（upsert：同一 checkpoint_id 覆盖）。"""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        type_, serialized = self.serde.dumps_typed(checkpoint)
        raw_metadata = get_checkpoint_metadata(config, metadata)
        serialized_metadata = json.dumps(raw_metadata, default=str)
        parent_id = config["configurable"].get("checkpoint_id")

        with self.lock:
            self.conn.execute(
                """
                INSERT INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     type, checkpoint, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
                    parent_checkpoint_id = excluded.parent_checkpoint_id,
                    type                = excluded.type,
                    checkpoint          = excluded.checkpoint,
                    metadata            = excluded.metadata
                """,
                (thread_id, checkpoint_ns, checkpoint["id"], parent_id,
                 type_, serialized, serialized_metadata),
            )
            self.conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """保存中间写入（upsert：同 (task_id, idx) 覆盖）。"""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        with self.lock:
            for idx, (channel, value) in enumerate(writes):
                type_, serialized = self.serde.dumps_typed(value)
                self.conn.execute(
                    """
                    INSERT INTO writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
                         idx, channel, type, value)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                    DO UPDATE SET
                        channel = excluded.channel,
                        type    = excluded.type,
                        value   = excluded.value
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
                     WRITES_IDX_MAP.get(channel, idx), channel, type_, serialized),
                )
            self.conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        """删除某 thread 的全部检查点与写入。"""
        thread_id = str(thread_id)
        with self.lock:
            self.conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            self.conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
            self.conn.commit()

    def get_next_version(self, current: Optional[str], channel: ChannelProtocol) -> str:
        """生成下一个通道版本号，和 InMemorySaver 保持一致（单调递增）。"""
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])

        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    # ---------- 异步包装（图走同步路径时兜底） ----------

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return self.get_tuple(config)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        return self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        return self.delete_thread(thread_id)
