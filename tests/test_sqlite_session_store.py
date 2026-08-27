"""V5.4：SQLiteSessionStore 测试（Session 与消息表）。

对应标准实现 平台侧 SessionManager：
- session 表：会话注册（session_code 幂等取/建、状态流转）。
- session_message 表：消息流水（role/content/status/turn_id）。
- 同一 db 文件跨实例可恢复（进程重启后会话与消息仍在）。
"""

import os
import tempfile
import unittest

from aidev_lite_platform.session.sqlite_session_store import (
    MessageRecord,
    SessionRecord,
    SQLiteSessionStore,
)


def tmp_db_path(self) -> str:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    self.addCleanup(os.unlink, path)
    return path


class TestSQLiteSessionStore(unittest.TestCase):
    def test_get_or_create_creates_with_defaults(self) -> None:
        store = SQLiteSessionStore()

        session = store.get_or_create_session("s1")

        self.assertIsInstance(session, SessionRecord)
        self.assertEqual(session.session_code, "s1")
        self.assertEqual(session.status, "pending")
        self.assertEqual(session.session_type, "agent")
        self.assertEqual(session.agent_code, "")

    def test_get_or_create_is_idempotent(self) -> None:
        store = SQLiteSessionStore()
        store.get_or_create_session("s1")

        again = store.get_or_create_session("s1")

        self.assertEqual(again.session_code, "s1")
        sessions = store.list_sessions()
        self.assertEqual(len(sessions), 1)

    def test_get_or_create_with_metadata(self) -> None:
        store = SQLiteSessionStore()

        session = store.get_or_create_session(
            "s1", session_name="测试会话", agent_code="calculator-agent", session_type="dev"
        )

        self.assertEqual(session.session_name, "测试会话")
        self.assertEqual(session.agent_code, "calculator-agent")
        self.assertEqual(session.session_type, "dev")

    def test_get_session_returns_none_if_missing(self) -> None:
        store = SQLiteSessionStore()

        self.assertIsNone(store.get_session("ghost"))

    def test_update_session_status(self) -> None:
        store = SQLiteSessionStore()
        store.get_or_create_session("s1")
        store.update_session_status("s1", "running")

        session = store.get_session("s1")
        self.assertEqual(session.status, "running")

    def test_update_session_status_for_missing_session_is_noop(self) -> None:
        """标准 Agent SDK 的 PUT 幂等：不存在的会话更新不抛异常。"""
        store = SQLiteSessionStore()

        store.update_session_status("ghost", "finished")

        self.assertIsNone(store.get_session("ghost"))

    def test_save_and_list_messages_roundtrip(self) -> None:
        store = SQLiteSessionStore()
        store.get_or_create_session("s1")
        store.save_message("s1", "user", "计算 2+3", turn_id="t1")
        store.save_message("s1", "assistant", "答案是 5", turn_id="t1")

        messages = store.list_messages("s1")

        self.assertEqual(len(messages), 2)
        self.assertIsInstance(messages[0], MessageRecord)
        self.assertEqual(messages[0].role, "user")
        self.assertEqual(messages[0].content, "计算 2+3")
        self.assertEqual(messages[0].turn_id, "t1")
        self.assertEqual(messages[1].role, "assistant")
        # 按写入顺序返回
        self.assertEqual(messages[0].id < messages[1].id, True)

    def test_list_messages_for_missing_session_returns_empty(self) -> None:
        store = SQLiteSessionStore()

        self.assertEqual(store.list_messages("ghost"), [])

    def test_sessions_survive_store_reopen(self) -> None:
        """同一 db 文件：新开实例（模拟进程重启）会话注册仍在。"""
        db_path = tmp_db_path(self)
        store = SQLiteSessionStore(db_path)
        store.get_or_create_session("s1", session_name="重启前", agent_code="agent-a")
        store.update_session_status("s1", "finished")
        del store

        reopened = SQLiteSessionStore(db_path)
        session = reopened.get_session("s1")

        self.assertIsNotNone(session)
        self.assertEqual(session.session_name, "重启前")
        self.assertEqual(session.agent_code, "agent-a")
        self.assertEqual(session.status, "finished")

    def test_messages_survive_store_reopen(self) -> None:
        """同一 db 文件：新开实例（模拟进程重启）消息流水仍在。"""
        db_path = tmp_db_path(self)
        store = SQLiteSessionStore(db_path)
        store.save_message("s1", "user", "你好", turn_id="t1")
        del store

        reopened = SQLiteSessionStore(db_path)
        messages = reopened.list_messages("s1")

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].role, "user")
        self.assertEqual(messages[0].content, "你好")

    def test_two_sessions_are_isolated(self) -> None:
        store = SQLiteSessionStore()
        store.save_message("a", "user", "A", turn_id="t1")
        store.save_message("b", "user", "B", turn_id="t1")

        self.assertEqual([m.content for m in store.list_messages("a")], ["A"])
        self.assertEqual([m.content for m in store.list_messages("b")], ["B"])

    def test_memory_instances_are_isolated(self) -> None:
        store_a = SQLiteSessionStore()
        store_b = SQLiteSessionStore()
        store_a.save_message("s1", "user", "A", turn_id="t1")

        self.assertEqual(store_b.list_messages("s1"), [])


if __name__ == "__main__":
    unittest.main()
