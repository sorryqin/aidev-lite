"""SQLite 配置存储专属测试：跨实例持久化（模拟进程重启）。"""

import os
import tempfile
import unittest

from aidev_lite_platform.sqlite_agent_config_store import SQLiteAgentConfigStore


def tmp_db_path(self) -> str:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    self.addCleanup(os.unlink, path)
    return path


class TestSqliteConfigStorePersistence(unittest.TestCase):
    def test_config_survives_store_reopen(self) -> None:
        """同一 db 文件：关闭后新开实例仍能读到已发布配置（模拟进程重启）。"""
        db_path = tmp_db_path(self)
        store = SQLiteAgentConfigStore(db_path)
        store.publish("agent-a", {"model": "gpt"})
        store.publish("agent-a", {"model": "claude"})
        del store

        reopened = SQLiteAgentConfigStore(db_path)
        latest = reopened.get_latest("agent-a")
        self.assertEqual(latest.version, 2)
        self.assertEqual(latest.config["model"], "claude")

        v1 = reopened.get_version("agent-a", 1)
        self.assertEqual(v1.config["model"], "gpt")

    def test_publish_after_reopen_increments_version(self) -> None:
        """重启后续发：版本号接着递增，不重置。"""
        db_path = tmp_db_path(self)
        SQLiteAgentConfigStore(db_path).publish("a", {"model": "gpt"})

        reopened = SQLiteAgentConfigStore(db_path)
        record = reopened.publish("a", {"model": "claude"})

        self.assertEqual(record.version, 2)

    def test_two_agents_are_isolated(self) -> None:
        """不同 agent 的版本序列互不干扰。"""
        db_path = tmp_db_path(self)
        store = SQLiteAgentConfigStore(db_path)
        store.publish("a", {"model": "gpt"})
        store.publish("b", {"model": "claude"})

        reopened = SQLiteAgentConfigStore(db_path)
        self.assertEqual(reopened.get_latest("a").version, 1)
        self.assertEqual(reopened.get_latest("b").config["model"], "claude")

    def test_missing_agent_raises_key_error(self) -> None:
        store = SQLiteAgentConfigStore()
        with self.assertRaises(KeyError):
            store.get_latest("missing")


if __name__ == "__main__":
    unittest.main()
