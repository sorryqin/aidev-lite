"""配置存储契约测试：InMemory 与 SQLite 两个实现共享同一接口。

V5：SQLiteAgentConfigStore 替换 InMemoryAgentConfigStore，接口一字不动——
publish（版本递增）/ get_latest / get_version，且保证深拷贝语义。
本文件是契约测试：同一个 ConfigStoreContract 基类，两个实现子类各跑一遍。
"""

import unittest

from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.sqlite_agent_config_store import SQLiteAgentConfigStore


class ConfigStoreContract:
    """接口契约：子类必须实现 make_store() 返回一个配置存储实例。"""

    def make_store(self):
        raise NotImplementedError

    def setUp(self) -> None:
        self.store = self.make_store()

    def test_publish_creates_first_version(self) -> None:
        record = self.store.publish("agent-a", {"model": "gpt"})

        self.assertEqual(record.agent_code, "agent-a")
        self.assertEqual(record.version, 1)
        self.assertEqual(record.config["model"], "gpt")

    def test_publish_increments_version(self) -> None:
        self.store.publish("agent-a", {"model": "gpt"})
        record = self.store.publish("agent-a", {"model": "claude"})

        self.assertEqual(record.version, 2)
        self.assertEqual(record.config["model"], "claude")

    def test_get_latest_returns_most_recent(self) -> None:
        self.store.publish("agent-a", {"model": "gpt"})
        self.store.publish("agent-a", {"model": "claude"})

        record = self.store.get_latest("agent-a")

        self.assertEqual(record.version, 2)
        self.assertEqual(record.config["model"], "claude")

    def test_get_version_returns_specific_version(self) -> None:
        self.store.publish("agent-a", {"model": "gpt"})
        self.store.publish("agent-a", {"model": "claude"})

        record = self.store.get_version("agent-a", 1)

        self.assertEqual(record.version, 1)
        self.assertEqual(record.config["model"], "gpt")

    def test_get_latest_for_missing_agent_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.store.get_latest("missing")

    def test_get_version_for_missing_version_raises_key_error(self) -> None:
        self.store.publish("agent-a", {"model": "gpt"})

        with self.assertRaises(KeyError):
            self.store.get_version("agent-a", 99)

    def test_publish_returns_copy_not_original(self) -> None:
        original = {"model": "gpt"}
        record = self.store.publish("agent-a", original)
        original["model"] = "hacked"

        self.assertEqual(record.config["model"], "gpt")

    def test_mutating_publish_result_does_not_change_store(self) -> None:
        config = {"model": "gpt", "meta": {"max_steps": 5}}
        record = self.store.publish("agent-a", config)

        # 调用者拿到返回值后修改 config，Store 内部保存的版本不应受影响
        record.config["model"] = "hacked"
        record.config["meta"]["max_steps"] = 999

        latest = self.store.get_latest("agent-a")
        self.assertEqual(latest.config["model"], "gpt")
        self.assertEqual(latest.config["meta"]["max_steps"], 5)

    def test_mutating_get_result_does_not_change_store(self) -> None:
        self.store.publish("agent-a", {"model": "gpt", "meta": {"max_steps": 5}})

        record = self.store.get_latest("agent-a")
        # 修改查询结果，Store 内部保存的版本也不应受影响
        record.config["model"] = "hacked"
        record.config["meta"]["max_steps"] = 999

        again = self.store.get_latest("agent-a")
        self.assertEqual(again.config["model"], "gpt")
        self.assertEqual(again.config["meta"]["max_steps"], 5)


class TestInMemoryAgentConfigStore(ConfigStoreContract, unittest.TestCase):
    def make_store(self):
        return InMemoryAgentConfigStore()


class TestSqliteAgentConfigStore(ConfigStoreContract, unittest.TestCase):
    def make_store(self):
        return SQLiteAgentConfigStore()


if __name__ == "__main__":
    unittest.main()
