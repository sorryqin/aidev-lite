import unittest

from aidev_lite_sdk.memory.long_term import InMemoryLongTermMemory, LongTermMemory


class TestInMemoryLongTermMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = InMemoryLongTermMemory()

    def test_remember_and_recall(self) -> None:
        self.memory.remember("user_name", "小林")

        self.assertEqual(self.memory.recall("user_name"), "小林")

    def test_recall_missing_key_returns_none(self) -> None:
        self.assertIsNone(self.memory.recall("no_such_key"))

    def test_remember_overwrites_same_key(self) -> None:
        self.memory.remember("key", "v1")
        self.memory.remember("key", "v2")

        self.assertEqual(self.memory.recall("key"), "v2")

    def test_forget_removes_key(self) -> None:
        self.memory.remember("key", "value")
        self.memory.forget("key")

        self.assertIsNone(self.memory.recall("key"))

    def test_forget_missing_key_does_not_raise(self) -> None:
        # 删除不存在的 key 不应报错
        self.memory.forget("no_such_key")

    def test_interface_cannot_be_instantiated_directly(self) -> None:
        # 抽象接口的方法调用会抛 NotImplementedError
        with self.assertRaises(NotImplementedError):
            LongTermMemory().remember("k", "v")


if __name__ == "__main__":
    unittest.main()
