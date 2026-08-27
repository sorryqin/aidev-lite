import unittest

from aidev_lite_sdk.models import DefaultState
from aidev_lite_sdk.session.checkpoint_store import InMemoryCheckpointStore
from aidev_lite_sdk.session.session import Session


class TestCheckpointStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryCheckpointStore()
        self.session = Session(
            session_code="sess-001",
            agent_code="demo",
            state=DefaultState(messages=["hi"], final_answer="hello"),
        )

    def test_save_and_load(self) -> None:
        self.store.save(self.session)
        loaded = self.store.load("sess-001")

        self.assertEqual(loaded.session_code, "sess-001")
        self.assertEqual(loaded.agent_code, "demo")
        self.assertEqual(loaded.state.messages, ["hi"])
        self.assertEqual(loaded.state.final_answer, "hello")

    def test_load_nonexistent_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.store.load("sess-999")

    def test_exists_returns_true_for_saved_session(self) -> None:
        self.store.save(self.session)
        self.assertTrue(self.store.exists("sess-001"))

    def test_exists_returns_false_for_missing_session(self) -> None:
        self.assertFalse(self.store.exists("sess-001"))

    def test_save_overwrites_previous_session(self) -> None:
        self.store.save(self.session)
        new_session = Session(
            session_code="sess-001",
            agent_code="demo",
            state=DefaultState(messages=["second"], final_answer="world"),
        )
        self.store.save(new_session)

        loaded = self.store.load("sess-001")
        self.assertEqual(loaded.state.messages, ["second"])
        self.assertEqual(loaded.state.final_answer, "world")

    def test_mutating_original_session_after_save_does_not_change_checkpoint(self) -> None:
        self.store.save(self.session)

        # 原 Session 之后继续追加消息，checkpoint 里的旧状态不应变化
        self.session.state.messages.append("second")

        loaded = self.store.load("sess-001")
        self.assertEqual(loaded.state.messages, ["hi"])
        self.assertEqual(loaded.state.final_answer, "hello")

    def test_mutating_loaded_session_does_not_change_checkpoint(self) -> None:
        self.store.save(self.session)

        # 修改加载出来的 Session，checkpoint 里的状态也不应变化
        loaded = self.store.load("sess-001")
        loaded.state.messages.append("second")
        loaded.state.step_count = 99

        again = self.store.load("sess-001")
        self.assertEqual(again.state.messages, ["hi"])
        self.assertEqual(again.state.step_count, 0)


if __name__ == "__main__":
    unittest.main()
