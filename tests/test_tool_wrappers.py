import time
import unittest

from aidev_lite_sdk.models import Decision, Tool, ToolExecutionResult
from aidev_lite_sdk.core.nodes.tool.node import ToolNode
from aidev_lite_sdk.tools.wrappers import (
    compose,
    with_output_limit,
    with_timing,
    with_timeout,
    with_validation,
)


def _echo(input_str: str) -> str:
    return input_str


class TestOutputLimitWrapper(unittest.TestCase):
    def test_truncates_long_output(self) -> None:
        wrapped = with_output_limit(max_chars=5)(_echo)

        result = wrapped("hello world")

        self.assertEqual(result, "hello...")

    def test_keeps_short_output(self) -> None:
        wrapped = with_output_limit(max_chars=100)(_echo)

        result = wrapped("hello")

        self.assertEqual(result, "hello")


class TestTimingWrapper(unittest.TestCase):
    def test_records_timings(self) -> None:
        wrapped = with_timing()(_echo)

        wrapped("a")
        wrapped("b")

        self.assertEqual(len(wrapped.timings), 2)
        for t in wrapped.timings:
            self.assertGreater(t, 0)


class TestTimeoutWrapper(unittest.TestCase):
    def test_raises_on_timeout(self) -> None:
        def slow(_: str) -> str:
            time.sleep(10)
            return "done"

        wrapped = with_timeout(seconds=0.01)(slow)

        with self.assertRaises(TimeoutError):
            wrapped("x")

    def test_passes_on_fast_tool(self) -> None:
        wrapped = with_timeout(seconds=5)(_echo)

        result = wrapped("fast")

        self.assertEqual(result, "fast")


class TestValidationWrapper(unittest.TestCase):
    def test_passes_valid_input(self) -> None:
        def not_empty(text: str) -> str | None:
            return None if text.strip() else "输入不能为空"

        wrapped = with_validation(not_empty)(_echo)

        result = wrapped("hello")
        self.assertEqual(result, "hello")

    def test_rejects_empty_input(self) -> None:
        def not_empty(text: str) -> str | None:
            return None if text.strip() else "输入不能为空"

        wrapped = with_validation(not_empty)(_echo)

        with self.assertRaises(ValueError):
            wrapped("")


class TestCompose(unittest.TestCase):
    def test_compose_chains_wrappers(self) -> None:
        wrapped = compose(
            _echo,
            with_output_limit(max_chars=3),
        )

        result = wrapped("abcdef")
        self.assertEqual(result, "abc...")

    def test_compose_order_affects_validation(self) -> None:
        """验证 compose 顺序影响行为。"""
        def reject_long(text: str) -> str | None:
            return None if len(text) <= 3 else "太长"

        wrapped = compose(
            _echo,
            with_validation(reject_long),
            with_output_limit(max_chars=10),
        )

        # 先校验 → 输入太长，直接拒绝，根本不会走到截断
        with self.assertRaises(ValueError):
            wrapped("abcdef")


class TestWrappersWithToolNode(unittest.TestCase):
    def test_tool_node_uses_wrapped_tool(self) -> None:
        wrapped = with_output_limit(max_chars=3)(_echo)
        node = ToolNode({"echo": wrapped})

        result = node.invoke(Decision(kind="tool", tool_name="echo", tool_input="hello world"))

        self.assertTrue(result.success)
        self.assertEqual(result.observation, "hel...")

    def test_tool_node_captures_validation_error(self) -> None:
        def not_empty(text: str) -> str | None:
            return None if text.strip() else "输入为空"

        wrapped = with_validation(not_empty)(_echo)
        node = ToolNode({"echo": wrapped})

        result = node.invoke(Decision(kind="tool", tool_name="echo", tool_input=""))

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "tool_error")
        self.assertIn("输入为空", result.error)


if __name__ == "__main__":
    unittest.main()
