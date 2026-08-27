import unittest

from aidev_lite_sdk.core.nodes.model.node import ModelNode
from aidev_lite_sdk.core.nodes.tool.node import ToolNode
from aidev_lite_sdk.models import Decision, DefaultState


class TestNodes(unittest.TestCase):
    def test_model_node_delegates_decision(self) -> None:
        expected = Decision(kind="final", answer="done")
        node = ModelNode(lambda state: expected)

        self.assertIs(node.invoke(DefaultState()), expected)

    def test_tool_node_returns_observation(self) -> None:
        node = ToolNode({"echo": lambda value: value})

        result = node.invoke(Decision(kind="tool", tool_name="echo", tool_input="hi"))

        self.assertTrue(result.success)
        self.assertEqual(result.observation, "hi")

    def test_tool_node_reports_unknown_tool(self) -> None:
        node = ToolNode({})

        result = node.invoke(Decision(kind="tool", tool_name="missing", tool_input="x"))

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "unknown_tool")

    def test_tool_node_reports_tool_error(self) -> None:
        def broken(value: str) -> str:
            raise RuntimeError("broken")

        node = ToolNode({"broken": broken})
        result = node.invoke(Decision(kind="tool", tool_name="broken", tool_input="x"))

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "tool_error")
        self.assertIn("broken", result.error)

    def test_tool_node_with_none_tool_name_fails(self) -> None:
        node = ToolNode({})

        result = node.invoke(Decision(kind="tool", tool_name=None, tool_input="x"))

        self.assertFalse(result.success)
        self.assertEqual(result.stop_reason, "unknown_tool")

    def test_tool_node_with_none_tool_input_succeeds(self) -> None:
        node = ToolNode({"echo": lambda value: value or "none"})

        result = node.invoke(Decision(kind="tool", tool_name="echo", tool_input=None))

        self.assertTrue(result.success)
        self.assertEqual(result.observation, "none")


if __name__ == "__main__":
    unittest.main()

