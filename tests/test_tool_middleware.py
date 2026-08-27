"""V6.2：工具执行 Middleware（计时 + 输出限制）。

对应标准实现 core/nodes/tool 的两个内置 wrapper：
- timer_wrapper：time.monotonic() 毫秒计时，把 duration/description 写进
  ToolMessage.additional_kwargs（真实还会 dispatch on_tool_node_finish 事件）。
- result_limit_wrapper：内容超过阈值 → 替换为提示语 + status="error"
  （真实 TOOL_RESULT_TOO_LONG_MESSAGE）。

Lite 简化：真实是 ToolNode 的 wrapper 链（洋葱模型）；Lite 在自写工具节点内
直接实现，计时默认开启，输出限制由 builder 的 result_limit 参数控制。
"""

import unittest

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from aidev_lite_sdk.core.graphs.react.graph import (
    TOOL_RESULT_TOO_LONG_MESSAGE,
    ReActAgentBuilder,
)
from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter


@tool
def adder(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


def build_graph(decide, tools, *, result_limit=None):
    builder = ReActAgentBuilder(
        ScriptedModelAdapter(decide), tools, max_steps=3, result_limit=result_limit
    )
    return builder.build(checkpointer=None)[0]


def tool_then_final(tool_name: str, tool_args: dict) -> callable:
    def decide(messages) -> Decision:
        if isinstance(messages[-1], ToolMessage):
            return Decision(kind="final", answer=messages[-1].content)
        return Decision(kind="tool", tool_name=tool_name, tool_args=tool_args)
    return decide


def tool_message_of(result) -> ToolMessage:
    return next(m for m in result["messages"] if isinstance(m, ToolMessage))


class TestToolMiddleware(unittest.TestCase):
    def test_timer_records_duration_ms(self) -> None:
        """duration 写入 additional_kwargs，单位毫秒 int。"""
        graph = build_graph(tool_then_final("adder", {"a": 1, "b": 1}), {"adder": adder})

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        msg = tool_message_of(result)
        duration = msg.additional_kwargs.get("duration")
        self.assertIsInstance(duration, int)
        self.assertGreaterEqual(duration, 0)

    def test_timer_records_tool_description(self) -> None:
        """description 来自工具 docstring，写入 additional_kwargs。"""
        graph = build_graph(tool_then_final("adder", {"a": 1, "b": 1}), {"adder": adder})

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        description = tool_message_of(result).additional_kwargs.get("description")
        self.assertIn("两数相加", description)

    def test_result_limit_replaces_too_long_output(self) -> None:
        """内容超长 → 替换为提示语 + status="error"（对齐标准 result_limit_wrapper）。"""
        graph = build_graph(
            tool_then_final("big", {"tool_input": "x"}),
            {"big": lambda _: "x" * 100},
            result_limit=5,
        )

        result = graph.invoke({"messages": [HumanMessage(content="超长")]})

        msg = tool_message_of(result)
        self.assertEqual(msg.status, "error")
        self.assertEqual(msg.content, TOOL_RESULT_TOO_LONG_MESSAGE)

    def test_result_limit_keeps_short_output(self) -> None:
        """内容不超长 → 原样返回，status 非 error。"""
        graph = build_graph(
            tool_then_final("adder", {"a": 1, "b": 1}),
            {"adder": adder},
            result_limit=100,
        )

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        msg = tool_message_of(result)
        self.assertEqual(msg.content, "2")
        self.assertNotEqual(msg.status, "error")

    def test_result_limit_off_when_not_configured(self) -> None:
        """不传 result_limit → 长输出原样，不限制。"""
        graph = build_graph(
            tool_then_final("big", {"tool_input": "x"}),
            {"big": lambda _: "x" * 100},
        )

        result = graph.invoke({"messages": [HumanMessage(content="长")]})

        msg = tool_message_of(result)
        self.assertEqual(msg.content, "x" * 100)
        self.assertNotEqual(msg.status, "error")

    def test_timer_and_result_limit_compose(self) -> None:
        """计时与输出限制同时生效（duration 仍在，超长仍替换）。"""
        graph = build_graph(
            tool_then_final("big", {"tool_input": "x"}),
            {"big": lambda _: "x" * 100},
            result_limit=5,
        )

        result = graph.invoke({"messages": [HumanMessage(content="超长")]})

        msg = tool_message_of(result)
        self.assertEqual(msg.status, "error")
        self.assertEqual(msg.content, TOOL_RESULT_TOO_LONG_MESSAGE)
        self.assertIn("duration", msg.additional_kwargs)


if __name__ == "__main__":
    unittest.main()
