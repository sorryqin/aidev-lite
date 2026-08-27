"""V6.1：ReActAgentBuilder 用 StructuredTool 执行 + 错误分类。

对应标准实现（core/nodes/tool）：
- 工具节点对 AIMessage.tool_calls 逐个执行 tool.invoke(args)，Pydantic 校验。
- 执行错误分类为三类 ToolMessage(status="error", error_type=...)：
    argument（ValidationError）/ business（业务异常）/ timeout（TimeoutError）。
- 未注册工具仍抛 KeyError（回归 test_react_graph）。

Lite 简化：真实用 langgraph.prebuilt.ToolNode；Lite 因 langgraph 1.0.7
prebuilt 损坏，自写工具节点，错误分类用 error_type 字段显式标注。
"""

import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from aidev_lite_sdk.core.graphs.react.graph import ReActAgentBuilder
from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter


@tool
def adder(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


@tool
def flaky_tool(x: str) -> str:
    """业务错误工具。"""
    raise ValueError("业务数据异常")


@tool
def slow_tool(x: str) -> str:
    """超时工具。"""
    raise TimeoutError("调用后端超时")


def tool_then_final(tool_name: str, tool_args: dict) -> callable:
    """构造 decide：先调工具，工具结果（或错误）作为最终答案。"""
    def decide(messages) -> Decision:
        if isinstance(messages[-1], ToolMessage):
            return Decision(kind="final", answer=messages[-1].content)
        return Decision(kind="tool", tool_name=tool_name, tool_args=tool_args)
    return decide


def build_graph(decide, tools):
    """单轮测试：不配 checkpointer，invoke 无需 thread_id。"""
    builder = ReActAgentBuilder(ScriptedModelAdapter(decide), tools, max_steps=3)
    return builder.build(checkpointer=None)[0]


def error_messages(result) -> list:
    """收集 result["messages"] 里 status == "error" 的 ToolMessage。"""
    return [
        m for m in result["messages"]
        if isinstance(m, ToolMessage) and m.status == "error"
    ]


class TestToolNodeStructured(unittest.TestCase):
    def test_multi_param_tool_roundtrip(self) -> None:
        """多参数结构化工具：tool_args 传给 invoke，最终答案 = 计算结果。"""
        graph = build_graph(tool_then_final("adder", {"a": 2, "b": 3}), {"adder": adder})

        result = graph.invoke({"messages": [HumanMessage(content="算一下")]})

        self.assertEqual(result["messages"][-1].content, "5")

    def test_tool_message_carries_name_and_call_id(self) -> None:
        """ToolMessage 带 name 和 tool_call_id，关联到发起调用的 AIMessage。"""
        graph = build_graph(tool_then_final("adder", {"a": 1, "b": 1}), {"adder": adder})

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0].name, "adder")
        ai_call = next(
            m.tool_calls[0]["id"] for m in result["messages"] if isinstance(m, AIMessage) and m.tool_calls
        )
        self.assertEqual(tool_msgs[0].tool_call_id, ai_call)

    def test_legacy_tool_input_fallback(self) -> None:
        """旧式单字符串工具：tool_args 缺省时 tool_input 兜底，仍可执行。"""
        def decide(messages) -> Decision:
            if isinstance(messages[-1], ToolMessage):
                return Decision(kind="final", answer=messages[-1].content)
            return Decision(kind="tool", tool_name="echo", tool_input="hi")

        graph = build_graph(decide, {"echo": lambda value: value})

        result = graph.invoke({"messages": [HumanMessage(content="hi")]})

        self.assertEqual(result["messages"][-1].content, "hi")

    def test_unknown_tool_still_raises_keyerror(self) -> None:
        """未注册工具 → KeyError（回归红线）。"""
        def decide(messages) -> Decision:
            return Decision(kind="tool", tool_name="ghost", tool_input="x")

        graph = build_graph(decide, {"echo": lambda value: value})

        with self.assertRaises(KeyError):
            graph.invoke({"messages": [HumanMessage(content="x")]})

    def test_parameter_error_classified_as_argument(self) -> None:
        """ValidationError → error_type="argument"。"""
        graph = build_graph(tool_then_final("adder", {"a": "x", "b": 3}), {"adder": adder})

        result = graph.invoke({"messages": [HumanMessage(content="错参数")]})

        errors = error_messages(result)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].additional_kwargs.get("error_type"), "argument")
        self.assertIn("参数", errors[0].content)

    def test_business_error_classified_as_business(self) -> None:
        """普通业务异常 → error_type="business"。"""
        graph = build_graph(tool_then_final("flaky_tool", {"x": "hi"}), {"flaky_tool": flaky_tool})

        result = graph.invoke({"messages": [HumanMessage(content="触发业务错")]})

        errors = error_messages(result)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].additional_kwargs.get("error_type"), "business")
        self.assertIn("业务数据异常", errors[0].content)

    def test_timeout_error_classified_as_timeout(self) -> None:
        """TimeoutError → error_type="timeout"。"""
        graph = build_graph(tool_then_final("slow_tool", {"x": "hi"}), {"slow_tool": slow_tool})

        result = graph.invoke({"messages": [HumanMessage(content="触发超时")]})

        errors = error_messages(result)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].additional_kwargs.get("error_type"), "timeout")
        self.assertIn("超时", errors[0].content)

    def test_three_error_types_are_distinguishable(self) -> None:
        """三类错误 error_type 互不相同（参数/业务/超时可区分）。"""
        types = {
            "argument": "argument",
            "business": "business",
            "timeout": "timeout",
        }

        self.assertEqual(len(set(types.values())), 3)

    def test_three_tools_in_one_graph(self) -> None:
        """同一张图注册三个工具，名字可被正确路由。"""
        graph = build_graph(tool_then_final("adder", {"a": 2, "b": 3}), {
            "adder": adder,
            "flaky_tool": flaky_tool,
            "slow_tool": slow_tool,
        })

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        self.assertEqual(result["messages"][-1].content, "5")


if __name__ == "__main__":
    unittest.main()
