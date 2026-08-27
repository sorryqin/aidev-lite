"""V6 E2E：一张图里两个结构化工具的多步协作链路。

对应标准的 tool pipeline：模型看到工具结果后决定下一步。
链路：multiplier(6, 7) = 42 → adder(42, 8) = 50 → final "50"
关键：adder 的输入来自 multiplier 的输出（值传递），不是写死的数字。

命中 V6 完成标准第 1 条（Graph 至少使用两个结构化工具），
并验证 middleware（计时）在多步链路中全程生效。
"""

import unittest

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from aidev_lite_sdk.core.graphs.react.graph import ReActAgentBuilder
from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter


@tool
def multiplier(a: int, b: int) -> int:
    """两数相乘。"""
    return a * b


@tool
def adder(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


def chain_decide(messages) -> Decision:
    """跨轮脚本：先乘后加，把上一步输出作为下一步输入。

    第 0 步（还没有 ToolMessage）→ 调 multiplier(6, 7)。
    第 1 步（有 1 条 ToolMessage，内容 = 42）→ 调 adder(42, 8)。
    第 2 步（有 2 条 ToolMessage）→ final，答案 = adder 的输出。
    """
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    if len(tool_msgs) == 0:
        return Decision(kind="tool", tool_name="multiplier", tool_args={"a": 6, "b": 7})
    if len(tool_msgs) == 1:
        value = int(tool_msgs[-1].content)  # 上一步输出 42
        return Decision(kind="tool", tool_name="adder", tool_args={"a": value, "b": 8})
    return Decision(kind="final", answer=tool_msgs[-1].content)


def tool_messages(result) -> list:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


class TestE2EDualTools(unittest.TestCase):
    def test_two_structured_tools_in_one_chain(self) -> None:
        """多步链路：两个结构化工具依次调用，最终答案 = adder 的输出 50。"""
        builder = ReActAgentBuilder(ScriptedModelAdapter(chain_decide),
                                   {"multiplier": multiplier, "adder": adder},
                                   max_steps=3)
        graph = builder.build(checkpointer=None)[0]

        result = graph.invoke({"messages": [HumanMessage(content="算(6*7)+8")]})

        self.assertEqual(result["messages"][-1].content, "50")
        self.assertEqual(len(tool_messages(result)), 2)

    def test_value_passes_from_first_tool_to_second(self) -> None:
        """值传递：adder 收到的参数 = multiplier 的输出（不是写死的）。"""
        builder = ReActAgentBuilder(ScriptedModelAdapter(chain_decide),
                                   {"multiplier": multiplier, "adder": adder},
                                   max_steps=3)
        graph = builder.build(checkpointer=None)[0]

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        msgs = tool_messages(result)
        self.assertEqual(msgs[0].content, "42")  # multiplier 输出
        self.assertEqual(msgs[1].content, "50")  # adder 输出

    def test_tool_messages_route_to_correct_names(self) -> None:
        """两条 ToolMessage 的 name 分别对应 multiplier 和 adder。"""
        builder = ReActAgentBuilder(ScriptedModelAdapter(chain_decide),
                                   {"multiplier": multiplier, "adder": adder},
                                   max_steps=3)
        graph = builder.build(checkpointer=None)[0]

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        names = [m.name for m in tool_messages(result)]
        self.assertEqual(names, ["multiplier", "adder"])

    def test_timer_metadata_on_both_steps(self) -> None:
        """middleware 计时在多步链路每一步都生效（两条 ToolMessage 都有 duration）。"""
        builder = ReActAgentBuilder(ScriptedModelAdapter(chain_decide),
                                   {"multiplier": multiplier, "adder": adder},
                                   max_steps=3)
        graph = builder.build(checkpointer=None)[0]

        result = graph.invoke({"messages": [HumanMessage(content="算")]})

        durations = [
            m.additional_kwargs.get("duration")
            for m in tool_messages(result)
        ]
        self.assertEqual(len(durations), 2)
        for d in durations:
            self.assertIsInstance(d, int)
            self.assertGreaterEqual(d, 0)

    def test_chain_resumes_across_threads_with_checkpointer(self) -> None:
        """checkpointer + 双工具跨轮续接：第二次 invoke 基于历史里的
        工具结果直接回答，不重跑工具（thread 历史自动合并）。"""
        builder = ReActAgentBuilder(ScriptedModelAdapter(chain_decide),
                                   {"multiplier": multiplier, "adder": adder},
                                   max_steps=3)
        graph, _ = builder.build(checkpointer=InMemorySaver())
        config = RunnableConfig(configurable={"thread_id": "dual-tools"})

        # 第一次 invoke：跑完整链路（multiplier → adder → final）
        result = graph.invoke({"messages": [HumanMessage(content="第一步")]}, config=config)
        self.assertEqual([m.name for m in tool_messages(result)], ["multiplier", "adder"])
        self.assertEqual(result["messages"][-1].content, "50")

        # 第二次 invoke：历史续接，decide 看到已有两条 ToolMessage → 直接 final，
        # 工具不再重跑（ToolMessage 仍是 2 条）
        result = graph.invoke({"messages": [HumanMessage(content="还要吗")]}, config=config)
        self.assertEqual(len(tool_messages(result)), 2)
        self.assertEqual(result["messages"][-1].content, "50")


if __name__ == "__main__":
    unittest.main()
