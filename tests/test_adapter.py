"""V4.1：模型适配器测试（ChatModelAdapter 协议 + ScriptedModelAdapter）。

对应标准的模型层（ChatModel）：
- 图节点只依赖 ChatModelAdapter 协议（invoke/stream/model_name）。
- ScriptedModelAdapter 把 decide 函数翻译成 AIMessage：
  final → content；tool → tool_calls（路由到工具节点）。
- 翻译逻辑从图节点下沉到适配器，V4.2 换真实 LLM 时图节点不用动。
"""

import unittest

from langchain_core.messages import AIMessage

from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import (
    ChatModelAdapter,
    ScriptedModelAdapter,
)


def final_decide(messages) -> Decision:
    return Decision(kind="final", answer="hello")


def tool_decide(messages) -> Decision:
    return Decision(kind="tool", tool_name="echo", tool_input="hi")


class TestChatModelAdapterProtocol(unittest.TestCase):
    def test_scripted_adapter_conforms(self) -> None:
        """ScriptedModelAdapter 符合 ChatModelAdapter 协议（@runtime_checkable）。"""
        adapter = ScriptedModelAdapter(final_decide)
        self.assertIsInstance(adapter, ChatModelAdapter)

    def test_plain_decide_does_not_conform(self) -> None:
        """裸 decide 函数（无 invoke）不符合协议。"""
        self.assertNotIsInstance(final_decide, ChatModelAdapter)

    def test_adapter_exposes_model_name(self) -> None:
        self.assertEqual(ScriptedModelAdapter(final_decide).model_name, "scripted")


class TestScriptedModelAdapterInvoke(unittest.TestCase):
    def test_final_decision_returns_content(self) -> None:
        message = ScriptedModelAdapter(final_decide).invoke([])

        self.assertIsInstance(message, AIMessage)
        self.assertEqual(message.type, "ai")
        self.assertEqual(message.content, "hello")
        self.assertEqual(message.tool_calls, [])

    def test_tool_decision_returns_tool_calls(self) -> None:
        message = ScriptedModelAdapter(tool_decide).invoke([])

        self.assertEqual(message.content, "")
        self.assertEqual(len(message.tool_calls), 1)
        call = message.tool_calls[0]
        self.assertEqual(call["name"], "echo")
        self.assertEqual(call["args"], {"tool_input": "hi"})
        self.assertEqual(call["id"], "call_echo")


class TestScriptedModelAdapterStream(unittest.TestCase):
    def test_final_decision_streams_answer(self) -> None:
        chunks = list(ScriptedModelAdapter(final_decide).stream([]))
        self.assertEqual(chunks, ["hello"])

    def test_tool_decision_streams_nothing(self) -> None:
        chunks = list(ScriptedModelAdapter(tool_decide).stream([]))
        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()