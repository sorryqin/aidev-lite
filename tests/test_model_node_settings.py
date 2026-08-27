"""V6.5：AgentConfig 的 role_prompts / temperature / max_tokens / tool_codes 真正生效。

对应标准实现：
- role_prompts → SystemMessage，在模型节点调用时注入（context_assembly 思路，不污染 checkpoint）。
- temperature/max_tokens → 喂给模型调用（真实在 ChatModel 构造时传入，Lite 用 per-call 覆盖）。
- tool_codes → 解析成 BaseTool 列表交给模型（bind_tools 思路）。

用 RecordingAdapter 记录 invoke 收到的 messages 与 kwargs，验证配置真正到达模型。
"""

import unittest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from aidev_lite_platform.application import create_application


class RecordingAdapter:
    """记录 invoke 收到的 messages 与 kwargs，按 decide 返回 AIMessage。"""

    model_name = "rec"

    def __init__(self, decide):
        self.decide = decide
        self.calls = []  # [{messages, tools, temperature, max_tokens}, ...]

    def invoke(self, messages, *, tools=None, temperature=None, max_tokens=None):
        self.calls.append({
            "messages": list(messages),
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
        return self.decide(messages)


def calculator(expression: str) -> str:
    """本地计算工具。"""
    return str(eval(expression))


def _final_decide(messages) -> AIMessage:
    """直接出答案，不调工具。"""
    return AIMessage(content="done")


def _tool_then_final(messages) -> AIMessage:
    """LLM 式：没看到 ToolMessage → 发 tool_call；看到 → 出答案。

    注意 args 用 {"tool_input": ...}：calculator 是单参数函数，ensure_structured_tool
    会把它包成 tool_input schema（与 demo/app.py 的注册方式一致）。
    """
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content=f"答案是 {messages[-1].content}")
    return AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"tool_input": "2+3"}, "id": "call_calc"}],
    )


def _build_app(adapter, **config_overrides):
    """create_application + 发布配置，返回 app。"""
    app = create_application(decide=adapter, tools={"calculator": calculator}, model_code="rec")
    config = {"agent_type": "chat", "chat_model": "rec", "max_steps": 3, **config_overrides}
    app.publish_agent("demo", config)
    return app


class TestModelNodeSettings(unittest.TestCase):
    def test_role_prompts_reach_model_as_system_message(self) -> None:
        """配置 role_prompts → 模型收到的第一条消息是 SystemMessage。"""
        adapter = RecordingAdapter(_final_decide)
        app = _build_app(adapter, role_prompts=["你是测试助手"])
        app.chat_service.chat("demo", "sess-1", "你好")

        first = adapter.calls[0]["messages"][0]
        self.assertIsInstance(first, SystemMessage)
        self.assertEqual(first.content, "你是测试助手")
        # 第二条仍是用户消息，system 只被注入、不污染对话内容
        self.assertIsInstance(adapter.calls[0]["messages"][1], HumanMessage)

    def test_temperature_max_tokens_reach_model(self) -> None:
        """配置 temperature/max_tokens → invoke 收到对应参数。"""
        adapter = RecordingAdapter(_final_decide)
        app = _build_app(adapter, temperature=0.7, max_tokens=512)
        app.chat_service.chat("demo", "sess-1", "你好")

        self.assertEqual(adapter.calls[0]["temperature"], 0.7)
        self.assertEqual(adapter.calls[0]["max_tokens"], 512)

    def test_tool_codes_reach_model_as_base_tools(self) -> None:
        """配置 tool_codes → invoke 的 tools 参数是解析后的 BaseTool 列表。"""
        adapter = RecordingAdapter(_final_decide)
        app = _build_app(adapter, tool_codes=["calculator"])
        app.chat_service.chat("demo", "sess-1", "你好")

        tools = adapter.calls[0]["tools"]
        self.assertIsNotNone(tools)
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0].name, "calculator")

    def test_full_chain_llm_tool_roundtrip_with_settings(self) -> None:
        """全链：LLM 式适配器 + 配置三项 → 工具调用→回填→答案，且配置全程生效。"""
        adapter = RecordingAdapter(_tool_then_final)
        app = _build_app(
            adapter,
            role_prompts=["你是计算助手"],
            temperature=0.7,
            max_tokens=512,
            tool_codes=["calculator"],
        )
        result = app.chat_service.chat("demo", "sess-1", "计算 2+3")

        self.assertEqual(result.answer, "答案是 5")
        # 配置在每次模型调用里都生效
        for call in adapter.calls:
            self.assertEqual(call["temperature"], 0.7)
            self.assertEqual(call["max_tokens"], 512)
            self.assertEqual(call["tools"][0].name, "calculator")
            self.assertIsInstance(call["messages"][0], SystemMessage)
        # 第二次调用看到了工具结果（ToolMessage 回喂模型）
        self.assertIsInstance(adapter.calls[-1]["messages"][-1], ToolMessage)


if __name__ == "__main__":
    unittest.main()
