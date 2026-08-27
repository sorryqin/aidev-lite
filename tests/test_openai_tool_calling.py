"""V6.5：OpenAI 兼容适配器工具调用测试（httpx.MockTransport，零网络）。

对应标准的 build_model_node（函数调用模式 = llm.bind_tools(tools)）：
- payload 带 tools（OpenAI function 格式：name/description/parameters）。
- 响应带 tool_calls → 解析成 AIMessage.tool_calls（name/args/id）。
- ToolMessage 以 role="tool" + tool_call_id 回喂（OpenAI 要求 tool 消息必带）。
- SystemMessage → role="system"（此前会错成 user，V6.5 修复）。
- temperature/max_tokens 支持 per-call 覆盖适配器默认值（多 agent 共享适配器时各传各的）。
"""

import json
import unittest

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from aidev_lite_sdk.packages.model_management.adapter import OpenAICompatibleAdapter


def _client(handler) -> httpx.Client:
    """构造一个把请求拦到本地 handler 的 Client（不发真实网络请求）。"""
    return httpx.Client(transport=httpx.MockTransport(handler))


def _calculator_tool() -> StructuredTool:
    def calculator(expression: str) -> str:
        """本地计算工具：计算表达式。"""
        return str(eval(expression))

    return StructuredTool.from_function(func=calculator, name="calculator", description="本地计算工具")


def _make_adapter(handler) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model_name="test-model",
        client=_client(handler),
    )


class TestOpenAIToolCallingPayload(unittest.TestCase):
    def test_payload_includes_tools_schema(self) -> None:
        """payload 带 tools：OpenAI function 格式（name/description/parameters）。"""
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        tool = _calculator_tool()
        adapter = _make_adapter(handler)
        adapter.invoke([HumanMessage(content="计算 2+3")], tools=[tool])

        body = json.loads(captured["body"])
        tools = body["tools"]
        self.assertEqual(tools[0]["type"], "function")
        fn = tools[0]["function"]
        self.assertEqual(fn["name"], "calculator")
        self.assertEqual(fn["description"], "本地计算工具")
        # parameters 是 OpenAI 要求的 JSON Schema（含 properties/required）
        self.assertEqual(fn["parameters"]["type"], "object")
        self.assertIn("expression", fn["parameters"]["properties"])

    def test_payload_tool_message_has_role_and_call_id(self) -> None:
        """ToolMessage → role="tool" 且带 tool_call_id（OpenAI 要求 tool 消息必带）。"""
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        adapter = _make_adapter(handler)
        messages = [
            HumanMessage(content="计算 2+3"),
            ToolMessage(content="5", tool_call_id="call_calc"),
        ]
        adapter.invoke(messages)

        body = json.loads(captured["body"])
        tool_entry = body["messages"][1]
        self.assertEqual(tool_entry["role"], "tool")
        self.assertEqual(tool_entry["content"], "5")
        self.assertEqual(tool_entry["tool_call_id"], "call_calc")

    def test_system_message_role_is_system(self) -> None:
        """SystemMessage → role="system"（当前会错成 user，红）。"""
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        adapter = _make_adapter(handler)
        adapter.invoke([SystemMessage(content="你是助手"), HumanMessage(content="hi")])

        body = json.loads(captured["body"])
        self.assertEqual(body["messages"][0], {"role": "system", "content": "你是助手"})

    def test_tool_calls_echoed_in_assistant_message(self) -> None:
        """回喂历史时，发过 tool_calls 的 assistant 消息必须原样带上 tool_calls。

        DeepSeek 实测：缺了它会 400「Messages with role 'tool' must be a
        response to a preceding message with 'tool_calls'」——第二轮把工具
        结果回喂模型时必踩。当前 _payload 只写 role/content，红。
        """
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(200, json={"choices": [{"message": {"content": "答案是 5"}}]})

        adapter = _make_adapter(handler)
        messages = [
            HumanMessage(content="计算 2+3"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "calculator", "args": {"tool_input": "2+3"}, "id": "call_abc"}
                ],
            ),
            ToolMessage(content="5", tool_call_id="call_abc", name="calculator"),
        ]
        adapter.invoke(messages)

        body = json.loads(captured["body"])
        assistant = body["messages"][1]
        self.assertEqual(assistant["role"], "assistant")
        tc = assistant["tool_calls"][0]
        self.assertEqual(tc["id"], "call_abc")
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "calculator")
        # arguments 是 JSON 字符串（OpenAI 格式），内容与原始 args 一致
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"tool_input": "2+3"})


class TestOpenAIToolCallingResponse(unittest.TestCase):
    def test_invoke_parses_tool_calls(self) -> None:
        """响应带 tool_calls → 解析成 AIMessage.tool_calls（name/args/id）。"""
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression": "2+3"}',
                            },
                        }],
                    }
                }]
            })

        adapter = _make_adapter(handler)
        result = adapter.invoke([HumanMessage(content="计算 2+3")])

        self.assertEqual(result.content, "")
        # langchain 会把 tool_calls 规范化成 ToolCall（含 type），这里逐字段断言避免耦合
        self.assertEqual(result.tool_calls[0]["name"], "calculator")
        self.assertEqual(result.tool_calls[0]["args"], {"expression": "2+3"})
        self.assertEqual(result.tool_calls[0]["id"], "call_abc")


class TestOpenAIPerCallParams(unittest.TestCase):
    def test_per_call_temperature_max_tokens_override_defaults(self) -> None:
        """invoke 的 per-call temperature/max_tokens 覆盖适配器默认值。"""
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="sk-test",
            model_name="test-model",
            temperature=0.5,
            max_tokens=128,
            client=_client(handler),
        )
        adapter.invoke([HumanMessage(content="hi")], temperature=0.7, max_tokens=100)

        body = json.loads(captured["body"])
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(body["max_tokens"], 100)


if __name__ == "__main__":
    unittest.main()
