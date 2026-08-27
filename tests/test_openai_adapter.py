"""V4.2：OpenAI 兼容适配器测试（httpx.MockTransport，零网络）。

对应标准的模型层（ChatModel / ChatOpenAI + ApiGwMixin）：
- OpenAICompatibleAdapter 走 OpenAI 兼容 /chat/completions。
- invoke 非流式返回完整 AIMessage；stream 流式逐块 yield 文本。
- 测试用 httpx.MockTransport 挡网络 → Fake Model 测试不依赖网络（完成标准①）。
"""

import json
import os
import unittest
import unittest.mock

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from aidev_lite_sdk.packages.model_management.adapter import (
    ChatModelAdapter,
    OpenAICompatibleAdapter,
)


def _client(handler) -> httpx.Client:
    """构造一个把请求拦到本地 handler 的 Client（不发真实网络请求）。"""
    return httpx.Client(transport=httpx.MockTransport(handler))


def _nonstream_handler(request):
    return httpx.Response(200, json={"choices": [{"message": {"content": "hello world"}}]})


class TestOpenAICompatibleAdapterProtocol(unittest.TestCase):
    def test_conforms_to_chat_model_adapter(self) -> None:
        adapter = OpenAICompatibleAdapter(model_name="test-model")
        self.assertIsInstance(adapter, ChatModelAdapter)

    def test_requires_model_name(self) -> None:
        """无 model_name（env 也没配）→ 请求前先报错。"""
        adapter = OpenAICompatibleAdapter()
        with self.assertRaisesRegex(ValueError, "OPENAI_MODEL"):
            adapter.invoke([])


class TestOpenAICompatibleAdapterInvoke(unittest.TestCase):
    def test_invoke_returns_content_aimessage(self) -> None:
        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model_name="test-model",
            client=_client(_nonstream_handler),
        )

        message = adapter.invoke([HumanMessage(content="hi")])

        self.assertIsInstance(message, AIMessage)
        self.assertEqual(message.content, "hello world")

    def test_invoke_builds_payload_and_headers(self) -> None:
        """断言请求 url / Authorization / body 字段正确。"""
        captured = {}

        def handler(request):
            captured["url"] = str(request.url)
            captured["headers"] = {k.lower(): v for k, v in request.headers.items()}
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
        adapter.invoke([HumanMessage(content="hi")])

        body = json.loads(captured["body"])
        self.assertEqual(captured["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["authorization"], "Bearer sk-test")
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(body["temperature"], 0.5)
        self.assertEqual(body["max_tokens"], 128)

    def test_invoke_maps_message_roles(self) -> None:
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model_name="test-model",
            client=_client(handler),
        )
        adapter.invoke([
            HumanMessage(content="hi"),
            AIMessage(content=""),
            ToolMessage(content="obs", tool_call_id="call_x"),
        ])

        roles = [m["role"] for m in json.loads(captured["body"])["messages"]]
        self.assertEqual(roles, ["user", "assistant", "tool"])

    def test_invoke_none_content_becomes_empty_string(self) -> None:
        """兼容实现 content=None 时兜底为空串。"""
        def handler(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model_name="test-model",
            client=_client(handler),
        )
        message = adapter.invoke([HumanMessage(content="hi")])
        self.assertEqual(message.content, "")

    def test_invoke_http_error_raises(self) -> None:
        def handler(request):
            return httpx.Response(401, json={"error": "unauthorized"})

        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="bad",
            model_name="test-model",
            client=_client(handler),
        )
        with self.assertRaises(httpx.HTTPStatusError):
            adapter.invoke([HumanMessage(content="hi")])


class TestOpenAICompatibleAdapterStream(unittest.TestCase):
    @staticmethod
    def _sse_handler(request):
        sse = (
            'data: {"choices": [{"delta": {"content": "你"}}]}\n\n'
            'data: {"choices": [{"delta": {"content": "好"}}]}\n\n'
            'data: {"choices": [{"delta": {}}]}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    def test_stream_yields_content_deltas(self) -> None:
        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model_name="test-model",
            client=_client(self._sse_handler),
        )

        chunks = list(adapter.stream([HumanMessage(content="hi")]))

        # 空 delta 与 [DONE] 被跳过，只产出实际文本块
        self.assertEqual(chunks, ["你", "好"])

    def test_stream_sends_stream_flag(self) -> None:
        captured = {}

        def handler(request):
            captured["body"] = request.read().decode()
            return httpx.Response(
                200, text="data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
            )

        adapter = OpenAICompatibleAdapter(
            base_url="https://api.example.com/v1",
            api_key="test-key",
            model_name="test-model",
            client=_client(handler),
        )
        list(adapter.stream([HumanMessage(content="hi")]))

        self.assertTrue(json.loads(captured["body"])["stream"])


class TestOpenAICompatibleAdapterFromEnv(unittest.TestCase):
    def test_from_env_reads_environment(self) -> None:
        with unittest.mock.patch.dict(
            os.environ,
            {
                "OPENAI_BASE_URL": "https://env.example.com/v1",
                "OPENAI_API_KEY": "env-key",
                "OPENAI_MODEL": "env-model",
            },
        ):
            adapter = OpenAICompatibleAdapter.from_env()

        self.assertEqual(adapter.base_url, "https://env.example.com/v1")
        self.assertEqual(adapter.api_key, "env-key")
        self.assertEqual(adapter.model_name, "env-model")


if __name__ == "__main__":
    unittest.main()
