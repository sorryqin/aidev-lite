"""模型适配器：Lite 的 ChatModel 等价物。

对应标准实现（packages/langchain_core/models/llm_gateway.py 的 ChatModel）：
- 模型节点调用模型的 invoke，直接拿回 AIMessage。
- 带 tool_calls 的 AIMessage 会触发工具路由（见 graph._should_continue）。

Lite 简化：先只有 ScriptedModelAdapter（包一层 decide 假函数），V4.2 再接真实 LLM。
"""

import json
import os
from typing import Iterator, List, Optional, Protocol, runtime_checkable

import httpx
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from ...models import DecisionFunction



@runtime_checkable
class ChatModelAdapter(Protocol):
    """模型适配器接口：输入消息历史，返回 AI 回复。"""
    model_name: str

    def invoke(
        self,
        messages: List[BaseMessage],
        *,
        tools: Optional[List[BaseTool]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AIMessage:
        """非流式：返回完整 AIMessage（final→content / tool→tool_calls）。"""
        ...


    def stream(self, messages: List[BaseMessage]) -> Iterator[str]:
        """流式：逐块产出文本内容（V4.3 接入时用）。"""
        ...


class ScriptedModelAdapter:
    """把 decide 函数包成适配器：Decision→AIMessage 的翻译在适配器里做。

    - 无网络，Fake Model 测试可用。
    - model_name 固定 "scripted"，对齐配置里的 chat_model code。
    """
    def __init__(self, decide: DecisionFunction, *, model_name: str = "scripted") -> None:
        self.decide = decide
        self.model_name = model_name

    def invoke(self, 
               messages: List[BaseMessage],
               *,
               tools: Optional[List[BaseTool]] = None,
               temperature: Optional[float] = None,
               max_tokens: Optional[int] = None,
    ) -> AIMessage:
        decision = self.decide(messages)
        if decision.kind == "final":
            return AIMessage(content=decision.answer or "")

        tool_name = decision.tool_name or ""
        # V6.1：多参数走 tool_args；旧式单字符串走 tool_input 兜底
        args = decision.tool_args if decision.tool_args is not None else {
            "tool_input": decision.tool_input or ""
        }
        return AIMessage(
            content="",
            tool_calls=[
                {"name": tool_name, "args": args, "id": f"call_{tool_name}"}
            ],
        )


    def stream(self, messages: List[BaseMessage]) -> Iterator[str]:
        decision = self.decide(messages)
        if decision.kind == "final" and decision.answer:
            yield decision.answer

class OpenAICompatibleAdapter:
    """OpenAI 兼容 API 适配器：走真实 LLM（可选 Demo，Fake Model 测试不依赖网络）。

    对应标准的 ChatModel（llm_gateway.py：ChatOpenAI + ApiGwMixin）：
    - 用 base_url / api_key / model 调 OpenAI 兼容 /chat/completions。
    - invoke 非流式返回完整 AIMessage；stream 流式逐块 yield 文本（V4.3 用）。
    - 配置走环境变量（.env.example 模板，不提交真实密钥）。

    Lite 简化：直接用 httpx 调接口（无需 langchain_openai 依赖）；
    client 可注入，测试用 MockTransport 挡网络。
    """
    def __init__(
            self,
            *,
            base_url: str = "",
            api_key: str = "",
            model_name: str = "",
            temperature: float = 0.0,
            max_tokens: Optional[int] = None,
            client: Optional[httpx.Client] = None,
        ) -> None:
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client or httpx.Client(timeout=60.0)

    @classmethod
    def from_env(cls) -> "OpenAICompatibleAdapter":
        """从环境变量构造实例（对齐标准 get_setup_instance 的按配置解析）。"""
        return cls()

    def _url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    @staticmethod
    def _role(message: BaseMessage) -> str:
        if isinstance(message, AIMessage):
            return "assistant"
        if isinstance(message, ToolMessage):
            return "tool"
        if isinstance(message, SystemMessage):
            return "system"
        return "user"

    def _payload(self, messages: List[BaseMessage], *,
                tools: Optional[List[BaseTool]] = None,
                temperature: Optional[float] = None,
                max_tokens: Optional[int] = None) -> dict:
        payload_messages = []
        for m in messages:
            entry = {"role": self._role(m), "content": m.content}
            if isinstance(m, ToolMessage):
                # OpenAI 要求 role="tool" 的消息必带 tool_call_id
                entry["tool_call_id"] = m.tool_call_id
            elif isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                # 发过 tool_calls 的 assistant 消息回喂时必须原样带上（否则 400）
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("args") or {}),
                        },
                    }
                    for tc in m.tool_calls
                ]
            payload_messages.append(entry)

        payload = {
            "model": self.model_name,
            "messages": payload_messages,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        if tools:
            payload["tools"] = [self._serialize_tool(t) for t in tools]
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        if tokens:
            payload["max_tokens"] = tokens
        return payload

    def _serialize_tool(self, tool: BaseTool) -> dict:
        """BaseTool → OpenAI function 格式。parameters 用 Pydantic 的 JSON Schema。"""
        schema = tool.get_input_schema().model_json_schema()
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": schema,
            },
        }

    def invoke(self, messages: List[BaseMessage], *,
                tools: Optional[List[BaseTool]] = None,
                temperature: Optional[float] = None,
                max_tokens: Optional[int] = None,) -> AIMessage:
        """非流式：POST /chat/completions，取 choices[0].message.content。"""
        if not self.model_name:
            raise ValueError("请配置 OPENAI_MODEL（或在注册时传入 model_name）")

        response = self._client.post(
            self._url(), headers=self._headers(), json=self._payload(messages, tools=tools, temperature=temperature, max_tokens=max_tokens)
        )
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        if (tool_calls):
            return AIMessage(
                content=message.get("content") or "",
                tool_calls=[self._parse_tool_call(tc) for tc in tool_calls]
            )
        return AIMessage(content=message.get("content") or "")

    def _parse_tool_call(self, tool_call: dict) -> dict:
        """OpenAI tool_call → langchain ToolCall 格式（name/args/id）。"""
        fn = tool_call["function"]
        args = json.loads(fn.get("arguments") or "{}")   # arguments 是 JSON 字符串
        return {"name": fn["name"], "args": args, "id": tool_call.get("id", "")}

    def stream(self, messages: List[BaseMessage]) -> Iterator[str]:
        """流式：SSE 逐块取 choices[0].delta.content，[DONE] 结束。"""
        if not self.model_name:
            raise ValueError("请配置 OPENAI_MODEL（或在注册时传入 model_name）")

        payload = self._payload(messages)
        payload["stream"] = True
        with self._client.stream(
            "POST", self._url(), headers=self._headers(), json=payload
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0]["delta"].get("content")
                if delta:
                    yield delta
