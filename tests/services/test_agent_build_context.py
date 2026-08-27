"""V2 协议对齐（4+5/7）：AgentBuildContext 扩充 + ChatBuildExtras。

对比标准实现 的 tests/services/test_agent_protocol.py：
- AgentBuildContext 是"无 factory 反向引用"的构建期上下文。
- ChatBuildExtras 打包 Chat Agent 构建期输入（agent_cls / checkpointer）；
  decide / tools 由配置经 resource_manager 解析（V2.7B 起不再放入 ChatBuildExtras）。
- extra 支持透传扩展。
"""

import unittest

from aidev_lite_sdk.enums import AgentType
from aidev_lite_sdk.models import AgentConfig, Decision
from aidev_lite_sdk.services.agent.registry import AgentBuildContext, ChatBuildExtras
from aidev_lite_sdk.services.common_agent import CommonQAAgent


def _make_ctx(**overrides) -> AgentBuildContext:
    base = dict(
        agent_code="demo",
        agent_type=AgentType.CHAT,
        resource_manager=object(),  # Any 类型占位，V2.6 换成 ResourceManagerProtocol
        agent_config=AgentConfig(agent_code="demo"),
        chat=ChatBuildExtras(agent_cls=CommonQAAgent()),
    )
    base.update(overrides)
    return AgentBuildContext(**base)


class TestAgentBuildContext(unittest.TestCase):
    def test_default_fields(self) -> None:
        """新字段默认值：session_code / chat / extra。"""
        ctx = _make_ctx(chat=None)
        self.assertEqual(ctx.agent_code, "demo")
        self.assertIs(ctx.agent_type, AgentType.CHAT)
        self.assertIsNone(ctx.session_code)
        self.assertIsNone(ctx.chat)
        self.assertEqual(ctx.extra, {})

    def test_chat_extras_carries_agent_cls(self) -> None:
        """Chat 构建期输入收在 ctx.chat 里（agent_cls / checkpointer）。"""
        ctx = _make_ctx()
        self.assertIsNotNone(ctx.chat)
        self.assertIsInstance(ctx.chat.agent_cls, CommonQAAgent)
        self.assertIsNone(ctx.chat.checkpointer)

    def test_extra_passthrough(self) -> None:
        """extra 透传：未知字段不会破坏构建上下文。"""
        ctx = _make_ctx(extra={"trace_id": "tx-1"})
        self.assertEqual(ctx.extra, {"trace_id": "tx-1"})

    def test_session_code_can_be_set(self) -> None:
        ctx = _make_ctx(session_code="session-1")
        self.assertEqual(ctx.session_code, "session-1")


class TestChatBuildExtras(unittest.TestCase):
    def test_defaults(self) -> None:
        extras = ChatBuildExtras()
        self.assertIsNone(extras.agent_cls)
        self.assertIsNone(extras.checkpointer)


if __name__ == "__main__":
    unittest.main()
