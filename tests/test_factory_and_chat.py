"""Factory 签名对齐 + execute(kwargs) 契约测试。

对比标准实现 的 tests/services/test_agent_protocol.py：
- build_agent 不再接收 decide/tools，改为 build_type / session_code / resource_manager / checkpointer。
- 图构建依赖由配置（chat_model / tool_codes）+ resource_manager 解析。
- execute 统一收 ExecuteKwargs。
- SESSION 必须带 session_code；DIRECT 不需要；非法 build_type 拒绝。
"""

import unittest

from aidev_lite_sdk.enums import AgentBuildType, AgentType
from aidev_lite_sdk.models import AgentConfig, Decision, ExecuteKwargs
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.chat import ChatCompletionAgent
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from aidev_lite_sdk.services.agent.registry import AgentBuildContext, AgentRegistry, ChatBuildExtras
from aidev_lite_sdk.services.common_agent import CommonQAAgent
from langgraph.checkpoint.memory import InMemorySaver


class TestFactoryAndChat(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.resource_manager = BaseResourceManager(self.client)
        self.resource_manager.register_model("scripted", self._decide("done"))
        self.checkpoint_store = InMemorySaver()
        self.registry = AgentRegistry()
        self.registry.register(AgentType.CHAT, ChatCompletionAgent)
        self.factory = AgentInstanceFactory(self.registry)

    def _decide(self, answer: str):
        return lambda state: Decision(kind="final", answer=answer)

    def _publish(self, agent_code: str = "demo", **overrides) -> None:
        config = {"agent_type": "chat", "chat_model": "scripted", "max_steps": 3, **overrides}
        self.store.publish(agent_code, config)

    def _build(self, agent_code: str = "demo", **overrides):
        return self.factory.build_agent(
            agent_code,
            build_type=AgentBuildType.SESSION,
            session_code="sess-1",
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
            **overrides,
        )

    def test_factory_builds_executable_chat_agent(self) -> None:
        self._publish()
        agent = self._build()

        state = agent.execute(ExecuteKwargs(user_message="hello", session_code="sess-1"))

        self.assertIsInstance(agent, ChatCompletionAgent)
        self.assertEqual(agent.agent_code, "demo")
        self.assertEqual(state["messages"][-1].content, "done")

    def test_unbuilt_seed_cannot_execute(self) -> None:
        with self.assertRaises(RuntimeError):
            ChatCompletionAgent().execute(ExecuteKwargs(user_message="hello"))

    def test_stop_prevents_later_execute(self) -> None:
        self._publish()
        agent = self._build()

        agent.stop()

        with self.assertRaises(RuntimeError):
            agent.execute(ExecuteKwargs(user_message="hello"))

    def test_factory_rejects_unregistered_agent_type(self) -> None:
        self._publish(agent_code="flow-demo", agent_type="flow")

        with self.assertRaisesRegex(RuntimeError, "not registered"):
            self.factory.build_agent(
                "flow-demo",
                build_type=AgentBuildType.SESSION,
                session_code="sess-1",
                resource_manager=self.resource_manager,
            )

    def test_session_build_requires_session_code(self) -> None:
        self._publish()
        with self.assertRaisesRegex(ValueError, "session_code is required"):
            self.factory.build_agent(
                "demo",
                build_type=AgentBuildType.SESSION,
                session_code=None,
                resource_manager=self.resource_manager,
            )

    def test_unsupported_build_type_rejected(self) -> None:
        self._publish()
        with self.assertRaisesRegex(ValueError, "Unsupported build_type"):
            self.factory.build_agent(
                "demo",
                build_type="bogus",  # type: ignore[arg-type]
                session_code="sess-1",
                resource_manager=self.resource_manager,
            )

    def test_direct_build_without_session_code_works(self) -> None:
        self._publish()
        agent = self.factory.build_agent(
            "demo",
            build_type=AgentBuildType.DIRECT,
            resource_manager=self.resource_manager,
        )

        state = agent.execute(ExecuteKwargs(user_message="hello"))

        self.assertEqual(state["messages"][-1].content, "done")

    def test_agent_cls_can_be_overridden(self) -> None:
        """build_agent 显式传 agent_cls 时优先于全局默认。"""
        self._publish()

        class MyAgent(CommonQAAgent):
            @classmethod
            def get_agent_executor(cls, **kwargs):
                return None, {"custom": True}

        agent = self.factory.build_agent(
            "demo",
            build_type=AgentBuildType.SESSION,
            session_code="sess-1",
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
            agent_cls=MyAgent(),
        )

        self.assertEqual(agent.runnable_config["custom"], True)

    def test_double_build_is_safe(self) -> None:
        self._publish()
        agent = self._build()

        agent.build(
            AgentBuildContext(
                agent_code="demo",
                agent_type=AgentType.CHAT,
                resource_manager=self.resource_manager,
                agent_config=AgentConfig(agent_code="demo", chat_model="scripted", max_steps=3),
                chat=ChatBuildExtras(agent_cls=CommonQAAgent()),
            )
        )

        state = agent.execute(ExecuteKwargs(user_message="hello"))
        self.assertEqual(state["messages"][-1].content, "done")

    def test_double_stop_is_safe(self) -> None:
        self._publish()
        agent = self._build()

        agent.stop()
        agent.stop()

        with self.assertRaises(RuntimeError):
            agent.execute(ExecuteKwargs(user_message="hello"))


if __name__ == "__main__":
    unittest.main()