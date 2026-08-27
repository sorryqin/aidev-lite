"""V5.2：版本透传——可以指定 Agent 版本运行。

对应标准的版本链（ExecuteKwargs.version 为入口，空 = 最新版）：
    HTTP body version → chat_service.chat(version) → factory.build_agent(version)
    → resource_manager.get_agent_config(agent_code, version) → Store 取指定版本。

版本可观察性：注册两个模型 m1 / m2，分别答 "v1 答案" / "v2 答案"；
publish 两版配置，v1 用 m1、v2 用 m2——答案即版本指纹。
"""

import unittest

from langgraph.checkpoint.memory import InMemorySaver

from aidev_lite_sdk.enums import AgentBuildType, AgentType
from aidev_lite_sdk.models import Decision, ExecuteKwargs
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.chat import ChatCompletionAgent
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from aidev_lite_sdk.services.agent.registry import AgentRegistry
from aidev_lite_platform.chat_service import ChatService


def decide_v1(messages) -> Decision:
    return Decision(kind="final", answer="v1 答案")


def decide_v2(messages) -> Decision:
    return Decision(kind="final", answer="v2 答案")


class TestVersionResolution(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.resource_manager = BaseResourceManager(self.client)
        self.resource_manager.register_model("m1", decide_v1)
        self.resource_manager.register_model("m2", decide_v2)
        self.checkpoint_store = InMemorySaver()
        registry = AgentRegistry()
        registry.register(AgentType.CHAT, ChatCompletionAgent)
        self.factory = AgentInstanceFactory(registry)
        self.chat_service = ChatService(
            self.factory, self.resource_manager, self.checkpoint_store
        )

    def _publish_two_versions(self) -> None:
        self.store.publish("demo", {"agent_type": "chat", "chat_model": "m1", "max_steps": 3})
        self.store.publish("demo", {"agent_type": "chat", "chat_model": "m2", "max_steps": 3})

    def test_get_agent_config_returns_latest_by_default(self) -> None:
        """version 为空 = 最新版。"""
        self._publish_two_versions()

        config = self.resource_manager.get_agent_config("demo")

        self.assertEqual(config.chat_model, "m2")

    def test_get_agent_config_with_explicit_version(self) -> None:
        self._publish_two_versions()

        config = self.resource_manager.get_agent_config("demo", version=1)

        self.assertEqual(config.chat_model, "m1")

    def test_build_agent_with_version_runs_that_config(self) -> None:
        """factory.build_agent(version=1) → 用的是 v1 的模型（答 v1 答案）。"""
        self._publish_two_versions()

        agent = self.factory.build_agent(
            "demo",
            build_type=AgentBuildType.SESSION,
            session_code="s1",
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
            version=1,
        )
        result = agent.execute(ExecuteKwargs(session_code="s1", user_message="hi"))

        self.assertEqual(result["messages"][-1].content, "v1 答案")

    def test_build_agent_without_version_runs_latest(self) -> None:
        self._publish_two_versions()

        agent = self.factory.build_agent(
            "demo",
            build_type=AgentBuildType.SESSION,
            session_code="s2",
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
        )
        result = agent.execute(ExecuteKwargs(session_code="s2", user_message="hi"))

        self.assertEqual(result["messages"][-1].content, "v2 答案")

    def test_chat_service_passes_version(self) -> None:
        """chat_service.chat(version=...) 一路透传到构建。"""
        self._publish_two_versions()

        v1 = self.chat_service.chat("demo", "s3", "hi", version=1)
        latest = self.chat_service.chat("demo", "s4", "hi")

        self.assertEqual(v1.answer, "v1 答案")
        self.assertEqual(latest.answer, "v2 答案")


if __name__ == "__main__":
    unittest.main()
