import unittest

from aidev_lite_sdk.enums import AgentBuildType, AgentType
from aidev_lite_sdk.models import Decision, ExecuteKwargs
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.chat import ChatCompletionAgent
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from aidev_lite_sdk.services.agent.registry import AgentRegistry


class TestFactoryIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.resource_manager = BaseResourceManager(self.client)
        self.resource_manager.register_model(
            "scripted", lambda state: Decision(kind="final", answer="hello")
        )
        self.registry = AgentRegistry()
        self.registry.register(AgentType.CHAT, ChatCompletionAgent)
        self.factory = AgentInstanceFactory(self.registry)

    def _build(self, agent_code: str = "agent-a", session_code: str = "s1"):
        return self.factory.build_agent(
            agent_code,
            build_type=AgentBuildType.SESSION,
            session_code=session_code,
            resource_manager=self.resource_manager,
        )

    def test_build_with_latest_version(self) -> None:
        self.store.publish("agent-a", {"agent_type": "chat", "chat_model": "scripted", "max_steps": 5})

        agent = self._build()

        state = agent.execute(ExecuteKwargs(user_message="hi"))
        self.assertEqual(state["messages"][-1].content, "hello")

    def test_build_uses_latest_config_version(self) -> None:
        """版本路由在配置层：get_agent_config 默认取最新版，可指定 version。"""
        self.store.publish("agent-a", {"agent_type": "chat", "chat_model": "scripted", "max_steps": 3})
        self.store.publish("agent-a", {"agent_type": "chat", "chat_model": "scripted", "max_steps": 10})

        latest = self.resource_manager.get_agent_config("agent-a")
        v1 = self.resource_manager.get_agent_config("agent-a", version=1)

        self.assertEqual(latest.max_steps, 10)
        self.assertEqual(v1.max_steps, 3)

    def test_missing_agent_code_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.factory.build_agent(
                "nonexistent",
                build_type=AgentBuildType.SESSION,
                session_code="s1",
                resource_manager=self.resource_manager,
            )


if __name__ == "__main__":
    unittest.main()