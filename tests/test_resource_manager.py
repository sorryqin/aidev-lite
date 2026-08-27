import unittest

from aidev_lite_sdk.enums import AgentType
from aidev_lite_sdk.models import AgentConfig
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager


class TestBaseResourceManager(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.manager = BaseResourceManager(self.client)
        self.store.publish("agent-a", {"agent_type": "chat", "max_steps": 5})

    def test_get_agent_config_returns_agent_config_object(self) -> None:
        config = self.manager.get_agent_config("agent-a")

        self.assertIsInstance(config, AgentConfig)
        self.assertEqual(config.agent_code, "agent-a")
        self.assertEqual(config.agent_type, AgentType.CHAT)
        self.assertEqual(config.max_steps, 5)

    def test_get_agent_config_with_default_values(self) -> None:
        self.store.publish("agent-b", {})

        config = self.manager.get_agent_config("agent-b")

        self.assertEqual(config.agent_type, AgentType.CHAT)
        self.assertEqual(config.max_steps, 3)

    def test_get_agent_config_rejects_invalid_agent_type(self) -> None:
        self.store.publish("bad-agent", {"agent_type": "invalid_type"})

        with self.assertRaises(ValueError):
            self.manager.get_agent_config("bad-agent")

    def test_get_agent_config_rejects_non_positive_max_steps(self) -> None:
        self.store.publish("bad-agent", {"max_steps": 0})

        with self.assertRaises(ValueError):
            self.manager.get_agent_config("bad-agent")

    def test_retrieve_agent_config_version_isolation(self) -> None:
        self.store.publish("agent-a", {"agent_type": "chat", "max_steps": 10})
        self.store.publish("agent-b", {})

        config = self.manager.get_agent_config("agent-b")

        self.assertEqual(config.agent_code, "agent-b")
        self.assertEqual(config.max_steps, 3)

    def test_retrieve_agent_config_returns_dict(self) -> None:
        raw = self.manager.retrieve_agent_config("agent-a")

        self.assertIsInstance(raw, dict)
        self.assertEqual(raw["agent_type"], "chat")

    def test_get_agent_config_with_version(self) -> None:
        config = self.manager.get_agent_config("agent-a", version=1)

        self.assertIsInstance(config, AgentConfig)
        self.assertEqual(config.agent_code, "agent-a")

    def test_platform_extra_fields_do_not_cause_failure(self) -> None:
        self.store.publish("extra-fields", {
            "agent_type": "chat",
            "max_steps": 4,
            "extra_field_1": "unused",
            "extra_field_2": 42,
        })

        config = self.manager.get_agent_config("extra-fields")

        self.assertEqual(config.max_steps, 4)

    def test_register_and_construct_tool(self) -> None:
        """注册工具后可按 code 解析出工具函数（对齐 construct_tool）。"""
        self.manager.register_tool("calculator", lambda expr: "42")

        tool = self.manager.construct_tool("calculator")
        self.assertEqual(tool.invoke({"tool_input": "2+3"}), "42")

    def test_construct_tool_unknown_code_raises(self) -> None:
        """未注册的工具 code 解析时报错。"""
        with self.assertRaises(KeyError):
            self.manager.construct_tool("no-such-tool")

    def test_register_and_get_adapter(self) -> None:
        """注册模型后可按 chat_model 解析出适配器（decide 自动包装）。"""
        def decide(state):
            return None

        self.manager.register_model("demo-model", decide)
        adapter = self.manager.get_adapter("demo-model")
        self.assertIsInstance(adapter, ScriptedModelAdapter)
        self.assertIs(adapter.decide, decide)

    def test_get_adapter_unknown_model_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.manager.get_adapter("no-such-model")

    def test_get_agent_config_assembles_chat_model_and_tools(self) -> None:
        """配置全字段装配：chat_model / tool_codes 从原始 dict 进入 AgentConfig。"""
        self.store.publish("model-agent", {
            "agent_type": "chat",
            "chat_model": "scripted",
            "tool_codes": ["calculator", "search"],
            "max_steps": 5,
        })

        config = self.manager.get_agent_config("model-agent")

        self.assertEqual(config.chat_model, "scripted")
        self.assertEqual(config.tool_codes, ["calculator", "search"])


if __name__ == "__main__":
    unittest.main()
