"""V5.2：平台字段映射参数化测试。

对应标准实现 resource_manager/base.py 的 get_agent_config 字段装配：
原始平台 dict → Pydantic AgentConfig 的映射关系固定，且平台额外字段不破坏装配。
用 subTest 对多组 raw 配置参数化断言，覆盖版本维度。
"""

import unittest

from aidev_lite_sdk.enums import AgentType
from aidev_lite_sdk.models import AgentConfig
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager


def make_manager():
    store = InMemoryAgentConfigStore()
    client = LocalPlatformClient(store)
    return BaseResourceManager(client), store


class TestFieldMapping(unittest.TestCase):
    def setUp(self) -> None:
        self.manager, self.store = make_manager()

    # (raw 平台 dict, 期望的 AgentConfig 字段子集)
    MAPPING_CASES = [
        # 空配置 → 默认值
        ({}, {
            "agent_type": AgentType.CHAT,
            "max_steps": 3,
            "temperature": 0.0,
            "max_tokens": 2048,
            "tool_codes": [],
            "role_prompts": [],
            "chat_model": None,
        }),
        # 最小有效配置
        ({"agent_type": "chat", "chat_model": "openai", "max_steps": 5}, {
            "agent_type": AgentType.CHAT,
            "chat_model": "openai",
            "max_steps": 5,
        }),
        # 全字段配置
        ({
            "agent_type": "chat",
            "agent_name": "测试 Agent",
            "chat_model": "openai",
            "non_thinking_llm": "fast-model",
            "role_prompts": ["p1", "p2"],
            "tool_codes": ["a", "b"],
            "knowledgebase_ids": ["kb1"],
            "temperature": 0.7,
            "max_tokens": 1000,
        }, {
            "agent_name": "测试 Agent",
            "chat_model": "openai",
            "non_thinking_llm": "fast-model",
            "role_prompts": ["p1", "p2"],
            "tool_codes": ["a", "b"],
            "knowledgebase_ids": ["kb1"],
            "temperature": 0.7,
            "max_tokens": 1000,
        }),
        # 平台额外字段不破坏装配
        ({"agent_type": "chat", "unknown_field": "x", "extra": {"a": 1}, "otel_info": {}}, {
            "agent_type": AgentType.CHAT,
            "max_steps": 3,
        }),
    ]

    def test_field_mapping_cases(self) -> None:
        for i, (raw, expected) in enumerate(self.MAPPING_CASES):
            with self.subTest(case=i, raw=raw):
                self.store.publish(f"agent-{i}", raw)
                config = self.manager.get_agent_config(f"agent-{i}")
                self.assertIsInstance(config, AgentConfig)
                for field, value in expected.items():
                    self.assertEqual(getattr(config, field), value, f"field: {field}")

    def test_knowledge_query_options_mapping(self) -> None:
        """V7：raw 的 knowledge_query_options dict → config.knowledge_query_options.top_k。"""
        self.store.publish("kb-agent", {
            "agent_type": "chat",
            "knowledge_query_options": {"top_k": 3},
        })
        config = self.manager.get_agent_config("kb-agent")
        self.assertEqual(config.knowledge_query_options.top_k, 3)

    def test_versioned_field_mapping(self) -> None:
        """同一 agent 两版本字段不同，参数化按版本断言。"""
        self.store.publish("v-agent", {"agent_type": "chat", "chat_model": "m1", "max_steps": 3})
        self.store.publish("v-agent", {"agent_type": "chat", "chat_model": "m2", "max_steps": 9})

        for version, chat_model, max_steps in [(1, "m1", 3), (2, "m2", 9)]:
            with self.subTest(version=version):
                config = self.manager.get_agent_config("v-agent", version=version)
                self.assertEqual(config.chat_model, chat_model)
                self.assertEqual(config.max_steps, max_steps)


if __name__ == "__main__":
    unittest.main()
