"""V2 协议对齐（6/7）：ResourceManagerProtocol 资源协议。

对比标准实现 的 packages/resource_manager/registry.py：
- 协议只描述"必须有什么方法"（契约），不绑定具体实现。
- @runtime_checkable 使 isinstance 可以做鸭子类型检查。
- 实现方按鸭子类型实现即可，不必继承协议。
"""

import unittest

from aidev_lite_sdk.models import AgentConfig
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.packages.resource_manager.registry import ResourceManagerProtocol
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient


class TestResourceManagerProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.store.publish("demo", {"agent_type": "chat", "max_steps": 3})

    def test_base_resource_manager_conforms(self) -> None:
        """默认实现结构上符合协议。"""
        rm = BaseResourceManager(self.client)
        self.assertIsInstance(rm, ResourceManagerProtocol)

    def test_stub_conforms_without_inheritance(self) -> None:
        """鸭子类型实现：只要方法齐全，无需继承协议。"""
        class StubRM:
            def retrieve_agent_config(self, agent_code, version=None) -> dict:
                return {"agent_type": "chat", "max_steps": 3}

            def get_agent_config(self, agent_code, version=None) -> AgentConfig:
                return AgentConfig(agent_code=agent_code, max_steps=3)

            def construct_tool(self, tool_code: str):
                return lambda expr: expr

            def get_adapter(self, chat_model: str):
                return lambda state: None

            def construct_retriever(self, knowledge_base_id: str):
                # V7：协议新增检索器解析，鸭子实现必须同步补齐
                return lambda query, top_k: []

        self.assertIsInstance(StubRM(), ResourceManagerProtocol)

    def test_non_conforming_class_rejected(self) -> None:
        """缺方法的不算实现，isinstance 为 False。"""
        class BadRM:
            pass

        self.assertNotIsInstance(BadRM(), ResourceManagerProtocol)

    def test_stub_missing_tool_method_rejected(self) -> None:
        """只有配置方法、缺工具/模型解析方法的不算实现。"""
        class NoToolRM:
            def retrieve_agent_config(self, agent_code, version=None) -> dict:
                return {}

            def get_agent_config(self, agent_code, version=None) -> AgentConfig:
                return AgentConfig(agent_code=agent_code)

        self.assertNotIsInstance(NoToolRM(), ResourceManagerProtocol)

    def test_get_agent_config_via_protocol(self) -> None:
        """通过协议类型的引用调用，行为不受影响。"""
        rm: ResourceManagerProtocol = BaseResourceManager(self.client)
        config = rm.get_agent_config("demo")
        self.assertEqual(config.agent_code, "demo")
        self.assertEqual(config.max_steps, 3)
        self.assertIsInstance(config, AgentConfig)

    def test_protocol_declares_construct_retriever(self) -> None:
        """V7：协议必须声明 construct_retriever（锁协议新增方法）。"""
        self.assertTrue(callable(getattr(ResourceManagerProtocol, "construct_retriever", None)))

    def test_construct_retriever_via_protocol(self) -> None:
        """V7：协议类型引用下 register→construct 检索器闭环。"""
        rm: ResourceManagerProtocol = BaseResourceManager(self.client)
        rm.register_retriever("kb-demo", lambda query, top_k: [])
        retriever = rm.construct_retriever("kb-demo")
        self.assertEqual(retriever("香蕉", 3), [])


if __name__ == "__main__":
    unittest.main()
