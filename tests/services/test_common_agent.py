"""V2 协议对齐（7/7）Part A：CommonAgentProtocol + CommonQAAgent。

对比标准实现 的 services/common_agent/：
- CommonAgentProtocol：通用 agent 实例契约，约束 get_agent_executor 行为。
- CommonQAAgent：默认实现，用 decide/tools/max_steps 构建 ReAct 图。
- common_agent_factory：持有默认实例，replace_defaults 可整体替换（不污染全局，测试恢复）。
"""

import unittest

from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter
from aidev_lite_sdk.services.common_agent import (
    CommonAgentProtocol,
    CommonQAAgent,
    common_agent_factory,
)


def _decide(state) -> Decision:
    return Decision(kind="final", answer="ok")


class TestCommonAgentProtocol(unittest.TestCase):
    def test_common_qa_agent_conforms(self) -> None:
        """默认实现符合协议（结构化兼容，可 isinstance）。"""
        self.assertIsInstance(CommonQAAgent(), CommonAgentProtocol)

    def test_protocol_rejects_non_conforming(self) -> None:
        class Bad:
            pass

        self.assertNotIsInstance(Bad(), CommonAgentProtocol)

    def test_get_agent_executor_builds_graph(self) -> None:
        """get_agent_executor 返回 (编译后的图, 运行配置)。"""
        graph, config = CommonQAAgent.get_agent_executor(
            adapter=ScriptedModelAdapter(_decide),
            tools={},
            max_steps=3,
        )
        # V3：返回 LangGraph 编译后的图（有 invoke）与带 recursion_limit 的配置
        self.assertTrue(hasattr(graph, "invoke"))
        self.assertIn("recursion_limit", config)


class TestCommonAgentFactory(unittest.TestCase):
    def setUp(self) -> None:
        # 记住全局默认，测试后恢复，避免污染其他测试
        self.original = common_agent_factory.get()

    def tearDown(self) -> None:
        common_agent_factory.replace_defaults(self.original)

    def test_default_is_common_qa_agent(self) -> None:
        self.assertIsInstance(common_agent_factory.get(), CommonQAAgent)

    def test_replace_defaults_swaps_implementation(self) -> None:
        """替换默认实现：不改 ChatCompletionAgent 就能换图构建逻辑。"""
        class MyAgent(CommonQAAgent):
            @classmethod
            def get_agent_executor(cls, **kwargs):
                return None, {"custom": True}

        common_agent_factory.replace_defaults(MyAgent())
        self.assertIsInstance(common_agent_factory.get(), MyAgent)


if __name__ == "__main__":
    unittest.main()
