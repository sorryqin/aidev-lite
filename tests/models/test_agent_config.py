"""V2 协议对齐（1/7）：AgentConfig 从 dataclass 迁移到 Pydantic。

对比标准实现：AgentConfig 是 pydantic BaseModel，带字段校验和序列化能力。
本测试验证：
- 是 BaseModel（获得类型校验）
- 新增协议字段有合理默认值
- 保留旧字段（agent_type / max_steps），V1 端到端不破
- frozen 不可变，防止共享配置被意外篡改
- 非法值被 Pydantic 拒绝
"""

import unittest

from pydantic import BaseModel, ValidationError

from aidev_lite_sdk.enums import AgentType
from aidev_lite_sdk.models import AgentConfig


class TestAgentConfigPydantic(unittest.TestCase):
    def test_is_pydantic_model(self) -> None:
        cfg = AgentConfig(agent_code="demo")
        self.assertIsInstance(cfg, BaseModel)

    def test_new_protocol_fields_have_defaults(self) -> None:
        """只传 agent_code，其余协议字段应有合理默认值。"""
        cfg = AgentConfig(agent_code="demo")
        self.assertIsNone(cfg.agent_name)
        self.assertIsNone(cfg.chat_model)
        self.assertIsNone(cfg.non_thinking_llm)
        self.assertEqual(cfg.role_prompts, [])
        self.assertEqual(cfg.tool_codes, [])
        self.assertEqual(cfg.knowledgebase_ids, [])
        self.assertEqual(cfg.temperature, 0.0)
        self.assertEqual(cfg.max_tokens, 2048)
        self.assertEqual(cfg.agent_info, {})

    def test_new_fields_can_be_set(self) -> None:
        cfg = AgentConfig(
            agent_code="demo",
            agent_name="计算器助手",
            chat_model="deepseek-v3",
            role_prompts=["你是计算器"],
            tool_codes=["calculator"],
            temperature=0.5,
            max_tokens=1024,
            agent_info={"owner": "team-a"},
        )
        self.assertEqual(cfg.agent_name, "计算器助手")
        self.assertEqual(cfg.chat_model, "deepseek-v3")
        self.assertEqual(cfg.role_prompts, ["你是计算器"])
        self.assertEqual(cfg.tool_codes, ["calculator"])
        self.assertEqual(cfg.temperature, 0.5)
        self.assertEqual(cfg.max_tokens, 1024)
        self.assertEqual(cfg.agent_info, {"owner": "team-a"})

    def test_old_fields_still_work(self) -> None:
        """V1 依赖的 agent_type / max_steps 仍然保留，端到端不破。"""
        cfg = AgentConfig(agent_code="demo", agent_type="chat", max_steps=5)
        self.assertIs(cfg.agent_type, AgentType.CHAT)
        self.assertEqual(cfg.max_steps, 5)

    def test_frozen_config_is_immutable(self) -> None:
        """配置应不可变：修改会抛异常，防止共享配置被篡改。"""
        cfg = AgentConfig(agent_code="demo")
        self.assertTrue(cfg.model_config.get("frozen"))
        with self.assertRaises(Exception):
            cfg.chat_model = "gpt-5"

    def test_knowledge_query_options_defaults_to_none(self) -> None:
        """V7：knowledge_query_options 默认 None（不配知识库时零开销）。"""
        cfg = AgentConfig(agent_code="demo")
        self.assertIsNone(cfg.knowledge_query_options)

    def test_knowledge_query_options_can_be_set(self) -> None:
        """V7：knowledge_query_options 可设，dict 自动转 KnowledgeQueryOptions。"""
        cfg = AgentConfig(agent_code="demo", knowledge_query_options={"top_k": 5})
        self.assertEqual(cfg.knowledge_query_options.top_k, 5)

    def test_invalid_temperature_rejected(self) -> None:
        """温度越界（>2）应被 Pydantic 拒绝。"""
        with self.assertRaises(ValidationError):
            AgentConfig(agent_code="demo", temperature=3.0)

    def test_negative_max_steps_rejected(self) -> None:
        """max_steps 为负应被拒绝。"""
        with self.assertRaises(ValidationError):
            AgentConfig(agent_code="demo", max_steps=-1)

    def test_model_dump_roundtrip(self) -> None:
        """可序列化回 dict，为后续配置存储/网络传输打基础。"""
        cfg = AgentConfig(agent_code="demo", chat_model="deepseek-v3")
        data = cfg.model_dump()
        self.assertEqual(data["agent_code"], "demo")
        self.assertEqual(data["chat_model"], "deepseek-v3")


if __name__ == "__main__":
    unittest.main()
