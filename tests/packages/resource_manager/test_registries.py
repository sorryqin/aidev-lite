"""V2 协议对齐（7/7 Part B 基础）：ToolRegistry + ModelRegistry。

对应标准实现：
- ToolRegistry.construct(tool_code) 对应 resource_manager.construct_tool。
- ModelRegistry.get(chat_model) 对应 ChatModel.get_setup_instance(model=code)。
- Lite 简化：模型即 decide 函数（V4 换真实 LLM 时演化为模型适配器）。
"""

import unittest

from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.knowledge.store import LocalKnowledgeBase
from aidev_lite_sdk.packages.model_management.adapter import (
    ChatModelAdapter,
    ScriptedModelAdapter,
)
from aidev_lite_sdk.packages.resource_manager.registries import (
    KnowledgeRegistry,
    ModelRegistry,
    ToolRegistry,
)


class TestToolRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ToolRegistry()
        self.registry.register("calculator", lambda expr: "42")

    def test_construct_returns_registered_tool(self) -> None:
        tool = self.registry.construct("calculator")
        self.assertEqual(tool.invoke({"tool_input": "2+3"}), "42")

    def test_construct_unknown_code_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.registry.construct("no-such-tool")

    def test_build_map_resolves_multiple_codes(self) -> None:
        self.registry.register("search", lambda q: "hit")
        tool_map = self.registry.build_map(["calculator", "search"])
        self.assertEqual(tool_map["calculator"].invoke({"tool_input": "1"}), "42")
        self.assertEqual(tool_map["search"].invoke({"tool_input": "q"}), "hit")

    def test_build_map_missing_code_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.registry.build_map(["calculator", "ghost"])


class TestModelRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ModelRegistry()
        self.decide = lambda state: Decision(kind="final", answer="ok")
        self.registry.register("scripted", self.decide)

    def test_register_decide_auto_wraps_to_adapter(self) -> None:
        """传 decide 函数时自动包成 ScriptedModelAdapter。"""
        adapter = self.registry.get("scripted")
        self.assertIsInstance(adapter, ScriptedModelAdapter)
        self.assertIs(adapter.decide, self.decide)

    def test_get_returns_chat_model_adapter(self) -> None:
        """注册表解析结果符合 ChatModelAdapter 协议。"""
        self.assertIsInstance(self.registry.get("scripted"), ChatModelAdapter)

    def test_register_adapter_stored_as_is(self) -> None:
        """已适配器（有 invoke）的直接存，不重复包装。"""
        adapter = ScriptedModelAdapter(self.decide)
        self.registry.register("adapted", adapter)
        self.assertIs(self.registry.get("adapted"), adapter)

    def test_get_unknown_model_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.registry.get("no-such-model")


class TestKnowledgeRegistry(unittest.TestCase):
    """V7：知识库注册表，与 ToolRegistry/ModelRegistry 对称。

    - register LocalKnowledgeBase → construct 返回绑定 search 的检索器。
    - register 普通 callable → 原样（测试假函数不经包装）。
    - construct 未注册 → KeyError（对齐 construct_tool 的错误风格）。
    """

    def setUp(self) -> None:
        self.registry = KnowledgeRegistry()
        self.kb = LocalKnowledgeBase(name="kb-test")
        self.kb.add_documents("faq.md", ["香蕉是黄色的水果。"])

    def test_register_knowledge_base_construct_returns_retriever(self) -> None:
        """注册知识库 → construct 返回可调用检索器，能召回块。"""
        self.registry.register("kb-demo", self.kb)
        retriever = self.registry.construct("kb-demo")
        hits = retriever("香蕉", top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].source, "faq.md")

    def test_register_callable_kept_as_is(self) -> None:
        """普通 callable 检索器原样保存，不做包装。"""
        def fake_retriever(query, top_k):
            return []

        self.registry.register("fake", fake_retriever)
        self.assertIs(self.registry.construct("fake"), fake_retriever)

    def test_construct_unknown_kb_raises(self) -> None:
        """未注册的知识库 construct 抛 KeyError。"""
        with self.assertRaises(KeyError):
            self.registry.construct("no-such-kb")

    def test_build_map_resolves_multiple_kbs(self) -> None:
        """build_map 把一批 kb_id 解析成 {id: 检索器}。"""
        def other_retriever(query, top_k):
            return []

        self.registry.register("a", self.kb)
        self.registry.register("b", other_retriever)
        m = self.registry.build_map(["a", "b"])
        self.assertEqual(len(m), 2)
        self.assertEqual(m["a"]("香蕉", top_k=1)[0].source, "faq.md")
        self.assertIs(m["b"], other_retriever)

    def test_register_non_retriever_raises(self) -> None:
        """既不是 callable 也没有 .search 的对象注册时抛 TypeError。"""
        with self.assertRaises(TypeError):
            self.registry.register("bad", object())


if __name__ == "__main__":
    unittest.main()
