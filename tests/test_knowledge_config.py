"""V7：平台级知识库装配——knowledge_bases 注册 + knowledgebase_ids 配置透传到图。

对应标准的 retrieve_knowledgebase 装配：
- create_application(knowledge_bases={"kb-demo": kb}) 把知识库塞进资源管理器。
- publish 的 knowledgebase_ids → chat.build 里 construct_retriever 解析成检索器。
- knowledge_query_options.top_k → 检索时的 top_k（覆盖图默认值 3）。

全链验证：配置字符串 → 检索器 → 图 knowledge 节点 → 模型收到知识 SystemMessage。
"""

import unittest

from langchain_core.messages import AIMessage, SystemMessage

from aidev_lite_platform.application import create_application
from aidev_lite_sdk.packages.knowledge.store import LocalKnowledgeBase


class RecordingAdapter:
    """记录 invoke 收到的 messages，按 decide 返回 AIMessage。"""

    model_name = "rec"

    def __init__(self, decide):
        self.decide = decide
        self.calls = []

    def invoke(self, messages, *, tools=None, temperature=None, max_tokens=None):
        self.calls.append(list(messages))
        return self.decide(messages)


def _final(messages) -> AIMessage:
    return AIMessage(content="香蕉是黄色的水果 [1]。")


class RecordingRetriever:
    """记录 (query, top_k) 的 callable 检索器（验证 top_k 透传）。"""

    def __init__(self):
        self.calls = []

    def __call__(self, query, top_k):
        self.calls.append((query, top_k))
        return []


class TestKnowledgeConfig(unittest.TestCase):
    def test_knowledgebase_ids_reach_model_as_system_message(self) -> None:
        """publish knowledgebase_ids + 注册知识库 → 模型收到知识 SystemMessage。

        全链：config 字符串 "kb-demo" → construct_retriever → 图检索 → 注入。
        """
        kb = LocalKnowledgeBase(name="kb-demo")
        kb.add_documents("faq.md", ["香蕉是黄色的水果。"])
        adapter = RecordingAdapter(_final)
        app = create_application(
            decide=adapter,
            tools={},
            model_code="rec",
            knowledge_bases={"kb-demo": kb},
        )
        app.publish_agent("demo", {
            "agent_type": "chat",
            "chat_model": "rec",
            "knowledgebase_ids": ["kb-demo"],
        })

        app.chat_service.chat("demo", "sess-1", "香蕉是什么？")

        sys_msgs = [m for m in adapter.calls[0] if isinstance(m, SystemMessage)]
        self.assertEqual(len(sys_msgs), 1)
        self.assertIn("香蕉是黄色的水果", sys_msgs[0].content)
        self.assertIn("[1]", sys_msgs[0].content)

    def test_knowledge_query_options_top_k_reaches_retriever(self) -> None:
        """publish knowledge_query_options={"top_k": 5} → 检索器收到 top_k=5。"""
        spy = RecordingRetriever()
        adapter = RecordingAdapter(_final)
        app = create_application(
            decide=adapter,
            tools={},
            model_code="rec",
            knowledge_bases={"kb-demo": spy},
        )
        app.publish_agent("demo", {
            "agent_type": "chat",
            "chat_model": "rec",
            "knowledgebase_ids": ["kb-demo"],
            "knowledge_query_options": {"top_k": 5},
        })

        app.chat_service.chat("demo", "sess-1", "香蕉是什么？")

        self.assertEqual(spy.calls, [("香蕉是什么？", 5)])

    def test_unregistered_kb_raises(self) -> None:
        """publish 了未注册的知识库 id → chat 构建时抛 KeyError（错误尽早暴露）。"""
        adapter = RecordingAdapter(_final)
        app = create_application(decide=adapter, tools={}, model_code="rec")
        app.publish_agent("demo", {
            "agent_type": "chat",
            "chat_model": "rec",
            "knowledgebase_ids": ["ghost-kb"],
        })

        with self.assertRaises(KeyError):
            app.chat_service.chat("demo", "sess-1", "香蕉是什么？")


if __name__ == "__main__":
    unittest.main()
