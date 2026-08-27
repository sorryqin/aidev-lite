"""V7：knowledge 节点接入 ReAct 图。

对应标准实现（core/graphs/react/graph.py 的 _build_state_graph）：
- 配置知识库时 START → knowledge → model 无条件边，每轮开头只跑一次，
  不进 ReAct 工具循环。
- 检索结果写 state 字段（knowledge_content/reference_doc），**不进 messages**；
  模型节点调用时从 state 读出拼 SystemMessage（context_assembly 思路）。

用 RecordingAdapter 记录 invoke 收到的 messages，验证：
1. 知识以 SystemMessage 注入模型输入，且不写进最终消息历史。
2. 无知识配置 / 无召回 → 不注入。
3. knowledge 节点每轮只跑一次（工具循环复用同一份知识）。
4. 检索 query 取最后一条 HumanMessage。
5. checkpointer 下：上一轮有召回、本轮无召回 → 本轮不注入旧知识。
6. 全链：模型依据注入的知识回答含 [1] → 最终答案含 [1]。
"""

import unittest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from aidev_lite_sdk.core.graphs.react.graph import ReActAgentBuilder
from aidev_lite_sdk.packages.knowledge.models import RetrievedChunk


def calculator(expression: str) -> str:
    """本地计算工具（图级工具：单参数，ensure_structured_tool 包 tool_input）。"""
    return str(eval(expression))


def _tool_then_final(messages) -> AIMessage:
    """LLM 式 decide：没看到工具结果 → 发 tool_call；看到 → 出答案。"""
    if isinstance(messages[-1], ToolMessage):
        return AIMessage(content=f"答案是 {messages[-1].content}")
    return AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"tool_input": "2+3"}, "id": "call_calc"}],
    )


class RecordingAdapter:
    """记录 invoke 收到的 messages，按 decide 返回 AIMessage。"""

    model_name = "rec"

    def __init__(self, decide):
        self.decide = decide
        self.calls = []  # 每次调用收到的消息列表

    def invoke(self, messages, *, tools=None, temperature=None, max_tokens=None):
        self.calls.append(list(messages))
        return self.decide(messages)


class FakeRetriever:
    """固定结果假检索器。"""

    def __init__(self, results):
        self.results = results

    def __call__(self, query, top_k):
        return self.results


class CountingRetriever:
    """记录调用次数，返回固定结果。"""

    def __init__(self, results):
        self.results = results
        self.calls = 0

    def __call__(self, query, top_k):
        self.calls += 1
        return self.results


class QuerySpyRetriever:
    """记录每次被调用的 query。"""

    def __init__(self, results):
        self.results = results
        self.queries = []

    def __call__(self, query, top_k):
        self.queries.append(query)
        return self.results


def _chunk(text: str, source: str = "banana.md", index: int = 1) -> RetrievedChunk:
    return RetrievedChunk(source=source, text=text, score=0.9, index=index)


def _build(adapter, *, retrievers=None, top_k=3, checkpointer=None):
    """构造图并 build，返回 (compiled_graph, config)。

    knowledge_retrievers 参数显式传（None 也传），让"无知识配置"路径
    也在同一个代码路径下被测到。
    """
    builder = ReActAgentBuilder(
        adapter,
        tools={"calculator": calculator},
        max_steps=3,
        knowledge_retrievers=retrievers,
        knowledge_top_k=top_k,
    )
    return builder.build(checkpointer=checkpointer)


def _config(thread_id: str = "t1") -> RunnableConfig:
    config = RunnableConfig(configurable={"thread_id": thread_id})
    config["recursion_limit"] = 20
    return config


class TestKnowledgeNode(unittest.TestCase):
    def test_knowledge_injected_but_not_in_history(self) -> None:
        """知识以 SystemMessage 注入模型输入，但不写进最终消息历史。

        锁两个关键行为：
        - _model_node 调用时把 knowledge_content 拼成 SystemMessage 前置。
        - knowledge_content 走 state 字段，add_messages 不会把它混进历史。
        """
        adapter = RecordingAdapter(lambda messages: AIMessage(content="香蕉是黄色的水果。"))
        retriever = FakeRetriever([_chunk("香蕉是黄色的水果。")])
        graph, cfg = _build(adapter, retrievers={"kb-demo": retriever})

        result = graph.invoke(
            {"messages": [HumanMessage(content="香蕉是什么？")]},
            config=_config(),
        )

        # 模型首调收到 1 条 SystemMessage，含文档文本与 [1] 编号
        first_call = adapter.calls[0]
        sys_msgs = [m for m in first_call if isinstance(m, SystemMessage)]
        self.assertEqual(len(sys_msgs), 1)
        self.assertIn("香蕉是黄色的水果", sys_msgs[0].content)
        self.assertIn("[1]", sys_msgs[0].content)
        # SystemMessage 不进最终消息历史（result["messages"] 无 system）
        self.assertFalse(any(isinstance(m, SystemMessage) for m in result["messages"]))
        self.assertIsInstance(result["messages"][-1], AIMessage)

    def test_no_knowledge_config_no_injection(self) -> None:
        """没配置知识库 → 模型输入无 SystemMessage。"""
        adapter = RecordingAdapter(lambda messages: AIMessage(content="我不知道。"))
        graph, _ = _build(adapter, retrievers=None)

        graph.invoke(
            {"messages": [HumanMessage(content="香蕉是什么？")]},
            config=_config(),
        )

        self.assertFalse(any(isinstance(m, SystemMessage) for m in adapter.calls[0]))

    def test_no_recall_no_injection(self) -> None:
        """检索器返回空（无召回）→ 不注入知识。"""
        adapter = RecordingAdapter(lambda messages: AIMessage(content="没有相关知识。"))
        empty = FakeRetriever([])
        graph, _ = _build(adapter, retrievers={"kb-demo": empty})

        graph.invoke(
            {"messages": [HumanMessage(content="量子纠缠是什么？")]},
            config=_config(),
        )

        self.assertFalse(any(isinstance(m, SystemMessage) for m in adapter.calls[0]))

    def test_knowledge_runs_once_per_round_across_tool_loop(self) -> None:
        """knowledge 节点每轮只跑一次；工具循环的第二次 model 调用复用同一份知识。

        START → knowledge → model → tools → model：检索只发生 1 次，
        但两次 model 调用都拿到知识 SystemMessage（knowledge_content 留在 state）。
        """
        counting = CountingRetriever([_chunk("香蕉是黄色的水果。")])
        adapter = RecordingAdapter(_tool_then_final)
        graph, _ = _build(adapter, retrievers={"kb-demo": counting})

        result = graph.invoke(
            {"messages": [HumanMessage(content="香蕉是什么？")]},
            config=_config(),
        )

        self.assertEqual(counting.calls, 1)          # 每轮只检索一次
        self.assertEqual(len(adapter.calls), 2)      # 工具往返 → 2 次 model 调用
        for call in adapter.calls:                    # 两次都拿到知识
            self.assertTrue(
                any(isinstance(m, SystemMessage) and "香蕉是黄色的水果" in m.content for m in call)
            )
        self.assertEqual(result["messages"][-1].content, "答案是 5")

    def test_query_uses_last_human_message(self) -> None:
        """检索 query 取最后一条 HumanMessage（会话续接时不是第一条）。"""
        spy = QuerySpyRetriever([_chunk("香蕉是黄色的水果。")])
        adapter = RecordingAdapter(lambda messages: AIMessage(content="好的。"))
        graph, cfg = _build(adapter, retrievers={"kb-demo": spy}, checkpointer=InMemorySaver())
        cfg = _config("t-multi")

        graph.invoke({"messages": [HumanMessage(content="香蕉是什么颜色？")]}, config=cfg)
        graph.invoke({"messages": [HumanMessage(content="苹果呢？")]}, config=cfg)

        self.assertEqual(spy.queries, ["香蕉是什么颜色？", "苹果呢？"])

    def test_stale_knowledge_cleared_on_no_recall(self) -> None:
        """checkpointer 下：上一轮有召回、本轮无召回 → 本轮不再注入旧知识。

        锁 _knowledge_node 必须**始终**写回 knowledge_content（无召回写 None），
        否则 checkpoint 里上一轮的知识残留会污染本轮模型输入。
        """
        retriever = FakeRetriever([_chunk("香蕉是黄色的水果。")])
        adapter = RecordingAdapter(lambda messages: AIMessage(content="答案。"))
        graph, cfg = _build(adapter, retrievers={"kb-demo": retriever}, checkpointer=InMemorySaver())
        cfg = _config("t-stale")

        # 第一轮：有召回 → 注入知识
        graph.invoke({"messages": [HumanMessage(content="香蕉是什么？")]}, config=cfg)
        self.assertTrue(
            any(isinstance(m, SystemMessage) and "香蕉" in m.content for m in adapter.calls[0])
        )

        # 第二轮：检索器变空 → 不得注入上一轮的知识
        retriever.results = []
        graph.invoke({"messages": [HumanMessage(content="量子纠缠是什么？")]}, config=cfg)
        self.assertFalse(any(isinstance(m, SystemMessage) for m in adapter.calls[1]))

    def test_answer_includes_inline_citation(self) -> None:
        """全链：模型依据注入的知识回答并标 [1] → 最终答案含 [1]（内联引用链路通）。"""

        def cited_decide(messages) -> AIMessage:
            sys_msgs = [m for m in messages if isinstance(m, SystemMessage)]
            if sys_msgs and "[1]" in sys_msgs[-1].content:
                return AIMessage(content="香蕉是黄色的水果 [1]。")
            return AIMessage(content="我不知道。")

        adapter = RecordingAdapter(cited_decide)
        retriever = FakeRetriever([_chunk("香蕉是黄色的水果。")])
        graph, _ = _build(adapter, retrievers={"kb-demo": retriever})

        result = graph.invoke(
            {"messages": [HumanMessage(content="香蕉是什么？")]},
            config=_config(),
        )

        self.assertIn("[1]", result["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()
