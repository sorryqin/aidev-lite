"""V3：真实 LangGraph 图运行时测试（替代手写 while 循环）。

对应标准的 core/graphs/react/graph.py：
- ReActAgentBuilder.build() 返回 (compiled_graph, RunnableConfig)。
- 图结构：START → model；model → (should_continue) → tools / END；tools → model。
- 消息用 Annotated[list, add_messages] 自动合并；工具结果以 ToolMessage 进入历史。
- 超限走 recursion_limit，不再返回 status="stopped"。
"""

import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig

from aidev_lite_sdk.core.graphs.react.graph import ReActAgentBuilder
from aidev_lite_sdk.models import Decision
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter


def final_decide(messages) -> Decision:
    """Fake Model：直接返回最终答案。"""
    return Decision(kind="final", answer="done")


def tool_then_final(messages) -> Decision:
    """Fake Model：先调用 echo 工具，拿到结果后再给最终答案。"""
    if not isinstance(messages[-1], ToolMessage):
        return Decision(kind="tool", tool_name="echo", tool_input="hi")
    return Decision(kind="final", answer=messages[-1].content)


class TestLangGraphRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self.checkpointer = InMemorySaver()

    def _build(self, decide, tools, max_steps=3, **kwargs):
        """构建 (compiled_graph, config)。"""
        builder = ReActAgentBuilder(ScriptedModelAdapter(decide), tools, max_steps=max_steps, **kwargs)
        return builder.build(checkpointer=self.checkpointer)

    def _config(self, thread_id: str = "t1") -> RunnableConfig:
        """给 build 返回的 config 补上 thread_id（图配了 checkpointer 后必须带）。"""
        config = RunnableConfig(configurable={"thread_id": thread_id})
        config["recursion_limit"] = 20
        return config

    def test_build_returns_compiled_graph_and_config(self) -> None:
        """build() 返回 (compiled_graph, RunnableConfig)。"""
        graph, config = self._build(final_decide, {})

        self.assertTrue(hasattr(graph, "invoke"))
        # RunnableConfig 在 langchain-core 里是 TypedDict，不支持 isinstance；
        # 用 dict 检查 + 存在 recursion_limit 验证它是运行配置。
        self.assertIsInstance(config, dict)
        self.assertIn("recursion_limit", config)

    def test_direct_final_answer(self) -> None:
        """model → END：无工具，直接出答案。"""
        graph, _ = self._build(final_decide, {})
        config = self._config()

        result = graph.invoke(
            {"messages": [HumanMessage(content="hello")]},
            config=config,
        )

        self.assertEqual(result["messages"][-1].content, "done")
        self.assertEqual(result["messages"][-1].type, "ai")

    def test_tool_then_final(self) -> None:
        """model → tools → model → END：工具调用后给答案。"""
        graph, _ = self._build(tool_then_final, {"echo": lambda value: value})
        config = self._config()

        result = graph.invoke(
            {"messages": [HumanMessage(content="use tool")]},
            config=config,
        )

        # 历史里应包含 ToolMessage（观察结果进入消息流）
        self.assertTrue(
            any(isinstance(m, ToolMessage) for m in result["messages"])
        )
        self.assertEqual(result["messages"][-1].content, "hi")

    def test_thread_id_resumes_history(self) -> None:
        """InMemorySaver + thread_id：多轮对话自动续接。"""
        graph, _ = self._build(final_decide, {})
        config = RunnableConfig(configurable={"thread_id": "sess-1"})

        graph.invoke(
            {"messages": [HumanMessage(content="first")]},
            config=config,
        )
        result = graph.invoke(
            {"messages": [HumanMessage(content="second")]},
            config=config,
        )

        # 两条用户消息都在历史里
        contents = [m.content for m in result["messages"]]
        self.assertIn("first", contents)
        self.assertIn("second", contents)

    def test_different_threads_are_isolated(self) -> None:
        """不同 thread_id 互不干扰。"""
        graph, _ = self._build(final_decide, {})
        config_a = RunnableConfig(configurable={"thread_id": "sess-a"})
        config_b = RunnableConfig(configurable={"thread_id": "sess-b"})

        graph.invoke({"messages": [HumanMessage(content="msg-a")]}, config=config_a)
        graph.invoke({"messages": [HumanMessage(content="msg-b")]}, config=config_b)

        result_b = graph.invoke(
            {"messages": [HumanMessage(content="msg-b2")]}, config=config_b
        )
        contents = [m.content for m in result_b["messages"]]
        self.assertIn("msg-b", contents)
        self.assertNotIn("msg-a", contents)

    def test_unknown_tool_raises(self) -> None:
        """模型请求未注册工具 → KeyError。"""
        def decide_unknown(messages) -> Decision:
            return Decision(kind="tool", tool_name="ghost", tool_input="x")

        graph, _ = self._build(decide_unknown, {})
        config = self._config()

        with self.assertRaises(KeyError):
            graph.invoke(
                {"messages": [HumanMessage(content="hi")]},
                config=config,
            )

    def test_recursion_limit_stops_runaway_loop(self) -> None:
        """模型持续请求工具 → recursion_limit 上限中断（替代 max_steps 手写 while）。"""
        def loop_decide(messages) -> Decision:
            return Decision(kind="tool", tool_name="echo", tool_input="again")

        graph, _ = self._build(loop_decide, {"echo": lambda value: value}, max_steps=1)
        config = RunnableConfig(configurable={"thread_id": "loop-1"})
        # 显式限制（与 build() 的 max_steps*2+2=4 一致）：不设会走默认大
        # recursion_limit，几十步 × 消息累积的 checkpoint 开销滚到 ~100s
        config["recursion_limit"] = 4

        # 递归超限抛异常，而不是无限循环
        with self.assertRaises(Exception) as ctx:
            graph.invoke(
                {"messages": [HumanMessage(content="loop")]},
                config=config,
            )
        self.assertIn("recursion", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()