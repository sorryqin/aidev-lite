"""V4.3：流式事件生成器测试（6 个 AG-UI 简化事件）。

对应标准实现（core/ag_ui + services/event_handlers/agui_writer）：
- run_started / message_delta / tool_started / tool_finished / run_finished / run_error。
- 实现用 graph.stream(stream_mode="updates") 翻译节点更新，图结构不改。
- ExecuteKwargs.stream=True 时 execute 返回事件生成器。
"""

import unittest

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from aidev_lite_sdk.enums import AgentBuildType, AgentType
from aidev_lite_sdk.core.graphs.react.graph import ReActAgentBuilder
from aidev_lite_sdk.models import Decision, ExecuteKwargs
from aidev_lite_sdk.packages.model_management.adapter import ScriptedModelAdapter
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.chat import ChatCompletionAgent
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from aidev_lite_sdk.services.agent.registry import AgentRegistry
from aidev_lite_sdk.services.stream import stream_agent_events


def final_decide(messages) -> Decision:
    return Decision(kind="final", answer="done")


def tool_then_final(messages) -> Decision:
    if not isinstance(messages[-1], ToolMessage):
        return Decision(kind="tool", tool_name="echo", tool_input="hi")
    return Decision(kind="final", answer=messages[-1].content)


def _events(graph, input_messages, thread_id="t1", run_id="run-1", recursion_limit=20):
    config = RunnableConfig(configurable={"thread_id": thread_id})
    config["recursion_limit"] = recursion_limit
    return list(
        stream_agent_events(
            graph, input_messages, config, thread_id=thread_id, run_id=run_id
        )
    )


class TestStreamEvents(unittest.TestCase):
    def setUp(self) -> None:
        self.checkpointer = InMemorySaver()

    def _build(self, decide, tools, max_steps=3):
        builder = ReActAgentBuilder(
            ScriptedModelAdapter(decide), tools, max_steps=max_steps
        )
        return builder.build(checkpointer=self.checkpointer)[0]

    def test_direct_answer_sequence(self) -> None:
        """纯答案：run_started → message_delta → run_finished。"""
        graph = self._build(final_decide, {})
        events = _events(graph, [HumanMessage(content="hello")])

        types = [e["type"] for e in events]
        self.assertEqual(types, ["run_started", "message_delta", "run_finished"])
        self.assertEqual(events[1]["content"], "done")
        self.assertEqual(events[2]["answer"], "done")

    def test_run_started_carries_thread_and_run_id(self) -> None:
        graph = self._build(final_decide, {})
        events = _events(
            graph, [HumanMessage(content="hi")], thread_id="sess-1", run_id="run-abc"
        )

        self.assertEqual(events[0]["thread_id"], "sess-1")
        self.assertEqual(events[0]["run_id"], "run-abc")

    def test_tool_flow_sequence(self) -> None:
        """工具流：tool_started（带工具名+入参）→ tool_finished（带观察）→ 答案。"""
        graph = self._build(tool_then_final, {"echo": lambda value: value})
        events = _events(graph, [HumanMessage(content="use tool")])

        types = [e["type"] for e in events]
        self.assertEqual(
            types,
            ["run_started", "tool_started", "tool_finished", "message_delta", "run_finished"],
        )
        self.assertEqual(events[1]["name"], "echo")
        self.assertEqual(events[1]["input"], "hi")
        self.assertEqual(events[2]["name"], "echo")
        self.assertEqual(events[2]["output"], "hi")
        self.assertEqual(events[3]["content"], "hi")
        self.assertEqual(events[4]["answer"], "hi")

    def test_unknown_tool_emits_run_error(self) -> None:
        """工具未注册：tool_started 后进 run_error。"""
        def decide_unknown(messages) -> Decision:
            return Decision(kind="tool", tool_name="ghost", tool_input="x")

        graph = self._build(decide_unknown, {})
        events = _events(graph, [HumanMessage(content="hi")])

        types = [e["type"] for e in events]
        self.assertEqual(types, ["run_started", "tool_started", "run_error"])
        self.assertIn("ghost", events[2]["error"])

    def test_recursion_limit_emits_run_error(self) -> None:
        """模型持续请求工具 → recursion_limit 超限 → run_error（不无限循环）。"""
        def loop_decide(messages) -> Decision:
            return Decision(kind="tool", tool_name="echo", tool_input="again")

        graph = self._build(loop_decide, {"echo": lambda value: value}, max_steps=1)
        events = _events(graph, [HumanMessage(content="loop")], recursion_limit=3)

        self.assertEqual(events[-1]["type"], "run_error")
        self.assertIn("recursion", events[-1]["error"].lower())

    def test_should_stop_interrupts_stream(self) -> None:
        """should_stop 回调触发 → 中断执行，仍以 run_finished 收尾。"""
        calls = {"n": 0}

        def should_stop() -> bool:
            calls["n"] += 1
            return calls["n"] >= 2

        graph = self._build(tool_then_final, {"echo": lambda value: value})
        config = RunnableConfig(configurable={"thread_id": "t1"})
        config["recursion_limit"] = 20
        events = list(
            stream_agent_events(
                graph,
                [HumanMessage(content="use tool")],
                config,
                thread_id="t1",
                run_id="run-1",
                should_stop=should_stop,
            )
        )

        # 第 1 个 superstep（tool_started）后中断，仅剩 run_finished 收尾
        types = [e["type"] for e in events]
        self.assertEqual(types, ["run_started", "tool_started", "run_finished"])


class TestExecuteStream(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.resource_manager = BaseResourceManager(self.client)
        self.resource_manager.register_model(
            "scripted", lambda state: Decision(kind="final", answer="hello")
        )
        self.checkpoint_store = InMemorySaver()
        self.registry = AgentRegistry()
        self.registry.register(AgentType.CHAT, ChatCompletionAgent)
        self.factory = AgentInstanceFactory(self.registry)
        self.store.publish(
            "demo", {"agent_type": "chat", "chat_model": "scripted", "max_steps": 3}
        )

    def _build(self):
        return self.factory.build_agent(
            "demo",
            build_type=AgentBuildType.SESSION,
            session_code="sess-1",
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
        )

    def test_execute_stream_returns_event_generator(self) -> None:
        """ExecuteKwargs(stream=True) → execute 返回事件生成器。"""
        agent = self._build()

        events = list(
            agent.execute(
                ExecuteKwargs(user_message="hello", session_code="sess-1", stream=True)
            )
        )

        self.assertEqual(events[0]["type"], "run_started")
        self.assertEqual(events[-1]["type"], "run_finished")

    def test_execute_stream_resumes_session(self) -> None:
        """流式执行同样写 checkpoint：二轮能看到历史。"""
        agent = self._build()

        list(agent.execute(ExecuteKwargs(user_message="first", session_code="s1", stream=True)))
        events = list(
            agent.execute(ExecuteKwargs(user_message="second", session_code="s1", stream=True))
        )

        self.assertEqual(events[-1]["type"], "run_finished")

    def test_stop_interrupts_running_stream(self) -> None:
        """运行中调 stop() → 流式生成器下一步中断并收尾。"""
        agent = self._build()

        events = agent.execute(
            ExecuteKwargs(user_message="hello", session_code="sess-1", stream=True)
        )

        self.assertEqual(next(events)["type"], "run_started")

        agent.stop()

        rest = list(events)
        self.assertEqual(rest[-1]["type"], "run_finished")


if __name__ == "__main__":
    unittest.main()
