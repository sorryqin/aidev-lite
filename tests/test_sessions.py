import unittest

from langgraph.checkpoint.memory import InMemorySaver

from aidev_lite_sdk.enums import AgentBuildType, AgentType
from aidev_lite_sdk.models import AgentConfig, Decision, ExecuteKwargs
from aidev_lite_platform.agent_config_store import InMemoryAgentConfigStore
from aidev_lite_platform.client import LocalPlatformClient
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.chat import ChatCompletionAgent
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from aidev_lite_sdk.services.agent.registry import AgentBuildContext, AgentRegistry, ChatBuildExtras
from aidev_lite_sdk.services.common_agent import CommonQAAgent


class TestSessions(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryAgentConfigStore()
        self.client = LocalPlatformClient(self.store)
        self.resource_manager = BaseResourceManager(self.client)

        self.registry = AgentRegistry()
        self.registry.register(AgentType.CHAT, ChatCompletionAgent)
        # V3：checkpoint 换成 LangGraph InMemorySaver（thread_id 会话恢复）
        self.checkpoint_store = InMemorySaver()
        self.factory = AgentInstanceFactory(self.registry)

    def _decide_final(self, answer: str):
        return lambda messages: Decision(kind="final", answer=answer)

    def _build(self, decide, session_code="sess-001", agent_code="demo", max_steps=3):
        """注册 scripted 模型 → 发布配置 → 用对齐签名构建 agent。"""
        self.resource_manager.register_model("scripted", decide)
        self.store.publish(
            agent_code,
            {"agent_type": "chat", "chat_model": "scripted", "max_steps": max_steps},
        )
        return self.factory.build_agent(
            agent_code,
            build_type=AgentBuildType.SESSION,
            session_code=session_code,
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
        )

    def _contents(self, result: dict) -> list:
        """从 execute 返回的 dict 里取出消息文本列表。"""
        return [m.content for m in result["messages"]]

    def test_execute_with_session_code_creates_session(self) -> None:
        agent = self._build(self._decide_final("hello"))

        result = agent.execute(ExecuteKwargs(user_message="hi", session_code="sess-001"))

        self.assertEqual(result["messages"][-1].content, "hello")
        # 会话已写入 LangGraph checkpoint（thread_id = session_code）
        snapshot = self.checkpoint_store.get_tuple(
            {"configurable": {"thread_id": "sess-001"}}
        )
        self.assertIsNotNone(snapshot)

    def test_consecutive_calls_accumulate_messages(self) -> None:
        agent = self._build(self._decide_final("ok"), session_code="sess-002")

        agent.execute(ExecuteKwargs(user_message="first", session_code="sess-002"))
        result = agent.execute(ExecuteKwargs(user_message="second", session_code="sess-002"))

        self.assertIn("first", self._contents(result))
        self.assertIn("second", self._contents(result))

    def test_different_sessions_are_isolated(self) -> None:
        agent = self._build(self._decide_final("done"))

        agent.execute(ExecuteKwargs(user_message="msg-a", session_code="sess-a"))
        result_b = agent.execute(ExecuteKwargs(user_message="msg-b", session_code="sess-b"))

        contents = self._contents(result_b)
        self.assertIn("msg-b", contents)
        self.assertNotIn("msg-a", contents)

    def test_without_session_code_still_works(self) -> None:
        agent = self._build(self._decide_final("hi"))

        result = agent.execute(ExecuteKwargs(user_message="hello"))

        self.assertEqual(result["messages"][-1].content, "hi")

    def test_execute_after_stop_raises_error_with_session(self) -> None:
        agent = self._build(self._decide_final("x"), session_code="sess-stop")

        agent.stop()

        with self.assertRaises(RuntimeError):
            agent.execute(ExecuteKwargs(user_message="hi", session_code="sess-stop"))

    def test_session_compresses_history_when_over_budget(self) -> None:
        self.resource_manager.register_model("scripted", self._decide_final("ok"))
        agent = ChatCompletionAgent(max_history_tokens=10)
        agent.build(
            AgentBuildContext(
                agent_code="demo",
                agent_type=AgentType.CHAT,
                resource_manager=self.resource_manager,
                agent_config=AgentConfig(agent_code="demo", chat_model="scripted", max_steps=3),
                chat=ChatBuildExtras(
                    agent_cls=CommonQAAgent(),
                    checkpointer=self.checkpoint_store,
                ),
            )
        )

        # 第一次发一条超长消息占满预算；第二次执行时返回的历史里长消息被压缩
        agent.execute(ExecuteKwargs(user_message="x" * 5000, session_code="sess-compress"))
        result = agent.execute(ExecuteKwargs(user_message="short", session_code="sess-compress"))

        self.assertIn("[内容已压缩]", "".join(self._contents(result)))
