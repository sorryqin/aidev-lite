"""ChatService：统一入口，收敛 Agent 内部状态为统一结果。"""

from dataclasses import dataclass
from typing import Optional
import uuid
from aidev_lite_sdk.enums import AgentBuildType
from aidev_lite_sdk.models import ExecuteKwargs
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from langgraph.checkpoint.memory import InMemorySaver

from .session.sqlite_session_store import SQLiteSessionStore

@dataclass
class ChatResult:
    """对外暴露的最小结果对象，不泄露内部 DefaultState。"""
    session_code: str
    agent_code: str
    answer: Optional[str]
    status: str
    stop_reason: Optional[str]


class ChatService:
    def __init__(
        self,
        factory: AgentInstanceFactory,
        resource_manager: BaseResourceManager,
        checkpoint_store: InMemorySaver,
        session_store: Optional["SQLiteSessionStore"] = None,
    ) -> None:
        self.factory = factory
        self.resource_manager = resource_manager
        self.checkpoint_store = checkpoint_store
        self.session_store = session_store

    def chat(
        self,
        agent_code: str,
        session_code: str,
        user_message: str,
        version: Optional[int] = None,
    ) -> ChatResult:
        """构建 Agent 并执行一次对话，返回统一结果。"""
        agent = self.factory.build_agent(
            agent_code=agent_code,
            build_type=AgentBuildType.SESSION,
            session_code=session_code,
            resource_manager=self.resource_manager,
            checkpointer=self.checkpoint_store,
            version=version,
        )
        result = agent.execute(
            ExecuteKwargs(session_code=session_code, user_message=user_message)
        )
        answer = result["messages"][-1].content if result.get("messages") else None
        self._record_session(agent_code, session_code, user_message, answer)
        return ChatResult(
            session_code=session_code,
            agent_code=agent_code,
            answer=answer,
            status="completed",
            stop_reason=None,
        )

    def record_turn(
        self,
        agent_code: str,
        session_code: str,
        user_message: str,
        answer: Optional[str],
    ) -> None:
        """公开落库入口：把一轮对话写入业务会话视图。

        /api/chat/completions（流式）在写完 SSE 后调用，前端刷新才能重载历史。
        answer 为 None 表示该轮没有产出答案（如客户端中途断开），不落半成品。
        """
        self._record_session(agent_code, session_code, user_message, answer)


    def _record_session(
        self, agent_code: str, session_code: str, user_message: str, answer: Optional[str]
    ) -> None:
        """把一轮对话写入业务会话视图（对齐标准 SessionManager.save_content）。"""
        if self.session_store is None:
            return
        self.session_store.get_or_create_session(session_code, agent_code=agent_code)
        turn_id = uuid.uuid4().hex
        self.session_store.save_message(session_code, "user", user_message, turn_id=turn_id)
        if answer is not None:
            self.session_store.save_message(session_code, "assistant", answer, turn_id=turn_id)
        self.session_store.update_session_status(session_code, "finished")

