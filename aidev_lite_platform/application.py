"""应用组合根：所有依赖只在这里装配一次。"""

from typing import Optional
from aidev_lite_sdk.enums import AgentType
from aidev_lite_sdk.models import DecisionFunction, ToolMap
from aidev_lite_sdk.packages.resource_manager.base import BaseResourceManager
from aidev_lite_sdk.services.agent.chat import ChatCompletionAgent
from aidev_lite_sdk.services.agent.factory import AgentInstanceFactory
from aidev_lite_sdk.services.agent.registry import AgentRegistry
from aidev_lite_sdk.session.sqlite_checkpoint_saver import SQLiteCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from .agent_config_store import InMemoryAgentConfigStore
from .chat_service import ChatService
from .client import LocalPlatformClient
from .session.sqlite_session_store import SQLiteSessionStore
from .sqlite_agent_config_store import SQLiteAgentConfigStore


class Application:
    """一个完整可运行的应用实例。"""

    def __init__(
        self,
        decide: DecisionFunction,
        tools: ToolMap,
        *,
        model_code: str = "scripted",
        db_path: Optional[str] = None,
        knowledge_bases: Optional[dict] = None,
    ) -> None:
    # 1. 基础存储：db_path 给定 → SQLite 持久化；否则内存（默认）
        if db_path is None:
            self.config_store = InMemoryAgentConfigStore()
            self.checkpoint_store = InMemorySaver()
            self.session_store = None
        else:
            self.config_store = SQLiteAgentConfigStore(db_path)
            self.checkpoint_store = SQLiteCheckpointSaver(db_path)
            self.session_store = SQLiteSessionStore(db_path)

        # 2. 平台配置链：Store → Client → ResourceManager
        self.client = LocalPlatformClient(self.config_store)
        self.resource_manager = BaseResourceManager(self.client)

        # 3. 注册模型与工具，供配置 chat_model / tool_codes 解析
        self.resource_manager.register_model(model_code, decide)
        for tool_code, tool in tools.items():
            self.resource_manager.register_tool(tool_code, tool)
        for kb_id, kb in (knowledge_bases or {}).items():
            self.resource_manager.register_retriever(kb_id, kb)

        # 4. 每个应用独立的 Registry，注册 ChatCompletionAgent
        registry = AgentRegistry()
        registry.register(AgentType.CHAT, ChatCompletionAgent)
        self.factory = AgentInstanceFactory(registry)

        # 5. 创建 ChatService（decide/tools 已下沉到 resource_manager）
        self.chat_service = ChatService(
            factory=self.factory,
            resource_manager=self.resource_manager,
            checkpoint_store=self.checkpoint_store,
            session_store=self.session_store,
        )

    def publish_agent(self, agent_code: str, config: dict) -> None:
        """发布一份 Agent 配置到平台存储。"""
        self.config_store.publish(agent_code, config)


def create_application(
    decide: DecisionFunction,
    tools: ToolMap,
    *,
    model_code: str = "scripted",
    db_path: Optional[str] = None,
    knowledge_bases: Optional[dict] = None,
) -> Application:
    """创建并返回一个装配完整的应用。db_path 给定 → SQLite 持久化平台。"""
    return Application(decide, tools, model_code=model_code, db_path=db_path, knowledge_bases=knowledge_bases)
