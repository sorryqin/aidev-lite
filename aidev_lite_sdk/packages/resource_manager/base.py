"""资源管理器，负责从平台获取配置并装配成 AgentConfig。"""

from typing import Optional

from ...enums import AgentType
from ...models import AgentConfig, Tool
from ...packages.model_management.adapter import ChatModelAdapter
from ...packages.knowledge import Retriever
from .registry import ClientProtocol
from .registries import KnowledgeRegistry, ModelRegistry, ToolRegistry
from ...packages.knowledge import KnowledgeQueryOptions

class BaseResourceManager:
    """从 Client 获取原始配置并装配成 AgentConfig。持有模型/工具注册表解析运行时依赖。"""

    def __init__(
        self,
        client: ClientProtocol,
        *,
        tools: Optional[ToolRegistry] = None,
        models: Optional[ModelRegistry] = None,
        knowledge: Optional[KnowledgeRegistry] = None,
    ) -> None:
        self.client = client
        self._tools = tools or ToolRegistry()
        self._models = models or ModelRegistry()
        self._knowledge = knowledge or KnowledgeRegistry()

    def register_tool(self, code: str, tool: Tool) -> None:
        """注册一个工具（测试/应用装配用）。"""
        self._tools.register(code=code, tool=tool)

    def construct_tool(self, tool_code: str) -> Tool:
        """按 code 解析工具（对应标准实现 resource_manager.construct_tool）。"""
        return self._tools.construct(tool_code)

    def register_retriever(self, knowledge_base_id: str, retriever) -> None:
        """注册一个知识库（测试/应用装配用，与 register_tool 对称）。"""
        self._knowledge.register(knowledge_base_id, retriever)

    def construct_retriever(self, knowledge_base_id: str) -> "Retriever":
        """按 id 解析检索器（对齐标准 construct_tool 的装配入口）。"""
        return self._knowledge.construct(knowledge_base_id)

    def register_model(self, code: str, model) -> None:
        """注册一个模型（decide 函数或适配器；decide 会自动包成 ScriptedModelAdapter）。"""
        self._models.register(code, model)

    def get_adapter(self, chat_model: str) -> ChatModelAdapter:
        """按 chat_model 解析模型适配器（对齐标准 build_chat_model 的 get_setup_instance）。"""
        return self._models.get(chat_model)

    def list_agents(self) -> list:
        """列出所有已发布 agent 的 code（透传 client）。"""
        return self.client.list_agents()

    def retrieve_agent_config(self, agent_code: str, version: Optional[int] = None) -> dict:
        """获取原始配置字典。"""
        return self.client.retrieve_agent_config(agent_code, version)

    def get_agent_config(
        self, agent_code: str, version: Optional[int] = None
    ) -> AgentConfig:
        """将原始字典装配成 AgentConfig，并校验字段。"""
        raw = self.retrieve_agent_config(agent_code, version)
        agent_type_str = raw.get("agent_type", "chat")
        try:
            agent_type = AgentType(agent_type_str)
        except ValueError:
            raise ValueError(f"无效 agent_type: '{agent_type_str}'")

        max_steps = raw.get("max_steps", 3)
        if not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must >= 0")

        return AgentConfig(
            agent_code=agent_code,
            agent_name=raw.get("agent_name"),
            chat_model=raw.get("chat_model"),
            non_thinking_llm=raw.get("non_thinking_llm"),
            role_prompts=raw.get("role_prompts") or [],
            tool_codes=raw.get("tool_codes") or [],
            knowledgebase_ids=raw.get("knowledgebase_ids") or [],
            knowledge_query_options=(
                KnowledgeQueryOptions(**raw["knowledge_query_options"])
                if isinstance(raw.get("knowledge_query_options"), dict)
                else None
            ),
            temperature=raw.get("temperature", 0.0),
            max_tokens=raw.get("max_tokens", 2048),
            agent_info=raw.get("agent_info") or {},
            agent_type=agent_type,
            max_steps=max_steps,
        )