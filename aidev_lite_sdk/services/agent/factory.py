"""Agent 实例工厂。"""

from typing import Optional, Any

from ...enums import AgentBuildType
from ...packages.resource_manager.registry import ResourceManagerProtocol
from ...session.checkpoint_store import InMemoryCheckpointStore
from ...services.common_agent.registry import CommonAgentProtocol, common_agent_factory

from .registry import (
    AgentBuildContext,
    AgentProtocol,
    AgentRegistry,
    ChatBuildExtras,
    agent_registry,
)

class AgentInstanceFactory:
    def __init__(self, registry: AgentRegistry = agent_registry) -> None:
        self.registry = registry

    def build_agent(
        self,
        agent_code: str,
        build_type: AgentBuildType = AgentBuildType.SESSION,
        session_code: Optional[str] = None,
        resource_manager: Optional[ResourceManagerProtocol] = None,
        agent_cls: Optional[CommonAgentProtocol] = None,
        checkpointer: Optional[InMemoryCheckpointStore] = None,
        version: Optional[int] = None,
        **extra: Any,
    ) -> AgentProtocol:
        """根据配置取出 Agent 类，创建种子实例并调用 build(ctx)。

        - build_type: SESSION 必须有 session_code；DIRECT 不需要。
        - agent_cls: 缺省用 common_agent_factory.get() 兜底。
        - extra: 透传到 AgentBuildContext.extra。
        """
        if build_type not in (AgentBuildType.SESSION, AgentBuildType.DIRECT):
            raise ValueError(f"Unsupported build_type: {build_type}")
        if build_type == AgentBuildType.SESSION and not session_code:
            raise ValueError("session_code is required when build_type is 'session'")
        if resource_manager is None:
            raise ValueError("resource_manager is required")
        
        config = resource_manager.get_agent_config(agent_code, version)
        agent_class = self.registry.must_get(config.agent_type)
        ctx = AgentBuildContext(
            agent_code=agent_code,
            agent_type=config.agent_type,
            resource_manager=resource_manager,
            agent_config=config,
            session_code=session_code,
            chat=ChatBuildExtras(
                checkpointer=checkpointer,
                agent_cls=agent_cls if agent_cls is not None else common_agent_factory.get(),
            ),
            extra=extra,
        )
        # 种子模式：空构造 cls() → build(ctx) 原地装配并 return self
        return agent_class().build(ctx)