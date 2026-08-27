"""Agent 协议与注册中心：统一构建期契约。

对应标准的 services/agent/registry.py：
- ChatBuildExtras：Chat Agent 构建期专属输入包（decide / tools / checkpointer）。
- AgentBuildContext：构建期上下文，工厂一次性装入全部输入，build(ctx) 只依赖 ctx。
- AgentProtocol：构建期（build）+ 运行时（execute / stop）契约。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol, Type, TYPE_CHECKING, Optional

from ...enums import AgentType
from ...models import AgentConfig, DecisionFunction, DefaultState, ToolMap

if TYPE_CHECKING:
    # 仅用于类型标注，运行时不会执行；V2.6 会定义真正的 ResourceManagerProtocol
    from ...session.checkpoint_store import InMemoryCheckpointStore
    from ...packages.resource_manager.registry import ResourceManagerProtocol
    from ...services.common_agent.registry import CommonAgentProtocol

@dataclass
class ChatBuildExtras:
    """Chat Agent 构建期专属字段（仅在 agent_type == CHAT 时填充）"""
    checkpointer: Optional["InMemoryCheckpointStore"] = None
    agent_cls: Optional["CommonAgentProtocol"] = None

@dataclass
class AgentBuildContext:
    """Agent 构建期上下文（无 factory 反向引用）。

    agent_code: 当前生效的 agent_code。
    agent_type: Agent 类型（CHAT / FLOW）。
    resource_manager: 资源管理器（取配置等业务方法）。V2.6 换成 ResourceManagerProtocol 类型。
    agent_config: 主智能体配置。
    session_code: 会话代码。
    chat: Chat 专属构建参数（仅 CHAT 类型填充）。
    extra: 透传扩展。
    """
    agent_code: str
    agent_type: AgentType
    resource_manager: "ResourceManagerProtocol"
    agent_config: Optional[AgentConfig] = None
    session_code: Optional[str] = None
    chat: Optional[ChatBuildExtras] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class AgentProtocol(Protocol):
    agent_type: AgentType

    def build(self, ctx: AgentBuildContext) -> "AgentProtocol":
        ...

    def execute(self, user_message: str) -> DefaultState:
        ...

    def stop(self) -> None:
        ...


class AgentRegistry:
    def __init__(self) -> None:
        self._agent_classes: Dict[AgentType, Type[AgentProtocol]] = {}

    def register(self, agent_type: AgentType, agent_class: Type[AgentProtocol]) -> None:
        if agent_type in self._agent_classes:
            raise ValueError(f"Agent 类型 '{agent_type}' 已注册")
        self._agent_classes[agent_type] = agent_class

    def must_get(self, agent_type: AgentType) -> Type[AgentProtocol]:
        if agent_type not in self._agent_classes:
            raise RuntimeError(f"Agent type '{agent_type}' not registered")
        return self._agent_classes[agent_type]

    def keys(self) -> List[AgentType]:
        return list(self._agent_classes.keys())

agent_registry = AgentRegistry()

