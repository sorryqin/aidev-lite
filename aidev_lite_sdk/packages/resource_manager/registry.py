"""ResourceManagerProtocol：业务侧资源接口契约。

对应标准的 packages/resource_manager/registry.py：
- 协议只描述"必须有什么方法"，不绑定具体实现。
- @runtime_checkable 使 isinstance 可以做鸭子类型检查。
- 实现方按鸭子类型实现即可，不必继承。
"""

from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable
from ...packages.knowledge import Retriever

if TYPE_CHECKING:
    from ...models import AgentConfig, Tool
    from ...packages.model_management.adapter import ChatModelAdapter

@runtime_checkable
class ResourceManagerProtocol(Protocol):
    """资源管理器协议：提供配置取回能力。"""

    def retrieve_agent_config(self, agent_code: str, version: Optional[int] = None) -> dict:
        """获取原始配置字典。"""
        ...

    def get_agent_config(self, agent_code: str, version: Optional[int] = None) -> "AgentConfig":
        """将原始字典装配成 AgentConfig，并校验字段。"""
        ...

    def construct_tool(self, tool_code: str) -> "Tool":
        """按 code 解析工具。"""
        ...

    def get_adapter(self, chat_model: str) -> "ChatModelAdapter":
        """按 chat_model 解析模型适配器。"""
        ...

    def construct_retriever(self, knowledge_base_id: str) -> "Retriever":
        """按 knowledgebase id 解析检索器（V7 知识库装配）。"""
        ...


@runtime_checkable
class ClientProtocol(Protocol):
    """平台客户端契约：SDK 只依赖鸭子方法，不依赖平台具体实现。

    拆包后 SDK 不再 import 平台包（方向正确）；平台实现的 client
    （如 LocalPlatformClient）按鸭子类型满足此契约即可。
    """

    def retrieve_agent_config(self, agent_code: str, version: Optional[int] = None) -> dict:
        """获取原始配置字典。"""
        ...

    def list_agents(self) -> list:
        """列出所有已发布 agent 的 code。"""
        ...
