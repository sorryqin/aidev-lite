"""通用智能体注册中心。

对应标准实现：
- CommonAgentProtocol 只约束 get_agent_executor 行为（结构化兼容，可 isinstance）。
- common_agent_factory 持有默认实例 CommonQAAgent()；plugin/测试用 replace_defaults 整体替换。
- 取用统一 common_agent_factory.get()。
"""

from typing import Any, Optional, Protocol, Tuple, runtime_checkable
from .agent import CommonQAAgent


@runtime_checkable
class CommonAgentProtocol(Protocol):
    """通用智能体实例契约：暴露 get_agent_executor 构建图执行器。"""
    def get_agent_executor(self, **kwargs) -> Tuple[Any, Optional[dict]]:
        ...


class CommonAgentFactory:
    """通用 Agent 工厂：持有默认实现，可整体替换。"""
    def __init__(self, default: CommonAgentProtocol) -> None:
        self._default = default

    def get(self) -> CommonAgentProtocol:
        """取当前默认通用 Agent 实例。"""
        return self._default

    def replace_defaults(self, instance: CommonAgentProtocol) -> None:
        """进程级替换默认通用 Agent（plugin / 测试用）。"""
        self._default = instance


common_agent_factory = CommonAgentFactory(CommonQAAgent())
