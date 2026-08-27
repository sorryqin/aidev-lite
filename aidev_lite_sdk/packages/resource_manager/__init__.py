"""业务级资源管理器。

对外契约 ResourceManagerProtocol 描述资源接口；
默认实现 BaseResourceManager 持有 Client 做配置取回；
ToolRegistry / ModelRegistry 是模型与工具解析注册表。
"""

from .base import BaseResourceManager
from .registries import KnowledgeRegistry, ModelRegistry, ToolRegistry
from .registry import ResourceManagerProtocol

__all__ = [
    "ResourceManagerProtocol",
    "BaseResourceManager",
    "ToolRegistry",
    "ModelRegistry",
    "KnowledgeRegistry",
]
