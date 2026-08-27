"""模拟平台 HTTP Client。"""

from typing import Optional

from .agent_config_store import InMemoryAgentConfigStore


class LocalPlatformClient:
    """从本地 InMemoryAgentConfigStore 读取配置，模拟远程调用。"""

    def __init__(self, store: InMemoryAgentConfigStore) -> None:
        self.store = store

    def retrieve_agent_config(
        self, agent_code: str, version: Optional[int] = None
    ) -> dict:
        """返回原始字典，不直接返回 AgentConfig。"""
        if version is not None:
            record = self.store.get_version(agent_code, version)
        else:
            record = self.store.get_latest(agent_code)
        return record.config.copy()

    def list_agents(self) -> list:
        """列出所有已发布 agent 的 code（透传 store）。"""
        return self.store.list_agents()
