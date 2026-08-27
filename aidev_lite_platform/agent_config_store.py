"""内存中的 Agent 配置存储。"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from copy import deepcopy

@dataclass
class AgentConfigRecord:
    """单个 Agent 配置的版本记录。"""
    agent_code: str
    version: int
    config: dict


class InMemoryAgentConfigStore:
    """内存配置存储，每次发布产生递增版本。"""

    def __init__(self) -> None:
        self._records: Dict[str, List[AgentConfigRecord]] = {}

    def publish(self, agent_code: str, config: dict) -> AgentConfigRecord:
        """发布新版本，自动递增版本号。"""
        if agent_code not in self._records:
            self._records[agent_code] = []

        records = self._records[agent_code]
        new_version = 1 if not records else records[-1].version + 1
        record = AgentConfigRecord(agent_code, new_version, deepcopy(config))
        records.append(record)
        return deepcopy(record)

    def get_latest(self, agent_code: str) -> AgentConfigRecord:
        """获取最新版本。"""
        if agent_code not in self._records:
            raise KeyError(f"agent '{agent_code}' not exist")
        return deepcopy(self._records[agent_code][-1])

    def get_version(self, agent_code: str, version: int) -> AgentConfigRecord:
        """获取指定版本。"""
        if agent_code not in self._records:
            raise KeyError(f"agent '{agent_code}' not exist")

        for record in self._records[agent_code]:
            if record.version == version:
                return deepcopy(record)

        raise KeyError(f"agent '{agent_code}' and version '{version}' not exist")

    def list_agents(self) -> List[str]:
        """列出所有已发布 agent 的 code。"""
        return list(self._records.keys())
