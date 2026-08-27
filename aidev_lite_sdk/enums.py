from enum import Enum


class AgentType(str, Enum):
    CHAT = "chat"
    FLOW = "flow"

class AgentBuildType(str, Enum):
    """Agent 构建类型：SESSION（从会话恢复）/ DIRECT（直接构建）。"""
    SESSION = "session"
    DIRECT = "direct"
