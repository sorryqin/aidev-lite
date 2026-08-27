from dataclasses import dataclass
from ..models import DefaultState


@dataclass
class Session:
    """一次会话：包含会话ID、Agent标识、以及累加的消息状态。"""
    session_code: str
    agent_code: str
    state: DefaultState
