from typing import Dict
from .session import Session
from copy import deepcopy

class InMemoryCheckpointStore:
    """内存 Session 存储器，支持保存和恢复。"""

    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}

    def save(self, session: Session) -> None:
        """保存 Session（覆盖同一 session_code 的旧数据）。"""
        self._sessions[session.session_code] = deepcopy(session)

    def load(self, session_code: str) -> Session:
        """按 session_code 恢复 Session。不存在则抛 KeyError。"""
        if session_code not in self._sessions:
            raise KeyError(f"Session '{session_code}' 不存在")
        return deepcopy(self._sessions[session_code])

    def exists(self, session_code: str) -> bool:
        """检查 Session 是否存在。"""
        return session_code in self._sessions
