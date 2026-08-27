from typing import Dict, Optional


class LongTermMemory:
    """长期记忆接口：以 key-value 形式存取跨会话的持久化信息。"""

    def remember(self, key: str, value: str) -> None:
        raise NotImplementedError

    def recall(self, key: str) -> Optional[str]:
        raise NotImplementedError

    def forget(self, key: str) -> None:
        raise NotImplementedError


class InMemoryLongTermMemory(LongTermMemory):
    """基于内存字典的长期记忆实现。"""

    def __init__(self) -> None:
        self._store: Dict[str, str] = {}

    def remember(self, key: str, value: str) -> None:
        self._store[key] = value

    def recall(self, key: str) -> Optional[str]:
        return self._store.get(key)

    def forget(self, key: str) -> None:
        self._store.pop(key, None)
