"""V2 协议对齐（3/7）：AgentBuildType 构建类型枚举。

对比标准实现：`AgentBuildType.SESSION / DIRECT` 区分两种构建路径——
- SESSION：从已有会话恢复上下文后构建（session_code 必需）。
- DIRECT：跳过会话，直接用本次入参直接构建（session_context_data 场景）。
"""

import unittest

from aidev_lite_sdk.enums import AgentBuildType


class TestAgentBuildType(unittest.TestCase):
    def test_two_members(self) -> None:
        """协议规定只有 SESSION / DIRECT 两种构建类型。"""
        self.assertEqual(len(AgentBuildType), 2)
        self.assertIn(AgentBuildType.SESSION, AgentBuildType)
        self.assertIn(AgentBuildType.DIRECT, AgentBuildType)

    def test_values(self) -> None:
        self.assertEqual(AgentBuildType.SESSION.value, "session")
        self.assertEqual(AgentBuildType.DIRECT.value, "direct")

    def test_is_str_subclass(self) -> None:
        """str,Enum：成员可与字符串直接比较，方便 JSON/HTTP 传递。

        注意：Python 3.11 中 str(AgentBuildType.SESSION) 返回 Enum repr
        "AgentBuildType.SESSION"，但成员 == "session" 为真——这正是 str,Enum 的用途。
        """
        self.assertIsInstance(AgentBuildType.SESSION, str)
        self.assertEqual(AgentBuildType.SESSION, "session")

    def test_from_string(self) -> None:
        """字符串反查：配置里写 "session" 也能映射回枚举。"""
        self.assertIs(AgentBuildType("session"), AgentBuildType.SESSION)
        self.assertIs(AgentBuildType("direct"), AgentBuildType.DIRECT)


if __name__ == "__main__":
    unittest.main()
