"""V2 协议对齐（2/7）：精简版 ExecuteKwargs。

对比标准实现：`ExecuteKwargs` 是一次 execute 调用时传入的"执行期参数包"
（session_code / version / stream / turn_id...），统一 Agent.execute 的入参。
Lite 版只保留当前用得到的三个字段；未来 execute 签名将改为
`execute(kwargs: ExecuteKwargs)`，所有运行时参数走一个包。
"""

import unittest

from pydantic import BaseModel

from aidev_lite_sdk.models import ExecuteKwargs


class TestExecuteKwargs(unittest.TestCase):
    def test_is_pydantic_model(self) -> None:
        kw = ExecuteKwargs()
        self.assertIsInstance(kw, BaseModel)

    def test_defaults_are_all_none(self) -> None:
        """一次调用可选参数都可缺省。"""
        kw = ExecuteKwargs()
        self.assertIsNone(kw.session_code)
        self.assertIsNone(kw.user_message)
        self.assertIsNone(kw.version)

    def test_fields_can_be_set(self) -> None:
        kw = ExecuteKwargs(
            session_code="session-001",
            user_message="计算 2 + 3",
            version=3,
        )
        self.assertEqual(kw.session_code, "session-001")
        self.assertEqual(kw.user_message, "计算 2 + 3")
        self.assertEqual(kw.version, 3)

    def test_model_dump_roundtrip(self) -> None:
        kw = ExecuteKwargs(session_code="s1", user_message="hi")
        data = kw.model_dump()
        self.assertEqual(data["session_code"], "s1")
        self.assertEqual(data["user_message"], "hi")
        self.assertIsNone(data["version"])


if __name__ == "__main__":
    unittest.main()
