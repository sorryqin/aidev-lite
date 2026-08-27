"""V5.5 E2E：进程重启后配置与会话仍可恢复（V5 核心完成标准）。

同一 db 文件，`del app` 后用新 Application 再读（模拟进程重启）：
- 配置持久化：app1 发布 → app2 直接可运行。
- 会话持久化：app2 一轮 → app3 二轮沿用第一轮上下文（checkpoint）。
- 版本持久化：版本号续传，可指定版本读取。
- Session 表：消息流水被 chat_service 记录。
"""

import os
import tempfile
import unittest

from langchain_core.messages import ToolMessage

from aidev_lite_platform.application import create_application
from aidev_lite_sdk.models import Decision


def calculator(expression: str) -> str:
    return str(eval(expression, {"__builtins__": {}}, {}))


def scripted_decide(messages) -> Decision:
    if not isinstance(messages[-1], ToolMessage):
        expr = messages[-1].content.replace("计算", "").strip()
        return Decision(kind="tool", tool_name="calculator", tool_input=expr)
    return Decision(kind="final", answer=f"答案是 {messages[-1].content}")


def make_app(db_path):
    return create_application(
        decide=scripted_decide, tools={"calculator": calculator}, db_path=db_path
    )


def publish_calc(app):
    app.publish_agent(
        "calc-agent",
        {
            "agent_type": "chat",
            "chat_model": "scripted",
            "tool_codes": ["calculator"],
            "max_steps": 5,
        },
    )


class TestPersistenceRestart(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fd, cls.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)

    @classmethod
    def tearDownClass(cls) -> None:
        os.unlink(cls.db_path)

    def test_config_survives_restart(self) -> None:
        """app1 发布配置 → 重启 → app2 无需重新发布即可运行。"""
        app1 = make_app(self.db_path)
        publish_calc(app1)
        del app1

        app2 = make_app(self.db_path)
        result = app2.chat_service.chat("calc-agent", "sess-1", "计算 2+3")

        self.assertIn("5", result.answer)

    def test_session_survives_restart(self) -> None:
        """app2 一轮对话 → 重启 → app3 二轮沿用第一轮上下文。"""
        app2 = make_app(self.db_path)
        publish_calc(app2)
        app2.chat_service.chat("calc-agent", "sess-2", "计算 2+3")
        del app2

        app3 = make_app(self.db_path)
        result = app3.chat_service.chat("calc-agent", "sess-2", "计算 7+8")

        self.assertIn("15", result.answer)
        # checkpoint 历史同时包含两轮
        snapshot = app3.checkpoint_store.get_tuple(
            {"configurable": {"thread_id": "sess-2"}}
        )
        contents = [m.content for m in snapshot.checkpoint["channel_values"]["messages"]]
        self.assertIn("计算 2+3", contents)
        self.assertIn("计算 7+8", contents)

    def test_version_survives_restart(self) -> None:
        """版本号续传：重启后还能读到 v1 / v2，latest 为 v2。"""
        app1 = make_app(self.db_path)
        app1.publish_agent("versioned", {"agent_type": "chat", "chat_model": "scripted"})
        app1.publish_agent("versioned", {"agent_type": "chat", "chat_model": "scripted"})
        del app1

        app2 = make_app(self.db_path)
        v1 = app2.config_store.get_version("versioned", 1)
        latest = app2.config_store.get_latest("versioned")

        self.assertEqual(v1.version, 1)
        self.assertEqual(latest.version, 2)

    def test_session_table_records_messages(self) -> None:
        """chat_service 把用户消息 + AI 答案写入 session 表。"""
        app = make_app(self.db_path)
        publish_calc(app)
        app.chat_service.chat("calc-agent", "sess-msg", "计算 2+3")

        session = app.session_store.get_session("sess-msg")
        self.assertIsNotNone(session)
        self.assertEqual(session.agent_code, "calc-agent")
        self.assertEqual(session.status, "finished")

        messages = app.session_store.list_messages("sess-msg")
        roles = [m.role for m in messages]
        self.assertEqual(roles, ["user", "assistant"])
        self.assertEqual(messages[0].content, "计算 2+3")
        self.assertIn("5", messages[1].content)


if __name__ == "__main__":
    unittest.main()
