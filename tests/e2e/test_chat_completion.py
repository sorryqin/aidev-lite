"""端到端测试：从公开入口完整走通 发布配置 → 聊天 → 工具 → 答案 → 保存会话。"""

import unittest

from langchain_core.messages import ToolMessage

from aidev_lite_platform.application import create_application
from aidev_lite_sdk.models import Decision


def calculator(expression: str) -> str:
    """把字符串表达式算出来。仅演示用，不要在生产代码里用 eval。"""
    return str(eval(expression, {"__builtins__": {}}, {}))


def scripted_decide(messages) -> Decision:
    """Scripted Model：第一条是用户消息 → 调 calculator；拿到 ToolMessage → 出答案。"""
    if not isinstance(messages[-1], ToolMessage):
        expr = messages[-1].content.replace("计算", "").strip()
        return Decision(kind="tool", tool_name="calculator", tool_input=expr)
    return Decision(kind="final", answer=f"答案是 {messages[-1].content}")


def _saved_contents(app, session_code: str):
    """从 LangGraph checkpoint 取该会话的消息文本列表（thread_id = session_code）。"""
    snapshot = app.checkpoint_store.get_tuple(
        {"configurable": {"thread_id": session_code}}
    )
    if snapshot is None:
        return None
    return [m.content for m in snapshot.checkpoint["channel_values"]["messages"]]


class TestChatCompletion(unittest.TestCase):
    def test_chat_completion_calls_tool_and_saves_session(self) -> None:
        app = create_application(decide=scripted_decide, tools={"calculator": calculator})

        app.publish_agent(
            "calculator-agent",
            {
                "agent_type": "chat",
                "chat_model": "scripted",
                "tool_codes": ["calculator"],
                "max_steps": 5,
            },
        )

        result = app.chat_service.chat(
            agent_code="calculator-agent",
            session_code="session-001",
            user_message="计算 2 + 3",
        )

        self.assertIn("5", result.answer)
        saved = _saved_contents(app, "session-001")
        self.assertIsNotNone(saved)
        self.assertIn("计算 2 + 3", saved)

    def test_second_round_reuses_session(self) -> None:
        app = create_application(decide=scripted_decide, tools={"calculator": calculator})

        app.publish_agent(
            "calculator-agent",
            {
                "agent_type": "chat",
                "chat_model": "scripted",
                "tool_codes": ["calculator"],
                "max_steps": 5,
            },
        )

        app.chat_service.chat(
            agent_code="calculator-agent",
            session_code="session-001",
            user_message="计算 2 + 3",
        )
        result = app.chat_service.chat(
            agent_code="calculator-agent",
            session_code="session-001",
            user_message="计算 7 + 8",
        )

        self.assertIn("15", result.answer)
        # 历史被累积：两轮的用户消息都在 checkpoint 里
        saved = _saved_contents(app, "session-001")
        self.assertIn("计算 2 + 3", saved)
        self.assertIn("计算 7 + 8", saved)


if __name__ == "__main__":
    unittest.main()