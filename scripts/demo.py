"""CLI Demo：演示一条完整纵向链路（工具调用 → 答案 → 会话保存 → 二轮续接）。"""

from langchain_core.messages import ToolMessage

from aidev_lite_platform.application import create_application
from aidev_lite_sdk.models import Decision


def calculator(expression: str) -> str:
    """本地计算工具。打印调用痕迹，方便观察工具真的被 Graph 调用了。"""
    result = str(eval(expression, {"__builtins__": {}}, {}))
    print(f"    ↳ [tool] calculator({expression!r}) = {result}")
    return result


def scripted_decide(messages) -> Decision:
    """Scripted Model（V4 签名：收消息列表）：先调 calculator，拿到 ToolMessage 出答案。"""
    if not isinstance(messages[-1], ToolMessage):
        expr = messages[-1].content.replace("计算", "").strip()
        return Decision(kind="tool", tool_name="calculator", tool_input=expr)
    return Decision(kind="final", answer=f"答案是 {messages[-1].content}")


def main() -> None:
    print("=== AIDev Lite Demo ===")
    print("创建应用并发布 calculator-agent 配置 ...")

    app = create_application(decide=scripted_decide, tools={"calculator": calculator})
    app.publish_agent("calculator-agent", {"agent_type": "chat", "max_steps": 5})

    session_code = "session-001"

    for message in ("计算 2 + 3", "计算 7 + 8"):
        print(f"\n[用户] {message}")
        result = app.chat_service.chat(
            agent_code="calculator-agent",
            session_code=session_code,
            user_message=message,
        )
        print(f"[AI]   {result.answer}  (status={result.status})")

    snapshot = app.checkpoint_store.get_tuple(
        {"configurable": {"thread_id": session_code}}
    )
    if snapshot is not None:
        contents = [m.content for m in snapshot.checkpoint["channel_values"]["messages"]]
        print(f"\n=== session-001 已保存，历史消息: {contents} ===")
    print("Demo 结束。")


if __name__ == "__main__":
    main()
