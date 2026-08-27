"""流式事件生成器：把 LangGraph 逐节点执行翻译成 AG-UI 简化事件。

对应标准实现（core/ag_ui + services/event_handlers/agui_writer）：
Lite 只保留 6 个事件：
    run_started / message_delta / tool_started / tool_finished / run_finished / run_error

实现：graph.stream(stream_mode="updates") 逐 superstep 产出 {节点: 更新}，
生成器把更新解释成事件序列（图结构不用改）。
"""


from typing import Any, Callable, Iterator, List, Optional


from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig


def stream_agent_events(
    graph: Any,
    input_messages: List[BaseMessage],
    config: RunnableConfig,
    *,
    thread_id: str,
    run_id: str,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Iterator[dict]:
    """驱动图流式执行，产出 6 种事件 dict。

    - run_started：开始（带 thread_id / run_id）
    - message_delta：模型产出文本（ScriptedModel 一次性给全）
    - tool_started / tool_finished：工具调用前 / 后
    - run_finished：正常结束（带最终答案）
    - run_error：执行异常（工具未注册 / recursion_limit 超限等）
    """
    yield {"type": "run_started", "thread_id": thread_id, "run_id": run_id}

    try:
        last_content = ""
        pending_tools: dict[str, str] = {}
        for step in graph.stream(
            {"messages": input_messages},
            config=config,
            stream_mode="updates",
        ):
            if should_stop and should_stop():
                break

            for node_name, update in step.items():
                if node_name == "model":
                    ai_message = update["messages"][-1]
                    if ai_message.content:
                        last_content = ai_message.content
                        yield {"type": "message_delta", "content": ai_message.content}
                    for tool_call in ai_message.tool_calls:
                        pending_tools[tool_call["id"]] = tool_call["name"]
                        yield {
                            "type": "tool_started",
                            "name": tool_call["name"],
                            "input": tool_call.get("args", {}).get("tool_input", ""),
                        }
                elif node_name == "tools":
                    tool_message = update["messages"][-1]
                    yield {
                        "type": "tool_finished",
                        "name": pending_tools.get(tool_message.tool_call_id, ""),
                        "output": tool_message.content,
                    }
        yield {"type": "run_finished", "answer": last_content}
    except Exception as exc:
        yield {"type": "run_error", "error": str(exc)}
