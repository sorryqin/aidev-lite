from typing import List
from langchain_core.messages import BaseMessage

def count_tokens(text: str) -> int:
    """粗略估算 token 数：约每 4 个字符 1 个 token。"""
    return max(1, len(text) // 4)


def compress_text(text: str, max_tokens: int = 500) -> str:
    """将文本压缩到 max_tokens 以内，保留开头和结尾。"""
    if count_tokens(text) <= max_tokens:
        return text

    keep_chars = max_tokens * 4
    head = text[: keep_chars // 2]
    tail = text[-(keep_chars // 2):]
    return head + "\n...[内容已压缩]...\n" + tail


def compress_messages(messages: List[BaseMessage], max_tokens: int = 1000) -> List[BaseMessage]:
    """消息历史超过预算时，压缩最老的消息，保留最近的消息完整。

    V3：入参/出参从 List[str] 改为 List[BaseMessage]（LangGraph 消息格式）。
    """
    compressed: List[BaseMessage] = []
    used = 0

    for msg in reversed(messages):
        cost = count_tokens(msg.content)
        if used + cost > max_tokens:
            content = compress_text(msg.content, max_tokens=max(1, max_tokens - used))
            compressed.append(_replace_content(msg, content))
            break
        used += cost
        compressed.append(msg)

    compressed.reverse()
    return compressed


def _replace_content(msg: BaseMessage, content: str) -> BaseMessage:
    """重建一条消息，替换 content（保持 type/tool_calls 等字段）。"""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    kwargs = {"content": content}
    if isinstance(msg, AIMessage):
        if getattr(msg, "tool_calls", None):
            kwargs["tool_calls"] = msg.tool_calls
        return AIMessage(**kwargs)
    if isinstance(msg, ToolMessage):
        kwargs["tool_call_id"] = msg.tool_call_id
        return ToolMessage(**kwargs)
    if isinstance(msg, SystemMessage):
        return SystemMessage(**kwargs)
    return HumanMessage(**kwargs)
