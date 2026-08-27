import time
from typing import Callable, List
import concurrent.futures
from typing import Optional

from ..models import Tool

# 类型别名：Wrapper 就是一个"接收 Tool 返回 Tool"的函数
Wrapper = Callable[[Tool], Tool]


def with_output_limit(max_chars: int = 1000) -> Wrapper:
    """限制工具输出最多 max_chars 字符，超出截断并加 '...'。"""
    def decorator(tool: Tool) -> Tool:
        def wrapped(input_str: str) -> str:
            result = tool(input_str)
            if len(result) > max_chars:
                return result[:max_chars] + "..."
            return result
        return wrapped
    return decorator

def with_timing() -> Wrapper:
    """记录每次工具调用的耗时，存入 wrapped.timings 列表中。"""
    def decorator(tool: Tool) -> Tool:
        timings: List[float] = []
        def wrapped(input_str: str) -> str:
            start = time.perf_counter()
            try:
                return tool(input)
            finally:
                timings.append(time.perf_counter() - start)
        wrapped.timings = timings
        return wrapped
    return decorator

def with_timeout(seconds: float = 10.0) -> Wrapper:
    """工具执行超过 seconds 秒则抛出 TimeoutError。"""
    def decorator(tool: Tool) -> Tool:
        def wrapped(input_str: str) -> str:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(tool, input_str)
                try:
                    return future.result(timeout=seconds)
                except concurrent.futures.TimeoutError:
                    raise TimeoutError(f"工具执行超时 ({seconds}s)")
        return wrapped
    return decorator

def with_validation(validator: Callable[[str], Optional[str]]) -> Wrapper:
    """调用工具前先校验输入。validator 返回 None 表示通过，返回字符串表示错误信息。"""
    def decorator(tool: Tool) -> Tool:
        def wrapped(input_str: str) -> str:
            error = validator(input_str)
            if error is not None:
                raise ValueError(error)
            return tool(input_str)
        return wrapped
    return decorator

def compose(tool: Tool, *wrappers: Wrapper) -> Tool:
    """从左到右依次应用 wrapper，返回最终包装后的工具。"""
    result = tool
    for w in wrappers:
        result = w(result)    # 一层一层套上去
    return result
