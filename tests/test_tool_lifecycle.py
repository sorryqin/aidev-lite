"""V6.3：工具资源 close/aclose 生命周期（幂等测试）。

对应标准实现（core/tools/runtime_tools/types.py 的 RuntimeBackend）：
- 持有资源的工具实现 close()/aclose()，调用后释放资源。
- ToolRegistry.close_all()/aclose_all() 统一回收（真实用 ExitStack 的 RuntimeBackendResolver）。
- 幂等：重复 close 不重复释放（close 实现自带 `if self.closed: return` 保护）。

Lite 简化：真实资源管理在"工具后端"层（沙箱/HTTP）；Lite 只要注册对象
有 close/aclose 就视为资源工具。注意 ensure_structured_tool 会包一层
StructuredTool（其上没有 close），所以资源工具要单独记一份原始对象。
"""

import asyncio
import unittest

from langchain_core.tools import tool

from aidev_lite_sdk.packages.resource_manager.registries import ToolRegistry


class ResourceTool:
    """模拟持有资源（连接）的工具：执行可用，close 后释放。"""

    def __init__(self) -> None:
        self.closed = False
        self.close_count = 0
        self.aclose_count = 0

    def __call__(self, value: str) -> str:
        if self.closed:
            raise RuntimeError("工具已关闭")
        return f"res:{value}"

    def close(self) -> None:
        """幂等释放：已关闭则直接返回。"""
        if self.closed:
            return
        self.closed = True
        self.close_count += 1


class AsyncResourceTool(ResourceTool):
    """同时有 aclose 的资源工具。"""

    async def aclose(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.aclose_count += 1


class CloseOnlyTool(ResourceTool):
    """只有 close 没有 aclose 的工具（aclose 应回退到 close）。"""
    pass


@tool
def adder(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


def run_async(coro):
    return asyncio.run(coro)


class TestToolLifecycle(unittest.TestCase):
    def test_register_tracks_resource_tool(self) -> None:
        """资源工具注册后被记录，close_all() 调用其 close。"""
        registry = ToolRegistry()
        resource = ResourceTool()
        registry.register("resource", resource)

        registry.close_all()

        self.assertEqual(resource.close_count, 1)
        self.assertTrue(resource.closed)

    def test_close_all_is_idempotent(self) -> None:
        """close_all() 两次：资源只释放一次（close 幂等）。"""
        registry = ToolRegistry()
        resource = ResourceTool()
        registry.register("resource", resource)

        registry.close_all()
        registry.close_all()

        self.assertEqual(resource.close_count, 1)

    def test_aclose_all_calls_aclose(self) -> None:
        """aclose_all() 调用工具的 aclose。"""
        registry = ToolRegistry()
        resource = AsyncResourceTool()
        registry.register("resource", resource)

        run_async(registry.aclose_all())

        self.assertEqual(resource.aclose_count, 1)
        self.assertTrue(resource.closed)

    def test_aclose_all_is_idempotent(self) -> None:
        """aclose_all() 两次：只释放一次。"""
        registry = ToolRegistry()
        resource = AsyncResourceTool()
        registry.register("resource", resource)

        run_async(registry.aclose_all())
        run_async(registry.aclose_all())

        self.assertEqual(resource.aclose_count, 1)

    def test_mixed_tools_close_without_error(self) -> None:
        """资源工具 + 普通工具（无 close）混合：close_all 不报错，普通工具跳过。"""
        registry = ToolRegistry()
        resource = ResourceTool()
        registry.register("resource", resource)
        registry.register("adder", adder)
        registry.register("echo", lambda value: value)

        registry.close_all()

        self.assertEqual(resource.close_count, 1)

    def test_aclose_falls_back_to_close(self) -> None:
        """工具只有 close 没有 aclose：aclose_all() 回退调用 close。"""
        registry = ToolRegistry()
        resource = CloseOnlyTool()
        registry.register("resource", resource)

        run_async(registry.aclose_all())

        self.assertEqual(resource.close_count, 1)
        self.assertEqual(resource.aclose_count, 0)

    def test_resource_tool_executes_then_closes(self) -> None:
        """资源工具注册后能正常执行；close 后再 close 不抛异常。"""
        registry = ToolRegistry()
        resource = ResourceTool()
        registry.register("resource", resource)

        tool = registry.construct("resource")
        observation = tool.invoke({"tool_input": "hi"})
        self.assertEqual(observation, "res:hi")

        registry.close_all()
        self.assertTrue(resource.closed)
        # 幂等：关闭后再次关闭不报错
        registry.close_all()

    def test_plain_tool_close_all_noop(self) -> None:
        """全是普通工具（无资源）：close_all 是空操作。"""
        registry = ToolRegistry()
        registry.register("adder", adder)
        registry.register("echo", lambda value: value)

        registry.close_all()

        self.assertEqual(len(registry._resource_tools), 0)


if __name__ == "__main__":
    unittest.main()
