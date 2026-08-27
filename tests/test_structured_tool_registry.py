"""V6.1：ToolRegistry 升级为 StructuredTool 注册。

对应标准实现（packages/langchain_core/tools/base.py 的 make_structured_tool）：
- 工具以 BaseTool（StructuredTool）形式注册，函数签名即 Pydantic schema。
- invoke(args) 自动做参数校验，类型不符/缺必填抛 ValidationError。
- 旧式单字符串工具（tool_input 协议）自动适配，兼容 216 回归。

Lite 简化：真实用 create_model 动态构建 schema；Lite 用 from_function
+ 单参数工具包一层 tool_input 适配。
"""

import unittest

from langchain_core.tools import BaseTool, StructuredTool, tool
from pydantic import ValidationError

from aidev_lite_sdk.packages.resource_manager.registries import ToolRegistry


@tool
def adder(a: int, b: int) -> int:
    """两数相加。"""
    return a + b


def legacy_calc(expression: str) -> str:
    """计算表达式（旧式单字符串参数）。"""
    return f"expr:{expression}"


class TestStructuredToolRegistry(unittest.TestCase):
    def test_register_converts_callable_to_structured_tool(self) -> None:
        """旧式 callable 注册后自动转成 BaseTool。"""
        registry = ToolRegistry()
        registry.register("legacy_calc", legacy_calc)

        constructed = registry.construct("legacy_calc")

        self.assertIsInstance(constructed, BaseTool)
        self.assertIsInstance(constructed, StructuredTool)

    def test_legacy_tool_input_adapter_works(self) -> None:
        """旧式单字符串工具：tool_input 参数映射到 expression，invoke 成功。"""
        registry = ToolRegistry()
        registry.register("legacy_calc", legacy_calc)

        observation = registry.construct("legacy_calc").invoke({"tool_input": "2+3"})

        self.assertEqual(observation, "expr:2+3")

    def test_register_keeps_existing_base_tool(self) -> None:
        """已注册的 @tool 工具原样保留（name / schema 不丢）。"""
        registry = ToolRegistry()
        registry.register("adder", adder)

        constructed = registry.construct("adder")

        self.assertIs(constructed, adder)
        self.assertEqual(constructed.name, "adder")

    def test_multi_param_tool_pydantic_validation(self) -> None:
        """多参数结构化工具：具名参数直接 invoke，Pydantic 校验通过。"""
        registry = ToolRegistry()
        registry.register("adder", adder)

        observation = registry.construct("adder").invoke({"a": 2, "b": 3})

        self.assertEqual(observation, 5)

    def test_multi_param_tool_validation_error(self) -> None:
        """参数类型不符 → ValidationError（对齐标准 ToolInvocationError 源头）。"""
        registry = ToolRegistry()
        registry.register("adder", adder)

        with self.assertRaises(ValidationError):
            registry.construct("adder").invoke({"a": "x", "b": 3})

    def test_lambda_tool_gets_default_description(self) -> None:
        """无 docstring 的 lambda 注册不报错（自动补默认 description）。"""
        registry = ToolRegistry()
        registry.register("echo", lambda value: value)

        constructed = registry.construct("echo")

        self.assertIsInstance(constructed, BaseTool)
        self.assertTrue(constructed.description)

    def test_description_inferred_from_docstring(self) -> None:
        """description 来自函数 docstring。"""
        registry = ToolRegistry()
        registry.register("adder", adder)

        self.assertIn("两数相加", registry.construct("adder").description)

    def test_build_map_returns_structured_tools(self) -> None:
        """build_map 把一批 tool_code 解析成 {code: BaseTool}。"""
        registry = ToolRegistry()
        registry.register("adder", adder)
        registry.register("legacy_calc", legacy_calc)

        tool_map = registry.build_map(["adder", "legacy_calc"])

        self.assertEqual(set(tool_map.keys()), {"adder", "legacy_calc"})
        for t in tool_map.values():
            self.assertIsInstance(t, BaseTool)

    def test_construct_missing_tool_raises(self) -> None:
        """未注册工具 code → KeyError（回归）。"""
        registry = ToolRegistry()

        with self.assertRaises(KeyError):
            registry.construct("ghost")


if __name__ == "__main__":
    unittest.main()
