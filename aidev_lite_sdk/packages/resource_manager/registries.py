"""模型与工具注册中心：Lite 阶段从配置字符串解析出运行时依赖。

对应标准实现：
- 工具：resource_manager.construct_tool(tool_code) 按 code 构造工具。
- 模型：ChatModel.get_setup_instance(model=code) 按 code 解析模型。

Lite 简化：模型即 decide 函数（V4 换真实 LLM 时，ModelRegistry 演化为模型适配器）。
"""

from typing import Any, Dict

from ...models import ToolMap
from ...packages.model_management.adapter import ChatModelAdapter, ScriptedModelAdapter
from ...packages.knowledge import Retriever
import inspect

from langchain_core.tools import BaseTool, StructuredTool


def ensure_structured_tool(code: str, tool) -> BaseTool:
    """把 callable 转成 StructuredTool；已是 BaseTool 直接用。

    对应标准的 make_structured_tool：函数签名即 Pydantic schema。
    - 多参数工具：签名即 schema，invoke(args) 自动校验。
    - 单参数旧式工具（tool_input 协议）：包一层适配，把 tool_input
      映射到第一个参数，兼容既有 216 测试。
    """
    if isinstance(tool, BaseTool):
        return tool

    params = list(inspect.signature(tool).parameters.keys())
    description = (getattr(tool, "__doc__", None) or "").strip() or f"{code} 工具"

    if len(params) <= 1:
        first_param = params[0] if params else "tool_input"

        def _call(tool_input: str = "") -> str:
            return tool(**{first_param: tool_input})

        return StructuredTool.from_function(func=_call, name=code, description=description)

    return StructuredTool.from_function(func=tool, name=code, description=description)


class ToolRegistry:
    """工具注册表：tool_code → 工具函数。"""
    def __init__(self) -> None:
        self._tools: Dict[str, BaseTool] = {}
        self._resource_tools: Dict[str, Any] = {}   # 资源工具：code -> 原始对象（持有 close/aclose）

    def register(self, code: str, tool) -> None:
        """注册工具；callable 自动转成 StructuredTool。"""
        self._tools[code] = ensure_structured_tool(code, tool)
        # V6.3 资源工具单独记原始对象（StructuredTool 上没有 close，close_all 遍历这份）
        if hasattr(tool, "close") or hasattr(tool, "aclose"):
            self._resource_tools[code] = tool


    def construct(self, tool_code: str) -> BaseTool:
        """按 code 取出工具；未注册则报错。"""
        if tool_code not in self._tools:
            raise KeyError(f"工具未注册: '{tool_code}'")
        return self._tools[tool_code]

    def build_map(self, tool_codes) -> ToolMap:
        """把一批 tool_code 解析成 {code: 工具函数} 的 ToolMap。"""
        return {code: self.construct(code) for code in tool_codes}

    def close_all(self) -> None:
        """关闭所有资源工具（幂等：close 实现自带已关闭保护）。"""
        for tool in self._resource_tools.values():
            close = getattr(tool, "close", None)
            if callable(close):
                close()

    async def aclose_all(self) -> None:
        """异步关闭所有资源工具；只有 close 的走同步 close（对齐标准 aclose 默认委托）。"""
        for tool in self._resource_tools.values():
            aclose = getattr(tool, "aclose", None)
            if callable(aclose):
                await aclose()
            else:
                close = getattr(tool, "close", None)
                if callable(close):
                    close()



class ModelRegistry:
    """模型注册表：chat_model code → 模型适配器。"""
    def __init__(self) -> None:
        self._models: Dict[str, ChatModelAdapter] = {}

    def register(self, code: str, model) -> None:
        """注册模型适配器；兼容传 decide 函数（自动包成 ScriptedModelAdapter）。"""
        adapter = model if hasattr(model, "invoke") else ScriptedModelAdapter(model)
        self._models[code] = adapter

    def get(self, chat_model: str) -> ChatModelAdapter:
        """按 chat_model 解析出适配器；未注册则报错。"""
        if chat_model not in self._models:
            raise KeyError(f"模型未注册: '{chat_model}'")
        return self._models[chat_model]


def normalize_retriever(retriever) -> Retriever:
    """把注册对象统一成 Retriever 签名（query, top_k) → List[RetrievedChunk]。

    对应标准实现：知识库对象暴露 .search(query, top_k)，检索器签名即该方法。
    - 带 .search 的对象（LocalKnowledgeBase）→ 返回绑定方法，调用即 kb.search(...)。
    - 本身就是 callable（测试假函数 / 普通函数）→ 原样，不经包装。
    - 两者皆非 → TypeError，把配置错误暴露在注册期而非运行期。

    >>> kb.search("香蕉", top_k=3)  # 注册后 construct("kb-demo")("香蕉", 3)
    """
    if hasattr(retriever, "search") and callable(retriever.search):
        return retriever.search
    if callable(retriever):
        return retriever
    raise TypeError(f"无法作为检索器: {retriever!r}（需要 .search 方法或 callable）")


class KnowledgeRegistry:
    """知识库注册表：knowledgebase_id → 检索器（Retriever 签名）。

    与 ToolRegistry/ModelRegistry 对称：
    - register(kb_id, kb) 只做归一化不做构造。
    - construct(kb_id) 按 id 取出检索器，未注册抛 KeyError。
    - build_map(kb_ids) 一次解析多个，供 chat.py build 装配用。
    """
    def __init__(self) -> None:
        self._retrievers: Dict[str, Retriever] = {}

    def register(self, code: str, retriever) -> None:
        """注册知识库；LocalKnowledgeBase 或 callable 均归一化为检索器。"""
        self._retrievers[code] = normalize_retriever(retriever)

    def construct(self, knowledge_base_id: str) -> Retriever:
        """按 id 取出检索器；未注册则报错（对齐 construct_tool 的错误风格）。"""
        if knowledge_base_id not in self._retrievers:
            raise KeyError(f"知识库未注册: '{knowledge_base_id}'")
        return self._retrievers[knowledge_base_id]

    def build_map(self, knowledgebase_ids) -> Dict[str, Retriever]:
        """把一批 kb_id 解析成 {id: 检索器} 的 Map。"""
        return {code: self.construct(code) for code in knowledgebase_ids}
