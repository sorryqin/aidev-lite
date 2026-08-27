"""ReAct 图运行时：LangGraph StateGraph（对应标准实现）。

图结构（对照真实 core/graphs/react/graph.py 的 _build_state_graph）：
    START → model
    model → (should_continue) → tools / END
    tools → model

- 消息用 Annotated[list, add_messages] 自动合并。
- 模型输出转成 AIMessage（final→content / tool→tool_calls），路由沿用标准的 _should_continue。
- 工具调用在 tools 节点执行，结果以 ToolMessage 进入历史。
- 超限由 LangGraph recursion_limit 中断（不再手写 while）。
"""

from typing import Optional, Annotated, Any, List, TypedDict, Dict
import time
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ....models import ToolMap
from ....packages.model_management.adapter import ChatModelAdapter

from pydantic import ValidationError

from ....packages.resource_manager.registries import ensure_structured_tool
from ....packages.knowledge.models import RetrievedChunk, Retriever


TOOL_RESULT_TOO_LONG_MESSAGE = "本次工具调用返回结果超长，请重新调整调用参数"
class ReActState(TypedDict):
    """LangGraph 图状态：消息自动合并，其余字段透传。"""
    messages: Annotated[List[BaseMessage], add_messages]
    knowledge_content: Optional[str]
    reference_doc: Optional[List[dict]]

def _should_continue(state: ReActState) -> str:
    """条件路由：最后一条消息是带 tool_calls 的 AIMessage → 去 tools，否则 END。

    沿用标准的 _should_continue。
    """
    messages = state.get("messages", [])
    if not messages:
        return "end"

    last_message = messages[-1]
    if isinstance(last_message, AIMessage) and getattr(last_message, "tool_calls", []):
        return "tools"

    return "end"

class ReActAgentBuilder:
    def __init__(
            self,
            adapter: ChatModelAdapter,
            tools: ToolMap,
            max_steps: int,
            *,
            result_limit: Optional[int] = None,
            role_prompts: Optional[List[str]] = None,
            temperature: Optional[float] = None,
            max_tokens: Optional[int] = None,
            knowledge_retrievers: Optional[Dict[str, Retriever]] = None,
            knowledge_top_k: int = 3,
        ) -> None:
        self.adapter = adapter
        self.tools = {code: ensure_structured_tool(code, t) for code, t in tools.items()}
        self.max_steps = max_steps
        self.result_limit = result_limit
        self.role_prompts = role_prompts
        self.temperature = temperature
        self.max_token = max_tokens
        self.knowledge_retrievers = knowledge_retrievers
        self.knowledge_top_k = knowledge_top_k


    def _model_node(self, state: ReActState) -> dict:
        """模型节点：调用模型适配器，直接拿 AIMessage。

        对应标准实现：模型返回带 tool_calls 的 AIMessage 时，
        _should_continue 自动路由到 tools。
        """
        messages = state.get("messages", [])
        system = [SystemMessage(p) for p in (self.role_prompts or [])]
        kc = state.get("knowledge_content")
        if kc:
            system.append(SystemMessage(kc))
        messages = system + messages
        return {"messages": [self.adapter.invoke(
            messages,
            tools=list(self.tools.values()),
            temperature = self.temperature,
            max_tokens=self.max_token,
        )]}
    

    def _knowledge_node(self, state: ReActState) -> dict:
        """知识节点：每轮开头检索一次，把结果写进 state 字段（不进 messages）。

        对应标准的 KnowledgeRag：
        - query 取最后一条 HumanMessage（会话续接时才是"当前问题"）。
        - 跨知识库全局编号 [n]，parts/refs 分别进 knowledge_content / reference_doc。
        - 必须**始终**写回两个键：无 query / 无检索器 / 无召回时写 None/[]，
        否则 checkpoint 里上一轮的知识残留会污染本轮模型输入。
        """
        messages = state.get("messages", [])
        query = next(
            (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
            "",
        )
        if not query or not self.knowledge_retrievers:
            return {"knowledge_content": None, "reference_doc": []}

        parts, refs = [], []
        idx = 1  # 跨 KB 全局编号
        for retriever in self.knowledge_retrievers.values():
            for hit in retriever(query, self.knowledge_top_k):
                parts.append(f"[{idx}] (来源: {hit.source})\n{hit.text}")
                refs.append({"index": idx, "source": hit.source})
                idx += 1

        if not parts:
            return {"knowledge_content": None, "reference_doc": []}

        knowledge_content = (
            "请优先依据以下知识库内容回答问题。回答时若使用了某条知识，"
            "请在答案中用 [n] 标注其编号（如 [1]）。"
            "若知识库内容与问题无关，请忽略。\n\n"
            + "\n\n".join(parts)
        )
        return {"knowledge_content": knowledge_content, "reference_doc": refs}


    def _tool_node(self, state: ReActState) -> dict:
        """工具节点：对 tool_calls 逐个 invoke（StructuredTool + Pydantic 校验）。

        V6.1 对齐标准 core/nodes/tool：
        - tool.invoke(args) 自动参数校验。
        - 错误分类为三类 ToolMessage(status="error", error_type=...)：
          argument（ValidationError）/ timeout（TimeoutError）/ business（其他）。
        - 未注册工具仍抛 KeyError（回归红线）。
        """
        messages = state.get("messages", [])
        last_message = messages[-1]

        results = []
        for tool_call in last_message.tool_calls:
            name = tool_call["name"]
            if name not in self.tools:
                raise KeyError(f"工具 '{name}' 未注册")

            tool = self.tools[name]
            args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id", "")
            try:
                t1 = time.monotonic()
                observation = tool.invoke(args)
                duration = int((time.monotonic() - t1) * 1000)

                # V6.2 输出限制：超长替换为提示语 + status="error"（对齐标准 result_limit_wrapper）
                if self.result_limit is not None and len(str(observation)) > self.result_limit:
                    msg = ToolMessage(
                        content=TOOL_RESULT_TOO_LONG_MESSAGE,
                        tool_call_id=tool_call_id, name=name, status="error",
                    )
                else:
                    msg = ToolMessage(content=str(observation), tool_call_id=tool_call_id, name=name)

                # V6.2 计时：duration/description 写进 additional_kwargs（对齐标准 timer_wrapper）
                msg.additional_kwargs["duration"] = duration
                msg.additional_kwargs["description"] = tool.description
                results.append(msg)

            except ValidationError:
                msg = ToolMessage(
                    content="参数错误: 工具参数校验失败，请检查参数类型与必填项",
                    tool_call_id=tool_call_id, name=name, status="error",
                )
                msg.additional_kwargs["error_type"] = "argument"
                results.append(msg)
            except TimeoutError:
                msg = ToolMessage(
                    content="超时: 工具调用超时",
                    tool_call_id=tool_call_id, name=name, status="error",
                )
                msg.additional_kwargs["error_type"] = "timeout"
                results.append(msg)
            except Exception as e:
                msg = ToolMessage(
                    content=str(e), tool_call_id=tool_call_id, name=name, status="error",
                )
                msg.additional_kwargs["error_type"] = "business"
                results.append(msg)

        return {"messages": results}


    def build(self, checkpointer=None) -> tuple:
        """用 StateGraph 组装图并 compile，返回 (compiled_graph, RunnableConfig)。"""
        graph = StateGraph(ReActState)
        graph.add_node("model", self._model_node)
        graph.add_node("tools", self._tool_node)

        if self.knowledge_retrievers:
            graph.add_node("knowledge", self._knowledge_node)
            graph.add_edge(START, "knowledge")
            graph.add_edge("knowledge", "model")
        else:
            graph.add_edge(START, "model")
        
        graph.add_conditional_edges(
            "model",
            _should_continue,
            {"tools": "tools", "end": END},
        )
        graph.add_edge("tools", "model")

        compiled = graph.compile(checkpointer=checkpointer)

        from langchain_core.runnables import RunnableConfig
        config = RunnableConfig()
        config["recursion_limit"] = self.max_steps * 2 + 2
        return compiled, config
