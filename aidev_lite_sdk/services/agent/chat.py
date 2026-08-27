from typing import Optional, Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ...enums import AgentType
from ...models import ExecuteKwargs
from .registry import AgentBuildContext
from ...memory.compress import compress_messages
from ...memory.long_term import InMemoryLongTermMemory
from ...session.checkpoint_store import InMemoryCheckpointStore
from ..stream import stream_agent_events



class ChatCompletionAgent:
    agent_type = AgentType.CHAT

    def __init__(
            self,
            checkpoint_store: Optional[InMemoryCheckpointStore] = None,
            memory: Optional[InMemoryLongTermMemory] = None,
            max_history_tokens: int = 1000,
    ) -> None:
        self.agent_code: Optional[str] = None
        self.graph = None
        self.runnable_config: Optional[dict] = None
        self.is_stopped = False
        self.checkpoint_store = checkpoint_store
        self.memory = memory
        self.max_history_tokens = max_history_tokens

    def build(self, ctx: AgentBuildContext) -> "ChatCompletionAgent":
        """在空种子实例上写入构建结果并返回 self。"""
        if ctx.chat is None or ctx.chat.agent_cls is None:
            raise RuntimeError("ChatCompletionAgent.build 需要 ctx.chat（含 agent_cls）")
        if ctx.agent_config is None:
            raise RuntimeError("ChatCompletionAgent.build 需要 ctx.agent_config")

        config = ctx.agent_config
        if not config.chat_model:
            raise ValueError("请配置智能体默认模型并重新发布")

        adapter = ctx.resource_manager.get_adapter(config.chat_model)
        tools = {code: ctx.resource_manager.construct_tool(code) for code in config.tool_codes}
        retrivers = {
            code: ctx.resource_manager.construct_retriever(code)
            for code in config.knowledgebase_ids
        }
        top_k = config.knowledge_query_options.top_k if config.knowledge_query_options else 3
        executor = ctx.chat.agent_cls.get_agent_executor(
            adapter=adapter,
            tools=tools,
            max_steps=config.max_steps,
            checkpointer=ctx.chat.checkpointer,
            role_prompts=config.role_prompts,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            knowledge_retrivers=retrivers,
            knowledge_top_k=top_k,
        )
        self.agent_code = ctx.agent_code
        self.graph, self.runnable_config = executor
        # LangGraph 图已自带 InMemorySaver（build 时注入），不再需要手写 checkpoint_store
        return self

    def execute(self, kwargs: ExecuteKwargs) -> Any:
        """执行请求。stream=False 返回最终 dict；stream=True 返回事件生成器。

        会话恢复由 InMemorySaver + thread_id 自动完成。
        """
        if self.graph is None:
            raise RuntimeError("Agent 未构建，请先调用 build()")
        if self.is_stopped:
            raise RuntimeError("Agent 已停止")

        user_message = kwargs.user_message
        if not user_message:
            raise ValueError("ExecuteKwargs.user_message 不能为空")
        session_code = kwargs.session_code

        config = RunnableConfig()
        config["configurable"] = {"thread_id": session_code or "default"}
        if self.runnable_config:
            config["recursion_limit"] = self.runnable_config.get("recursion_limit")

        if kwargs.stream:
            import uuid
            return stream_agent_events(
                self.graph,
                [HumanMessage(content=user_message)],
                config,
                thread_id=session_code or "default",
                run_id=uuid.uuid4().hex,
                should_stop=lambda: self.is_stopped,
            )

        result = self.graph.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
        )

        # 压缩历史（LangGraph 消息格式）
        if self.max_history_tokens:
            result["messages"] = compress_messages(result["messages"], self.max_history_tokens)
        return result


    def stop(self) -> None:
        """阻止后续 execute。"""
        self.is_stopped = True
