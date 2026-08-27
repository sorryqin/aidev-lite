"""默认通用智能体实现。"""

from ...core.graphs.react.graph import ReActAgentBuilder


class CommonQAAgent:
    """SDK 默认通用智能体实现，与 CommonAgentProtocol 结构兼容。

    自定义场景：继承本类并重写 get_agent_executor，注入 common_agent_factory。
    """

    @classmethod
    def get_agent_executor(cls, *, adapter, tools, max_steps, checkpointer=None,
                           role_prompts=None, temperature=None, max_tokens=None,
                           knowledge_retrivers=None, knowledge_top_k=3) -> tuple:
        """创建 Agent 执行器（graph + config）。

        V4：第一个参数从 decide 函数换成模型适配器（ScriptedModelAdapter 包 decide）。
        """
        builder = ReActAgentBuilder(adapter, tools, max_steps,
                                    role_prompts=role_prompts,
                                    temperature=temperature,
                                    max_tokens=max_tokens,
                                    knowledge_retrievers=knowledge_retrivers,
                                    knowledge_top_k=knowledge_top_k,)
        return builder.build(checkpointer=checkpointer)

