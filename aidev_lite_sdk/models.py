from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
from .memory.long_term import LongTermMemory
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field

from langchain_core.tools import BaseTool
from .packages.knowledge.models import KnowledgeQueryOptions
from .enums import AgentType

Tool = Callable[[str], str]


class AgentConfig(BaseModel):
    """对齐 AIDev 协议的精简版 Agent 配置。

    新增真实协议字段；agent_type / max_steps 为 V1 遗留字段，
    后续步骤会迁移到 BuildExtras，迁移完成后移除。
    """
    model_config = ConfigDict(frozen=True)

    agent_code: str
    agent_name: Optional[str] = None
    chat_model: Optional[str] = None
    non_thinking_llm: Optional[str] = None
    role_prompts: List[str] = Field(default_factory=list)
    tool_codes: List[str] = Field(default_factory=list)
    knowledgebase_ids: List[str] = Field(default_factory=list)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=0)
    agent_info: dict = Field(default_factory=dict)

    agent_type: AgentType = AgentType.CHAT
    max_steps: int = Field(default=3, ge=0)

    knowledgebase_ids: List[str] = Field(default_factory=list)
    knowledge_query_options: Optional[KnowledgeQueryOptions] = None

class ExecuteKwargs(BaseModel):
    """执行期参数包：一次 execute 调用时的运行时参数（对应标准实现）。

    V4：新增 stream 开关——False 返回最终 dict，True 返回事件生成器（AG-UI 简化 6 事件）。
    """
    session_code: Optional[str] = None
    user_message: Optional[str] = None
    version: Optional[int] = None
    stream: bool = False


@dataclass(frozen=True)
class Decision:
    kind: str
    answer: Optional[str] = None
    tool_name: Optional[str] = None
    tool_input: Optional[str] = None
    tool_args: Optional[dict] = None  # V6.1：多参数工具调用，优先于 tool_input


@dataclass
class DefaultState:
    messages: List[str] = field(default_factory=list)
    observations: List[str] = field(default_factory=list)
    step_count: int = 0
    status: str = "running"
    stop_reason: Optional[str] = None
    final_answer: Optional[str] = None
    error: Optional[str] = None
    memory: Optional[LongTermMemory] = None


@dataclass(frozen=True)
class ToolExecutionResult:
    success: bool
    observation: Optional[str] = None
    stop_reason: Optional[str] = None
    error: Optional[str] = None


DecisionFunction = Callable[[List[BaseMessage]], Decision]
ToolMap = Dict[str, BaseTool]   # V6.1：工具从裸函数升级为 BaseTool
