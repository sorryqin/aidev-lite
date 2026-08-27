"""知识库数据结构：查询选项 + 检索结果 + 检索器签名。

对应标准的 KnowledgeSettings 的最小切片：真实字段约 20 个，
V7 只留 top_k 一个；真实引用走 out-of-band REFERENCE_DOC 事件，
V7 靠 RetrievedChunk 的 source 让模型在答案里写 [n]。
"""

from dataclasses import dataclass
from typing import Callable, List

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeQueryOptions(BaseModel):
    """知识库查询选项（对齐标准 KnowledgeSettings 的 top_k 切片）。

    - top_k：每轮检索最多取回多少块。默认 3，范围 [1, 10]，
      与标准 Agent SDK 的检索条数量级一致。
    """
    model_config = ConfigDict(frozen=True)

    top_k: int = Field(default=3, ge=1, le=10)


@dataclass
class RetrievedChunk:
    """一条检索结果。

    - source：来源文档名（如 banana.md），供模型写 [1] (来源: banana.md)。
    - text：命中的块内容。
    - score：与 query 的余弦相似度（0~1）。
    - index：跨知识库的全局编号，由图的 _knowledge_node 统一分配。
      注意 store.search 自己不知道编号，index 由上层决定——这是"纯 JSON"
      的一部分，保证放进 checkpoint 时不含 pydantic 对象。
    """
    source: str
    text: str
    score: float
    index: int


# 检索器签名：输入 query + top_k，输出排序后的块列表。
# 这样 Callable 检索器（测试用假函数）和 LocalKnowledgeBase.search 都能注册。
Retriever = Callable[[str, int], List[RetrievedChunk]]
