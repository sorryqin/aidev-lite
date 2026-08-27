"""本地知识库：纯内存的 source → 块向量 索引。

对应标准的 KnowledgeBase；Lite 简化：不落盘、不接向量库，
每个源（一个 .md 文件）切块后各自 embed 存进 dict。
"""

import re
from pathlib import Path
from typing import Dict, List, Optional

from .chunker import chunk_markdown
from .embedder import cosine_similarity, embed
from .models import RetrievedChunk

_MD_FILE = re.compile(r"\.md$", re.IGNORECASE)


class LocalKnowledgeBase:
    """一个命名知识库。search 是 Retriever 兼容的签名（query, top_k → chunks）。"""

    def __init__(self, name: str, chunk_size: int = 300, n: int = 3) -> None:
        self.name = name
        self.chunk_size = chunk_size
        self.n = n
        self._vectors: Dict[str, List[tuple[Dict[int, float], str]]] = {}

    def add_documents(self, source: str, texts: List[str]) -> int:
        """把一个来源的全部文本切块并索引，返回块数。

        - source：来源标识（demo 里是 .md 文件名，如 "usage_guide.md"）。
        - 每个块存 (向量, 原文) 元组；检索时拿向量算相似度、返回时给原文。
        """
        blocks = chunk_markdown("\n\n".join(texts), self.chunk_size)
        self._vectors[source] = [(embed(block, self.n), block) for block in blocks]
        return len(blocks)

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """query → 全库余弦相似度 → 降序取 top_k。

        两个语义约定（与测试锁一致）：
        - 空 query（空白折叠后为空）→ 不检索，返回 []。
        - 最高分 ≤ 0 → 视为无召回，返回 []，而不是吐一堆 0 分噪音。
        """
        if not query or not query.strip():
            return []
        query_vec = embed(query, self.n)
        scored: List[tuple[float, str, str]] = []
        for source, blocks in self._vectors.items():
            for vec, block in blocks:
                score = cosine_similarity(query_vec, vec)
                if score > 0:
                    scored.append((score, source, block))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored or scored[0][0] <= 0:
            return []
        return [
            RetrievedChunk(source=source, text=text, score=score, index=0)
            for score, source, text in scored[:top_k]
        ]


def build_knowledge_base_from_directory(
    directory: str | Path, name: str = "kb-demo", chunk_size: int = 300
) -> LocalKnowledgeBase:
    """读取目录下所有 .md 建一个知识库。

    - 目录缺失 / 无 .md → 返回空 KB，不抛错。
      这是平台 demo 与 e2e 的容错要求：build_demo_application 被测试直接
      调用，data/ 目录不存在时也必须能建出应用（测试锁在
      test_build_knowledge_base_from_directory）。
    - 每个 .md 文件 = 一个 source，内容整体喂给 add_documents。
    """
    kb = LocalKnowledgeBase(name=name, chunk_size=chunk_size)
    path = Path(directory)
    if not path.is_dir():
        return kb
    for md_file in sorted(path.iterdir()):
        if md_file.is_file() and _MD_FILE.search(md_file.name):
            kb.add_documents(md_file.name, [md_file.read_text(encoding="utf-8")])
    return kb
