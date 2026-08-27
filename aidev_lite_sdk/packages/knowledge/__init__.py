"""知识库子包：纯手写检索（n-gram + crc32 + 余弦，零依赖）。"""

from .chunker import chunk_markdown
from .embedder import cosine_similarity, embed, ngrams
from .models import KnowledgeQueryOptions, RetrievedChunk, Retriever
from .store import LocalKnowledgeBase, build_knowledge_base_from_directory

__all__ = [
    "KnowledgeQueryOptions",
    "RetrievedChunk",
    "Retriever",
    "ngrams",
    "embed",
    "cosine_similarity",
    "chunk_markdown",
    "LocalKnowledgeBase",
    "build_knowledge_base_from_directory",
]
