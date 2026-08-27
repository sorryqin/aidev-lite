"""Markdown 切块：先按空行分段，再把小段合并到 ≤ chunk_size。

对应标准的 MarkdownHeaderTextSplitter 的语义切片；
V7 只按段落切，不做标题感知——够 demo 用，也避免过度设计。
"""

import re

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def chunk_markdown(text: str, chunk_size: int = 300) -> list[str]:
    """把 Markdown 文本切成 ≤ chunk_size 的块。

    策略：按空行把正文拆成"段落"，然后贪心合并：
      当前块 + 下一段 放得下 → 并进去；放不下 → 当前块定稿、开新块。
    这样段内永不被拦腰截断（test_paragraph_is_kept_intact_when_fits 锁），
    而多个短段又能合成一块减少检索条数。

    切块粒度的作用：切太小 → 检索时上下文碎片多、无效；切太大 →
    块内含无关内容、相似度被稀释。300 字符是演示场景的经验值。
    """
    paragraphs = [p.strip() for p in _PARAGRAPH_BREAK.split(text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks
