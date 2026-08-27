"""纯手写 embedding：字符 n-gram + crc32 哈希 + 余弦（零依赖）。

对应标准的向量粗召回：真实用向量模型编码，V7 用字符 n-gram
的稀疏 count 向量代替。机制可见、离线可测。

两个关键决策（为什么这样写）：
- ngrams 产出长度 2..n 的 gram（bigram + trigram）。只用严格 3-gram 时，
  中文 2 字查询（如"香蕉"）退化成单 gram，与文档的 3-gram 永不共享，召回失败。
- 哈希必须用 zlib.crc32（确定性）。内置 hash(str) 对 str 进程内随机加盐，
  每次进程启动结果不同，跨进程 embedding 不可比。
"""

import re
import zlib
from typing import Dict, Iterable, List

_WHITESPACE = re.compile(r"\s+")


def ngrams(text: str, n: int = 3) -> Iterable[str]:
    """产出长度 2..n 的所有字符 gram。

    先把文本小写、空白折叠（\n、\t、多空格归一成单空格），再滑动窗口。
    小写化让 "Banana"/"banana" 共享 gram；空白折叠避免"换行位置不同"
    这种与语义无关的差异把向量拆散。

    >>> list(ngrams("hello"))
    ['he', 'el', 'll', 'lo', 'hel', 'ell', 'llo']
    """
    cleaned = _WHITESPACE.sub(" ", text.lower()).strip()
    for size in range(2, n + 1):
        for i in range(len(cleaned) - size + 1):
            yield cleaned[i : i + size]


def embed(text: str, n: int = 3) -> Dict[int, float]:
    """text → 稀疏 count 向量 {gram 的 crc32 哈希: 出现次数}。

    - 哈希值是 int（crc32 返回 0~2^32），比字符串键省内存、比较更快。
    - 值用出现次数（count），所以"香蕉香蕉" 里 gram "香蕉" 权重是 2，
      长文本含多次的 gram 相似度贡献更高——比 0/1 布尔向量更准。
    """
    counts: Dict[int, float] = {}
    for gram in ngrams(text, n):
        key = zlib.crc32(gram.encode("utf-8"))
        counts[key] = counts.get(key, 0.0) + 1.0
    return counts


def cosine_similarity(a: Dict[int, float], b: Dict[int, float]) -> float:
    """两个稀疏 count 向量的余弦相似度（纯 Python，不引 numpy）。

    余弦 = 点积 / (|a| * |b|)。稀疏 dict 只迭代共享的键求点积。
    任一向量为空 → 返回 0.0（不抛除零），与"无共享内容"同语义。
    """
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    norm_a = sum(v * v for v in a.values()) ** 0.5
    norm_b = sum(v * v for v in b.values()) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
