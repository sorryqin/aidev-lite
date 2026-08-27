"""V7：纯手写 embedding——字符 n-gram + crc32 哈希 + 余弦（零新依赖）。

对应标准实现：真实检索先向量粗召回再 LLM 细粒度打分；V7 用最轻的
"字符 n-gram 稀疏向量 + 纯 Python 余弦"代替，机制可见、离线可测。

设计要点：
- ngrams 产出**长度 2..n** 的 gram（bigram + trigram）。只用严格 3-gram 时，
  中文 2 字查询（如"香蕉"）会退化成单 gram，与文档的 3-gram 永不共享，召回失败。
- 哈希必须用 zlib.crc32（确定性）；内置 hash(str) 进程内随机加盐，跨进程不一致。
"""

import unittest

from aidev_lite_sdk.packages.knowledge.embedder import cosine_similarity, embed, ngrams


class TestNgrams(unittest.TestCase):
    def test_ngrams_produces_bigrams_and_trigrams(self) -> None:
        """n=3 时产出全部 bigram + trigram（长度 2..3）。"""
        self.assertEqual(
            list(ngrams("hello")),
            ["he", "el", "ll", "lo", "hel", "ell", "llo"],
        )

    def test_ngrams_short_chinese_word_uses_bigram(self) -> None:
        """2 字中文词只产出 1 个 bigram，保证 2 字查询可召回。"""
        self.assertEqual(list(ngrams("香蕉")), ["香蕉"])

    def test_ngrams_lowercases(self) -> None:
        """ngram 前统一小写，避免大小写不一致导致召回失败。"""
        self.assertEqual(list(ngrams("AbC")), ["ab", "bc", "abc"])


class TestEmbed(unittest.TestCase):
    def test_embed_is_deterministic(self) -> None:
        """同一输入两次 embed 结果相等（验证 crc32 确定性，杜绝内置 hash()）。"""
        self.assertEqual(embed("你好世界"), embed("你好世界"))

    def test_embed_differs_for_different_text(self) -> None:
        """不同文本的向量不同（有共享 gram 也至少不是完全相等）。"""
        self.assertNotEqual(embed("香蕉"), embed("苹果"))

    def test_embed_returns_count_vector(self) -> None:
        """向量是 {gram_hash: 出现次数} 的稀疏 dict。"""
        vec = embed("香蕉")
        # "香蕉" 只有 1 个 bigram → 恰好 1 个键、值 1.0
        self.assertEqual(len(vec), 1)
        self.assertEqual(sum(vec.values()), 1.0)


class TestCosineSimilarity(unittest.TestCase):
    def test_cosine_identical_is_one(self) -> None:
        """同一向量自相似为 1.0（浮点舍入容忍到 6 位）。"""
        v = embed("香蕉是黄色的水果")
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=6)

    def test_cosine_disjoint_is_zero(self) -> None:
        """无共享 gram 的两个向量相似度为 0.0。"""
        a = embed("香蕉黄色的")
        b = embed("量子纠缠态")  # 与 a 无共享 bigram/trigram
        self.assertEqual(cosine_similarity(a, b), 0.0)

    def test_cosine_empty_vector_is_zero(self) -> None:
        """空向量（无 gram）相似度为 0.0，不抛除零错误。"""
        self.assertEqual(cosine_similarity({}, embed("香蕉")), 0.0)
        self.assertEqual(cosine_similarity(embed("香蕉"), {}), 0.0)


if __name__ == "__main__":
    unittest.main()
