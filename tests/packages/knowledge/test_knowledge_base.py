"""V7：本地知识库——Markdown 切块、向量索引、相似度检索。

对应标准实现：knowledgebase 按 id 注册、检索返回带来源的片段。
Lite 简化：纯内存 dict 索引（source → chunk 向量），无向量库、无落盘。

语义约定：
- 无召回（所有相似度 ≤0）返回 []，与"该知识库与问题无关"等价。
- 空 query 返回 []（不做任何检索）。
- search 结果按相似度降序、最多 top_k 条，每条带 source/text/score。
"""

import unittest

from aidev_lite_sdk.packages.knowledge.chunker import chunk_markdown
from aidev_lite_sdk.packages.knowledge.store import (
    LocalKnowledgeBase,
    build_knowledge_base_from_directory,
)


class TestChunkMarkdown(unittest.TestCase):
    def test_short_text_single_chunk(self) -> None:
        """短文只切一块，且 content 与原文一致。"""
        text = "AIDev Lite 是一个学习用 Agent SDK。"
        chunks = chunk_markdown(text, chunk_size=300)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_long_text_splits_into_multiple_chunks(self) -> None:
        """长文按空行分段再合并，切出多块且每块 ≤ chunk_size。"""
        paras = [
            "香蕉是一种水果。",
            "苹果也是一种水果。",
            "量子纠缠是物理学概念。",
        ]
        text = "\n\n".join(paras)
        chunks = chunk_markdown(text, chunk_size=20)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 20)

    def test_paragraph_is_kept_intact_when_fits(self) -> None:
        """单段放得下时不被拦腰截断（段内不拆）。"""
        para = "香蕉是一种水果，产自热带。"
        chunks = chunk_markdown(para, chunk_size=200)
        self.assertEqual(chunks, [para])


class TestLocalKnowledgeBase(unittest.TestCase):
    def _make_kb(self) -> LocalKnowledgeBase:
        kb = LocalKnowledgeBase(name="test-kb")
        kb.add_documents("banana.md", ["香蕉是黄色的水果。", "香蕉产自热带地区。"])
        kb.add_documents("apple.md", ["苹果是红色的水果。", "苹果常被做成馅饼。"])
        return kb

    def test_add_documents_returns_chunk_count(self) -> None:
        """add_documents 返回该源切出的块数。

        注意：texts 会先 join 再切块，短文本会合并——因此用小的
        chunk_size 逼出 3 块，验证计数 = 切出的块数而非传入条数。
        """
        kb = LocalKnowledgeBase(name="test-kb", chunk_size=10)
        count = kb.add_documents("pear.md", ["梨是白色的水果。", "梨汁很甜。", "梨树很高。"])
        self.assertEqual(count, 3)

    def test_search_returns_relevant_chunks_with_source(self) -> None:
        """相关查询召回对应源，且结果按分数降序、带 source。"""
        kb = self._make_kb()
        hits = kb.search("香蕉", top_k=2)
        self.assertGreater(len(hits), 0)
        # 所有命中都带来源
        self.assertTrue(all(h.source for h in hits))
        # 香蕉相关的块应排在苹果相关的块前面
        sources = [h.source for h in hits]
        self.assertEqual(sources[0], "banana.md")
        # 分数降序
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_search_no_recall_returns_empty(self) -> None:
        """查询与所有文档无共享 gram → 返回 []（不是空分数列表）。"""
        kb = self._make_kb()
        hits = kb.search("量子纠缠", top_k=3)
        self.assertEqual(hits, [])

    def test_search_respects_top_k(self) -> None:
        """最多返回 top_k 条。"""
        kb = self._make_kb()
        hits = kb.search("水果", top_k=1)
        self.assertEqual(len(hits), 1)

    def test_search_empty_query_returns_empty(self) -> None:
        """空 query 不做检索，返回 []。"""
        kb = self._make_kb()
        self.assertEqual(kb.search("", top_k=3), [])
        self.assertEqual(kb.search("   ", top_k=3), [])


class TestBuildKnowledgeBaseFromDirectory(unittest.TestCase):
    def test_missing_directory_returns_empty_kb(self) -> None:
        """目录缺失/无文件必须返回空 KB，不抛错（demo/e2e 容错）。"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            kb = build_knowledge_base_from_directory(tmp, name="empty")
            self.assertEqual(kb.name, "empty")
            self.assertEqual(kb.search("香蕉", top_k=3), [])


if __name__ == "__main__":
    unittest.main()
