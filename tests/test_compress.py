import unittest

from langchain_core.messages import HumanMessage

from aidev_lite_sdk.memory.compress import compress_messages, compress_text, count_tokens


class TestCountTokens(unittest.TestCase):
    def test_empty_string_counts_as_one(self) -> None:
        self.assertEqual(count_tokens(""), 1)

    def test_roughly_one_token_per_four_chars(self) -> None:
        self.assertEqual(count_tokens("abcdefgh"), 2)


class TestCompressText(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        text = "hello"
        self.assertEqual(compress_text(text, max_tokens=100), text)

    def test_long_text_keeps_head_and_tail(self) -> None:
        text = "x" * 1000
        compressed = compress_text(text, max_tokens=50)

        self.assertIn("[内容已压缩]", compressed)
        self.assertTrue(compressed.startswith("x"))
        self.assertTrue(compressed.endswith("x"))


class TestCompressMessages(unittest.TestCase):
    def _msgs(self, texts):
        return [HumanMessage(content=t) for t in texts]

    def test_under_budget_unchanged(self) -> None:
        messages = self._msgs(["a", "b", "c"])
        self.assertEqual(compress_messages(messages, max_tokens=1000), messages)

    def test_over_budget_keeps_recent_messages(self) -> None:
        messages = self._msgs(["x" * 400, "x" * 400, "recent"])
        compressed = compress_messages(messages, max_tokens=30)

        # 最新消息保留完整
        self.assertEqual(compressed[-1].content, "recent")
        # 老消息被压缩（包含省略标记）
        self.assertTrue(any("[内容已压缩]" in m.content for m in compressed))

    def test_does_not_modify_input_list(self) -> None:
        messages = self._msgs(["x" * 400, "recent"])
        original = list(messages)

        compress_messages(messages, max_tokens=10)

        self.assertEqual(messages, original)


if __name__ == "__main__":
    unittest.main()
