"""V4.4：SSE 编码与断开停止测试。

- encode_sse：事件 dict → 标准 SSE data 帧。
- write_sse_stream：客户端断开（write 抛 BrokenPipeError）时静默停止，不再写后续事件。
"""

import json
import unittest

from aidev_lite_platform.api.app import encode_sse, write_sse_stream


class TestEncodeSse(unittest.TestCase):
    def test_encodes_data_frame(self) -> None:
        frame = encode_sse({"type": "run_started", "thread_id": "s1", "run_id": "r1"})

        self.assertTrue(frame.startswith("data: "))
        self.assertTrue(frame.endswith("\n\n"))
        payload = json.loads(frame[len("data: "):].strip())
        self.assertEqual(payload["type"], "run_started")

    def test_keeps_utf8(self) -> None:
        frame = encode_sse({"type": "message_delta", "content": "答案是 5"})
        self.assertIn("答案是 5", frame)


class TestWriteSseStream(unittest.TestCase):
    def test_writes_all_events(self) -> None:
        written = []

        class FakeWfile:
            def write(self, data):
                written.append(data)

            def flush(self):
                pass

        events = iter([
            {"type": "run_started", "thread_id": "t", "run_id": "r"},
            {"type": "message_delta", "content": "hi"},
            {"type": "run_finished", "answer": "hi"},
        ])

        write_sse_stream(FakeWfile(), events)

        self.assertEqual(len(written), 3)

    def test_stops_on_client_disconnect(self) -> None:
        """第二次 write 抛 BrokenPipeError（客户端断开）→ 静默停止，不抛异常。"""
        written = []

        class FakeWfile:
            def write(self, data):
                written.append(data)
                if len(written) >= 2:
                    raise BrokenPipeError()

            def flush(self):
                pass

        events = iter([
            {"type": "run_started", "thread_id": "t", "run_id": "r"},
            {"type": "message_delta", "content": "hi"},
            {"type": "run_finished", "answer": "hi"},
        ])

        write_sse_stream(FakeWfile(), events)  # 不应抛异常

        self.assertEqual(len(written), 2)  # 第三个事件未被写


if __name__ == "__main__":
    unittest.main()
