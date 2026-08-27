"""V4.4：/api/chat/completions HTTP 测试（非流式 OpenAI 风格 + SSE 流式）。

对应标准的非流式返回（services/agent/chat.py）：
- 非流式 dict：{"choices": [{"delta": {"role": "assistant", "content": ...}}], "model", "id"}。
- 流式：text/event-stream，逐事件 data 帧（run_started/.../run_finished）。
"""

import json
import threading
import unittest
import urllib.request

from aidev_lite_platform.api.app import build_demo_application, create_server


class TestCompletionsHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = build_demo_application()
        # port=0 让系统分配随机空闲端口
        cls.server = create_server(app, host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _post(self, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _parse_sse(self, raw: str):
        events = []
        for line in raw.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        return events

    def test_non_stream_returns_openai_style(self) -> None:
        status, raw = self._post({
            "agent_code": "calculator-agent",
            "session_code": "comp-s1",
            "user_message": "计算 2 + 3",
        })

        payload = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(payload["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(payload["choices"][0]["delta"]["content"], "答案是 5")
        self.assertEqual(payload["model"], "scripted")

    def test_stream_returns_sse_event_sequence(self) -> None:
        status, raw = self._post({
            "agent_code": "calculator-agent",
            "session_code": "comp-s2",
            "user_message": "计算 2 + 3",
            "stream": True,
        })

        self.assertEqual(status, 200)
        events = self._parse_sse(raw)
        types = [e["type"] for e in events]

        self.assertEqual(types[0], "run_started")
        self.assertEqual(types[-1], "run_finished")
        self.assertIn("tool_started", types)
        self.assertIn("tool_finished", types)
        self.assertIn("message_delta", types)

    def test_stream_accumulates_final_answer(self) -> None:
        status, raw = self._post({
            "agent_code": "calculator-agent",
            "session_code": "comp-s3",
            "user_message": "计算 7 + 8",
            "stream": True,
        })

        events = self._parse_sse(raw)
        final = [e for e in events if e["type"] == "run_finished"][-1]
        self.assertEqual(final["answer"], "答案是 15")


if __name__ == "__main__":
    unittest.main()
