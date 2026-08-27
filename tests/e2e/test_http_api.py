"""HTTP Chat 接口测试：起真实 server，用 urllib 发请求验证端到端行为。"""

import json
import threading
import unittest
import urllib.error
import urllib.request

from aidev_lite_platform.api.app import build_demo_application, create_server


class TestChatHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = build_demo_application()
        # port=0 让系统分配随机空闲端口，测试不依赖固定端口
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
            f"http://127.0.0.1:{self.port}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_chat_endpoint_returns_answer(self) -> None:
        status, payload = self._post({
            "agent_code": "calculator-agent",
            "session_code": "http-session",
            "user_message": "计算 2 + 3",
        })

        self.assertEqual(status, 200)
        self.assertEqual(payload["answer"], "答案是 5")
        self.assertEqual(payload["status"], "completed")

    def test_chat_endpoint_second_round_reuses_session(self) -> None:
        self._post({
            "agent_code": "calculator-agent",
            "session_code": "http-session-2",
            "user_message": "计算 2 + 3",
        })
        status, payload = self._post({
            "agent_code": "calculator-agent",
            "session_code": "http-session-2",
            "user_message": "计算 7 + 8",
        })

        self.assertEqual(status, 200)
        self.assertEqual(payload["answer"], "答案是 15")

    def test_chat_endpoint_missing_fields_returns_400(self) -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/chat",
            data=json.dumps({"user_message": "计算 2 + 3"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
