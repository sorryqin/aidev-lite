"""V5.2 E2E：HTTP 指定 Agent 版本运行。

自包含 app：注册 m1/m2（分别答 "v1 答案"/"v2 答案"），publish 两版配置。
POST /api/chat 带 version → 返回对应版本的答案；不带 version → 最新版。
"""

import json
import threading
import unittest
import urllib.request

from aidev_lite_platform.api.app import create_server
from aidev_lite_platform.application import create_application
from aidev_lite_sdk.models import Decision


def decide_v1(messages) -> Decision:
    return Decision(kind="final", answer="v1 答案")


def decide_v2(messages) -> Decision:
    return Decision(kind="final", answer="v2 答案")


def make_versioned_app():
    app = create_application(decide=decide_v1, tools={})
    app.resource_manager.register_model("m1", decide_v1)
    app.resource_manager.register_model("m2", decide_v2)
    app.publish_agent("versioned-agent", {"agent_type": "chat", "chat_model": "m1", "max_steps": 3})
    app.publish_agent("versioned-agent", {"agent_type": "chat", "chat_model": "m2", "max_steps": 3})
    return app


class TestVersionHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app = make_versioned_app()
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
            return json.loads(resp.read().decode("utf-8"))

    def test_chat_with_version_runs_that_version(self) -> None:
        result = self._post({
            "agent_code": "versioned-agent",
            "session_code": "vs-1",
            "user_message": "hi",
            "version": 1,
        })
        self.assertEqual(result["answer"], "v1 答案")

    def test_chat_without_version_runs_latest(self) -> None:
        result = self._post({
            "agent_code": "versioned-agent",
            "session_code": "vs-2",
            "user_message": "hi",
        })
        self.assertEqual(result["answer"], "v2 答案")

    def test_chat_with_latest_explicit_version(self) -> None:
        result = self._post({
            "agent_code": "versioned-agent",
            "session_code": "vs-3",
            "user_message": "hi",
            "version": 2,
        })
        self.assertEqual(result["answer"], "v2 答案")


if __name__ == "__main__":
    unittest.main()
