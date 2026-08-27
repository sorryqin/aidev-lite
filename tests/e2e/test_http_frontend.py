"""前端界面 HTTP 接口测试（可视化聊天界面的后端契约）。

对齐目标：浏览器打开 http://127.0.0.1:8000/ 就能可视化使用 Agent。
路由契约：
- GET /                          → 单文件前端页面（index.html）
- GET /api/agents                → 列出已发布 agent
- GET  /api/sessions             → 会话列表
- POST /api/sessions             → 新建会话
- GET  /api/sessions/<code>/messages → 会话历史消息
- 关键回归：POST /api/chat/completions（流式）也必须落库 session_store，
  前端刷新才能重载历史（此前只有 /api/chat 落库的缺口）。
"""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from aidev_lite_platform.api.app import build_demo_application, create_server


class TestHttpFrontend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 临时 SQLite db：会话历史走持久化路径（内存模式下 session_store 不存在）
        cls.tmp = tempfile.TemporaryDirectory()
        app = build_demo_application(db_path=f"{cls.tmp.name}/demo.db")
        cls.server = create_server(app, host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def _get(self, path: str) -> tuple:
        """GET 返回 (status, 原始 body 字符串)。"""
        url = f"http://127.0.0.1:{self.port}{path}"
        with urllib.request.urlopen(url) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _get_json(self, path: str) -> tuple:
        """GET 返回 (status, 解析后的 JSON dict)。"""
        status, body = self._get(path)
        return status, json.loads(body)

    def _post(self, path: str, payload: dict) -> tuple:
        url = f"http://127.0.0.1:{self.port}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    # ------------------------------------------------------------------ 页面
    def test_index_serves_frontend_page(self) -> None:
        """GET / 返回前端页面（含主聊天区挂载点）。"""
        status, body = self._get("/")

        self.assertEqual(status, 200)
        self.assertIn("<!DOCTYPE html>", body)
        self.assertIn('id="chat-area"', body)

    # ------------------------------------------------------------------ agent
    def test_agents_lists_published_agent(self) -> None:
        """GET /api/agents 返回已发布 agent（含 tool_codes）。"""
        _, data = self._get_json("/api/agents")

        codes = [a["agent_code"] for a in data["agents"]]
        self.assertIn("calculator-agent", codes)
        calc = next(a for a in data["agents"] if a["agent_code"] == "calculator-agent")
        self.assertIn("calculator", calc["tool_codes"])

    # ------------------------------------------------------------------ sessions
    def test_sessions_response_shape(self) -> None:
        """GET /api/sessions 返回 sessions 列表（db 模式）。"""
        _, data = self._get_json("/api/sessions")

        self.assertIsInstance(data["sessions"], list)

    def test_create_session_then_list_and_empty_messages(self) -> None:
        """POST /api/sessions 建会话 → 能查到 → 历史为空。"""
        status, created = self._post("/api/sessions", {
            "session_code": "sess-front-1",
            "session_name": "前端会话",
            "agent_code": "calculator-agent",
        })

        self.assertEqual(status, 200)
        self.assertEqual(created["session_code"], "sess-front-1")

        _, data = self._get_json("/api/sessions")
        codes = [s["session_code"] for s in data["sessions"]]
        self.assertIn("sess-front-1", codes)

        _, data = self._get_json("/api/sessions/sess-front-1/messages")
        self.assertEqual(data["messages"], [])

    # ------------------------------------------------------------------ 落库
    def test_chat_records_turn_in_session(self) -> None:
        """POST /api/chat 一轮 → session_store 里有 user+assistant。"""
        self._post("/api/chat", {
            "agent_code": "calculator-agent",
            "session_code": "sess-chat",
            "user_message": "计算 2 + 3",
        })

        _, data = self._get_json("/api/sessions/sess-chat/messages")
        roles = [m["role"] for m in data["messages"]]
        self.assertEqual(roles, ["user", "assistant"])

    def test_stream_completions_records_turn(self) -> None:
        """回归缺口：流式 completions 此前不落库，前端刷新丢历史。"""
        url = f"http://127.0.0.1:{self.port}/api/chat/completions"
        body = json.dumps({
            "agent_code": "calculator-agent",
            "session_code": "sess-stream",
            "user_message": "计算 2 + 3",
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req) as resp:
            resp.read()  # 消费完 SSE，触发生成器跑完整轮

        _, data = self._get_json("/api/sessions/sess-stream/messages")
        roles = [m["role"] for m in data["messages"]]
        self.assertEqual(roles, ["user", "assistant"])

    # ------------------------------------------------------------------ 静态安全
    def test_unknown_static_file_404(self) -> None:
        """不存在的静态资源 → 404。"""
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/nope.js")
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
