"""轻量 HTTP Chat 接口。

V1 用 Python 标准库 http.server 实现，先不引入 Web 框架。
职责对应真实项目里 参考平台 的 Chat Service：HTTP 请求 → ChatService → JSON 响应。
"""

import mimetypes
import urllib.parse
from pathlib import Path
from typing import Optional
import os
import json
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from aidev_lite_sdk.packages.model_management.adapter import OpenAICompatibleAdapter
from aidev_lite_sdk.enums import AgentBuildType
from aidev_lite_sdk.models import Decision, ExecuteKwargs

from aidev_lite_platform.application import create_application
from langchain_core.messages import ToolMessage
from aidev_lite_sdk.packages.knowledge.store import build_knowledge_base_from_directory

DEMO_DATA_DIR = Path(__file__).parent.parent / "data"

STATIC_DIR = Path(__file__).parent / "static"

def calculator(expression: str) -> str:
    result = str(eval(expression, {"__builtins__": {}}, {}))
    return result


def scripted_decide(messages) -> Decision:
    """Scripted Model：第一条是用户消息 → 调 calculator；拿到 ToolMessage → 出答案。"""
    if not isinstance(messages[-1], ToolMessage):
        expr = messages[-1].content.replace("计算", "").strip()
        return Decision(kind="tool", tool_name="calculator", tool_input=expr)
    return Decision(kind="final", answer=f"答案是 {messages[-1].content}")

def _load_dotenv(path: str = ".env") -> None:
    """把 .env 里的 KEY=VALUE 载入进程环境变量（已有值不覆盖）。

    为什么写这个函数：from_env() 用 os.getenv 读进程环境变量，但 .env
    只是磁盘文本，程序不会自动读——所以此前要手动 export。这一步让
    配置写进 .env 即生效。手写解析延续项目零第三方依赖（不引入 python-dotenv）。
    """
    env_file = Path(path)
    if not env_file.is_file() and path == ".env":
        env_file = Path(".env.example")   # 兼容：key 直接写在 .env.example
    if not env_file.is_file():
        return                             # 没有文件就跳过，不报错
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue                        # 空行 / 注释
        if line.startswith("export "):
            line = line[7:].strip()         # 兼容 export KEY=VALUE 写法
        if "=" not in line:
            continue                        # 非赋值行跳过
        key, _, value = line.partition("=") # 只按第一个 = 切，值里再有 = 不影响
        key = key.strip()
        value = value.strip().strip("'\"")  # 去掉值两端的可选引号
        if key and key not in os.environ:   # 已有环境变量优先，不覆盖
            os.environ[key] = value


def encode_sse(event: dict) -> str:
    """事件 dict → 一行 SSE 帧（data: <json>\n\n）。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def write_sse_stream(wfile, events) -> None:
    """逐事件写 SSE；客户端断开（BrokenPipe/ConnectionReset）时静默停止。"""
    try:
        for event in events:
            wfile.write(encode_sse(event).encode("utf-8"))
            wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        pass


def build_demo_application(db_path: Optional[str] = None):
    """创建并装配演示应用（Calculator Agent）。
    """
    kb = build_knowledge_base_from_directory(DEMO_DATA_DIR, name="kb-demo")
    app = create_application(
        decide=scripted_decide,
        tools={"calculator": calculator},
        db_path=db_path,
        knowledge_bases={"kb-demo": kb},
    )
    app.publish_agent(
        "calculator-agent",
        {
            "agent_type": "chat",
            "chat_model": "scripted",
            "tool_codes": ["calculator"],
            "max_steps": 5,
        },
    )

    # 真实 LLM agent（DeepSeek / OpenAI 兼容）：env 未配置时跳过，界面仍可用计算器
    llm_adapter = OpenAICompatibleAdapter.from_env()
    if llm_adapter.model_name and llm_adapter.api_key:
        app.resource_manager.register_model("deepseek", llm_adapter)
        app.publish_agent("llm-agent", {
            "agent_type": "chat",
            "chat_model": "deepseek",
            "tool_codes": ["calculator"],
            "role_prompts": ["你是一个 AIDev Lite 助手，需要计算时调用 calculator 工具"],
            "temperature": 0.3,
            "max_steps": 3,
            "knowledgebase_ids": ["kb-demo"],
            "knowledge_query_options": {"top_k": 3},
        })
        print("[提示] 已注册 llm-agent（DeepSeek），界面可选")
    else:
        print("[跳过] 未配置 OPENAI_* 环境变量，不注册 llm-agent")

    return app


def make_handler(app):
    """闭包注入 app：每个 handler 直接捕获外层 app，不依赖全局状态。"""

    class ChatRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urllib.parse.urlsplit(self.path).path
            if path == "/":
                self._serve_static("index.html")
            elif path == "/api/agents":
                self._handle_list_agents()
            elif path == "/api/sessions":
                self._handle_list_sessions()
            elif path.startswith("/api/sessions/") and path.endswith("/messages"):
                code = path[len("/api/sessions/"):-len("/messages")]
                self._handle_list_messages(code)
            else:
                # 其余按静态资源尝试（不存在 → 404）
                self._serve_static(path.lstrip("/"))

        def _serve_static(self, rel_path: str) -> None:
            """返回 static/ 下的静态文件，防目录穿越。"""
            base = STATIC_DIR.resolve()
            target = (base / rel_path).resolve()
            if not target.is_relative_to(base):  # resolve() 折叠 ..，越界即拒绝
                self._send_json(403, {"error": "forbidden"})
                return
            if not target.is_file():
                self._send_json(404, {"error": "not found"})
                return
            body = target.read_bytes()
            ctype, _ = mimetypes.guess_type(str(target))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle_list_agents(self) -> None:
            from dataclasses import asdict  # noqa: F401  本方法未用 asdict，占位避免误删
            agents = []
            for agent_code in app.resource_manager.list_agents():
                try:
                    config = app.resource_manager.get_agent_config(agent_code)
                except Exception:
                    continue  # 单条配置解析失败跳过，不拖垮整个列表
                agents.append({
                    "agent_code": agent_code,
                    "agent_name": getattr(config, "agent_name", agent_code),
                    "chat_model": config.chat_model,
                    "tool_codes": config.tool_codes,
                    "max_steps": config.max_steps,
                })
            self._send_json(200, {"agents": agents})

        def _handle_list_sessions(self) -> None:
            from dataclasses import asdict
            if app.session_store is None:
                self._send_json(200, {"sessions": []})
                return
            sessions = [asdict(s) for s in app.session_store.list_sessions()]
            self._send_json(200, {"sessions": sessions})

        def _handle_list_messages(self, session_code: str) -> None:
            from dataclasses import asdict
            if app.session_store is None:
                self._send_json(200, {"messages": []})
                return
            messages = [asdict(m) for m in app.session_store.list_messages(session_code)]
            self._send_json(200, {"messages": messages})

        
        def do_POST(self):
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/chat":
                self._handle_chat()
            elif path == "/api/chat/completions":
                self._handle_completions()
            elif path == "/api/sessions":
                self._handle_create_session()
            else:
                self._send_json(404, {"error": "not found"})


        def _handle_chat(self) -> None:
            try:
                body = self._read_json()
            except Exception:
                self._send_json(400, {"error": "invalid JSON body"})
                return

            agent_code = body.get("agent_code")
            session_code = body.get("session_code") or "session-001"
            user_message = body.get("user_message")
            version = body.get("version")
            if version is not None:
                version = int(version)

            if not agent_code or not user_message:
                self._send_json(
                    400,
                    {"error": "agent_code and user_message are required"},
                )
                return

            result = app.chat_service.chat(
                agent_code=agent_code,
                session_code=session_code,
                user_message=user_message,
                version=version,
            )
            self._send_json(200, {
                "session_code": result.session_code,
                "agent_code": result.agent_code,
                "answer": result.answer,
                "status": result.status,
                "stop_reason": result.stop_reason,
            })

        def _handle_create_session(self) -> None:
            from dataclasses import asdict
            if app.session_store is None:
                self._send_json(400, {"error": "no session store"})
                return
            try:
                body = self._read_json()
            except Exception:
                self._send_json(400, {"error": "invalid JSON body"})
                return
            session_code = body.get("session_code") or uuid.uuid4().hex[:12]
            record = app.session_store.get_or_create_session(
                session_code,
                session_name=body.get("session_name", ""),
                agent_code=body.get("agent_code", ""),
            )
            self._send_json(200, asdict(record))


        def _handle_completions(self) -> None:
            try:
                body = self._read_json()
            except Exception:
                self._send_json(400, {"error": "invalid JSON body"})
                return

            agent_code = body.get("agent_code")
            session_code = body.get("session_code") or "session-001"
            user_message = body.get("user_message")
            version = body.get("version")
            if version is not None:
                version = int(version)

            stream = bool(body.get("stream", False))
            if not agent_code or not user_message:
                self._send_json(
                    400,
                    {"error": "agent_code and user_message are required"},
                )
                return

            agent = app.factory.build_agent(
                agent_code=agent_code,
                build_type=AgentBuildType.SESSION,
                session_code=session_code,
                resource_manager=app.resource_manager,
                checkpointer=app.checkpoint_store,
                version=version,
            )
            model_name = (
                app.resource_manager.get_agent_config(agent_code).chat_model or "scripted"
            )

            if not stream:
                result = agent.execute(
                    ExecuteKwargs(session_code=session_code, user_message=user_message)
                )
                answer = result["messages"][-1].content if result.get("messages") else ""
                app.chat_service.record_turn(
                    agent_code, session_code, user_message, answer or None
                )
                self._send_json(200, {
                    "choices": [{"delta": {"role": "assistant", "content": answer}}],
                    "model": model_name,
                    "id": uuid.uuid4().hex,
                    "session_code": session_code,
                    "agent_code": agent_code,
                })
                return

            # 流式：text/event-stream，逐事件写 SSE
            events = agent.execute(
                ExecuteKwargs(
                    session_code=session_code, user_message=user_message, stream=True
                )
            )
            # 捕获 run_finished 的 answer：SSE 写完再落库，前端刷新才能重载历史
            answer_holder: list = []

            def _events():
                for event in events:
                    if event.get("type") == "run_finished":
                        answer_holder.append(event.get("answer"))
                    yield event

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            write_sse_stream(self.wfile, _events())
            # 客户端中途断开 → answer_holder 空 → 不落半成品
            app.chat_service.record_turn(
                agent_code,
                session_code,
                user_message,
                answer_holder[0] if answer_holder else None,
            )


        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) or b"{}"
            return json.loads(raw)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            print(f"[http] {self.client_address[0]} - {fmt % args}")

    return ChatRequestHandler


def create_server(app, host="127.0.0.1", port=8000) -> HTTPServer:
    """把 app 注入 handler 并返回 HTTP server。"""
    return HTTPServer((host, port), make_handler(app))


def main() -> None:
    print("=== AIDev Lite HTTP API ===")
    _load_dotenv()  # 程序入口加载 .env（测试走 build_demo_application，环境隔离）
    app = build_demo_application(db_path="aidev_lite_demo.db")
    print("打开 http://127.0.0.1:8000/ 使用可视化界面")
    create_server(app).serve_forever()

if __name__ == "__main__":
    main()
