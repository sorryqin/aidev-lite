"""V4.2 可选 Demo：用真实 LLM（OpenAI 兼容接口）跑一次 Agent 对话。

用法：
    export OPENAI_BASE_URL=https://api.openai.com/v1
    export OPENAI_API_KEY=sk-xxx
    export OPENAI_MODEL=gpt-4o-mini
    uv run python scripts/demo_llm.py

create_application 的 decide 参数可直接传适配器：
ModelRegistry.register 用 hasattr(model, "invoke") 识别，不会二次包装。
"""

from aidev_lite_platform.application import create_application
from aidev_lite_sdk.packages.model_management.adapter import OpenAICompatibleAdapter


def main() -> None:
    print("=== AIDev Lite Demo：真实 LLM（OpenAI 兼容） ===")

    adapter = OpenAICompatibleAdapter.from_env()
    app = create_application(decide=adapter, tools={}, model_code="openai")
    app.publish_agent("llm-agent", {"agent_type": "chat", "chat_model": "openai", "max_steps": 3})

    result = app.chat_service.chat(
        agent_code="llm-agent",
        session_code="demo-session",
        user_message="用一句话介绍你自己",
    )
    print(f"[AI]   {result.answer}  (status={result.status})")


if __name__ == "__main__":
    main()
