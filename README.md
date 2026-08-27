# AIDev Lite

一个本地可运行的轻量 Agent 平台：发布带版本的 Agent 配置、发起对话、调用工具、
多轮会话、流式输出、知识库检索与引用。

## 项目目标

完成一个可以发布 Agent、发起对话、调用工具、保存 Session、流式输出、检索知识并
观测执行过程的完整应用。采用**纵向切片**方式开发：先跑通一条从入口到出口的完整调用链，
再逐层替换内部实现，端到端测试始终存在。

目标调用链：

```text
HTTP / CLI
    ↓
ChatService
    ↓
AgentInstanceFactory
    ↓
ResourceManager → AgentConfig
    ↓
ChatCompletionAgent
    ↓
ReAct Agent（LangGraph：Model ⇄ Tool）
    ↓
Checkpoint / RAG / 流式事件
```

## 包结构（平台层 / SDK 层）

项目拆成两个顶层包，依赖方向为 `平台 → SDK`：

- `aidev_lite_sdk/`：SDK 层。协议（models / enums）、LangGraph ReAct 图、模型/工具节点、
  ResourceManager、模型适配器、知识检索、记忆与工具包装、会话与 Checkpoint。
- `aidev_lite_platform/`：平台层。HTTP API + 前端（api/）、ChatService、配置存储
  （内存 / SQLite）、会话持久化、应用装配根（application）。

SDK 不依赖平台；平台通过注入 `LocalPlatformClient` 满足 SDK 的协议（鸭子类型）。

## 能力

- 发布带版本的 Agent 配置，SQLite 持久化，可指定版本运行。
- 真实 LLM 接入（OpenAI 兼容，`.env` 配置），支持工具调用与流式输出。
- 结构化工具 + 工具中间件（超时 / 输出限制 / 计时 / 错误三分类）。
- 多轮会话与 Checkpoint（内存 / SQLite）、记忆（压缩 / 长期记忆）。
- 简化 RAG：文本导入 → 切分 → 检索 → 注入 → 回答带 `[n]` 引用。
- 单文件 Web 前端（聊天、工具卡片、流式、会话管理）。

## 快速开始

```bash
uv sync                             # 安装依赖（Python 3.11）
cp .env.example .env                # 配置模型 API Key（可选）
uv run python -m aidev_lite_platform.api.app
```

打开 http://127.0.0.1:8000/ 使用可视化界面。配置了 API Key 时可选 `llm-agent`（真实
模型）；否则用 `calculator-agent`（内置脚本模型，不联网，演示工具调用）。

## 测试

```bash
uv run python -m unittest discover -s tests
```

**316 个测试全绿**（含端到端、流式、RAG、持久化重启）。

## 技术栈

Python 3.11 · uv · LangGraph · langchain-core · pydantic · httpx · SQLite
