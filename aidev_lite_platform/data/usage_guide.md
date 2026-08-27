# AIDev Lite 使用指南

AIDev Lite 是一个零依赖、可离线测试的 Agent SDK，用于学习 Agent 的协议与运行时。

## 包结构

AIDev Lite 由两个包组成：aidev_lite_sdk 提供协议与运行时，aidev_lite_platform 提供 HTTP 接口与配置存储。

## 功能特性

- 支持角色提示词（role_prompts），在模型调用前注入系统消息设定助手身份。
- 支持工具调用（tool_codes），模型可以按需调用已注册的工具函数。
- 支持知识库检索（knowledgebase_ids），回答问题时优先依据知识库内容。

## 引用规范

配置了知识库的 agent 回答问题时，若使用了某条知识，应在答案中用 [n] 标注引用编号，例如 [1]。

## 运行方式

在项目根目录执行 `uv run python -m aidev_lite_platform.api.app` 启动服务，
打开 http://127.0.0.1:8000/ 使用可视化界面。
