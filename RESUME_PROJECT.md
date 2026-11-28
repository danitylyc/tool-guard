# ToolGuard｜Agent 工具调用治理与跨生态执行平台

## 项目背景

LLM Agent 的工具调用常出现重复请求、超大输出、暂态失败与不可观测问题。现有 Agent SDK 通常提供 schema、timeout、guardrail、并发调度和 tracing，但缺少通用的工具结果缓存、same-key 并发去重、输出 token 预算和工具级熔断策略。

## 我做了什么

- 将 Python 工具调用中间件扩展为可插拔运行时：统一 `ToolSpec` JSON Schema、`ToolRegistry`、OpenAI Function Tool 与 MCP 描述/调用桥。
- 实现内存 LRU + SQLite 持久化缓存、TTL/LRU、按工具命名空间隔离的缓存 key，以及 same-key single-flight。
- 实现同步/异步执行、重试、限流、熔断、输出预算/截断和结构化 telemetry。
- 为 OpenAI Agents SDK FunctionTool 构建 Native、ToolGuard Lite、ToolGuard Full 的可复现公平基准；保留 SDK 原生严格 schema、timeout、guardrail、并发配置和 tracing。

## 经验证的结果

测试采用本地确定性 FunctionTool、5 次重复运行、无模型 API 调用。

- 对 512 个相同 key 的并发突发请求，Full 将底层真实执行从 512 次降至 1 次（**-99.8%**），总耗时从 371.64 ms 降至 206.41 ms（**-44.5%**）。
- 对 90% 热点的大 JSON 输出，Full 将模型可见输出 token 估算从 22,478,000 降至 1,024,000（**-95.4%**），底层执行从 1,000 次降至 100 次。
- 对可安全重试的 flaky HTTP 工具，Full 将成功率从 66.67% 提升至 **100%**。
- 对 90% 热点的 20 ms HTTP 工具，Full 将真实执行减少 90%，总耗时降低约 **37.4%**。

## 诚实边界

Full 并非适合所有工具：在 100k 全唯一、极快的本地函数上，持久化缓存与治理策略存在明显额外开销。因此默认建议 Lite 观测；只为幂等、可缓存、远程、高输出或高并发重复的工具启用 Full。

详细方法与原始数据：`bench_openai_functiontool.py`、`benchmark_framework.py`、`bench_out/openai_functiontool_benchmark.json`。
