# ToolGuard — LLM Agent 工具调用治理中间件（框架无关）

> English version: [README.md](./README.md)

ToolGuard 是为 LLM Agent 的**工具调用步骤**提供的即插即用治理层。它解决一个真实且反复出现的问题：在 agent 部署中，工具调用是失控成本与不可靠性的主要来源，而主流 agent 框架都没有内置治理层。

当前版本还提供面向 harness 的可替换工具调用平台：`ToolSpec` 是统一的
JSON Schema 合约，`ToolRegistry` 能对同一组实现导出 OpenAI Function Tool
与 MCP Tool 描述并分发两种调用格式；同步和异步工具都可注册。

> 本项目不是对现有项目的复现或微优化。它是一个**从具体问题出发的原创系统**，带有确定性测试套件与实测基准。

## 问题陈述

真实 agent 工具使用中观察到的四种失效模式：

| # | 失效模式 | 后果 |
|---|---|---|
| 1 | **重复执行** — agent 反复发出同一调用（不确定重试、计划复查、冗余再查） | 重复付出计算/API/延迟；重复结果再次进入模型上下文，token 成本上升 |
| 2 | **输出膨胀** — 工具返回超大负载（整表、大文件、整页抓取） | 全部结果被喂给模型，烧掉上下文预算或撑爆窗口 |
| 3 | **无预算意识** — 系统不知道"本次工具 I/O 花了多少 token" | 一次失控调用即可在任务中途耗尽上下文窗口 |
| 4 | **无观测** — 调用、命中、失败、截断均无记录 | 成本无法核算，故障无法追溯 |

## 设计：四层协作架构

```
        agent / 调用方
             │
   L4 观测   每次决策均记录（JSONL）+ 汇总统计
             │
   L3 策略   限流（滑动窗口）· 退避重试 · 熔断器
             │
   L2 预算   输出 token 估算 + 截断（头尾保留 | JSON 字段白名单）
             │
   L1 缓存   持久化内容寻址结果缓存（SQLite，TTL，LRU 上限）
             │
        底层工具 callable
```

- **L1 缓存** — key = 规范化 (args, 排序 kwargs) 的 sha1；易变参数可排除；SQLite 持久化使命中可跨会话/跨进程；TTL 过期 + LRU 容量上限。
- **L2 预算** — 透明 token 估算（每 4 字符 ≈ 1 token，标注为*估算*）；超长结果在进入模型上下文前被截断（头尾保留，或白名单 JSON 字段）。
- **L3 策略** — 滑动窗口限流（快速失败并给出明确信号）；对可重试错误指数退避重试；熔断器防止坏工具级联拖垮链路。
- **L4 观测** — 每次调用一条结构化记录（工具、参数哈希、缓存状态、状态、耗时、输入/输出 token 估算、是否截断、重试次数、错误）；写入 JSONL 并可 `summary()` 汇总。

工具语义保持不变：被治理的 callable 返回相同结果、相同 schema。截断是唯一可选的显式行为变更。

## 框架无关 + smolagents 适配器

```python
from tool_guard import ToolGuard

# 任意 callable（OpenAI tool loop、LangChain、LangGraph、普通函数……）
search = ToolGuard(my_db_search, name="search", cache_dir=".cache",
                   max_output_tokens=300, telemetry_path="calls.jsonl")
result = search("SELECT * FROM orders WHERE id=42")
search.telemetry.summary()
```

smolagents 工具被包装成**真正的 `smolagents.Tool` 子类**——agent 看到的仍是同一个工具（name / description / inputs / output_type 完全一致）：

```python
from tool_guard import wrap_smol_tool
from smolagents import CodeAgent, Model

agent = CodeAgent(tools=[wrap_smol_tool(my_tool, cache_dir=".cache")], model=model, max_steps=10)
```

### Harness 注册中心与跨生态调用

```python
from tool_guard import ToolRegistry, ToolSpec

registry = ToolRegistry()
registry.register(
    ToolSpec("weather", "查询天气", {"type": "object", "properties": {
        "city": {"type": "string"}}, "required": ["city"]}),
    lambda city: {"city": city, "celsius": 23},
    cache_dir=".toolguard_cache", max_output_tokens=200,
)
openai_tools = registry.list_openai_tools()  # OpenAI function-tool 格式
mcp_tools = registry.list_mcp_tools()        # MCP list_tools 格式
result = registry.invoke_openai({"function": {"name": "weather", "arguments": '{"city":"Shanghai"}'}})
```

相同 key 的并发调用会 single-flight 合并，不同 key 默认并行；内存 LRU
位于 SQLite 前面，持久化 key 按工具名隔离以避免跨工具误命中。协程工具可由
`AsyncToolGuard` 注册；非线程安全集成可显式设置 `serialize_calls=True`。

## 实测结果（全部在本机测得，不涉及 LLM）

### 公平的 OpenAI Agents SDK `FunctionTool` 对照

`bench_openai_functiontool.py` 是可复现实验入口。它通过 SDK 的
`execute_function_tool_calls` 执行 FunctionTool，只使用确定性 Python 工具和
仅绑定 loopback 的本地 HTTP fixture，**不调用模型 API**。三组不是竞品关系，
而是在相同 SDK 原生能力基础上考察 ToolGuard 的增量：

| 组别 | 配置 |
|---|---|
| Native | SDK 严格 schema、750 ms 异步 timeout、SDK 工具输入/输出 allow-only guardrail、`max_function_tool_concurrency=64` |
| Native + ToolGuard Lite | 完整保留 Native 配置，只增加 ToolGuard telemetry；禁用缓存、single-flight、输出预算、重试、熔断 |
| Native + ToolGuard Full | 完整保留 Native 配置，并开启缓存、single-flight、1,024-token 输出预算、一次重试和熔断 |

主矩阵每组独立运行五次，覆盖：10 万次全唯一的本地函数、20 ms/200 ms 本地
HTTP（请求的缓存命中率为 0/50/90%）、大 JSON、flaky 本地 HTTP，以及 512 次
同 key 并发突发。参数重放为固定随机种子的 Zipf(1.07) 热点与唯一长尾组合，
因此命中率目标可解释；每次测量使用独立缓存，预热不计入，测量前执行 GC。
JSON 产物包含中位数与最小/最大范围、p50/p95/p99、吞吐、真实工具执行数、
成功率、输出 token、CPU/RSS 和 guardrail 调用次数；若没有 `tiktoken` 会明确
标记 UTF-8/4 token 估算。

```powershell
.\.venv-harness-bench\Scripts\python.exe bench_openai_functiontool.py
# 仅用于冒烟验证，不能用于对外结论
.\.venv-harness-bench\Scripts\python.exe bench_openai_functiontool.py --quick
# 独立的 tracing-on 审计（内存 no-op exporter，仍无网络/API）
.\.venv-harness-bench\Scripts\python.exe bench_openai_functiontool.py --quick --trace-audit --output bench_out/openai_functiontool_trace_audit.json
```

产物为 `bench_out/openai_functiontool_benchmark.json`。默认关闭 tracing 以隔离
工具调用平面开销；可选 tracing 审计只改变 tracing 开关，并使用相同 SDK/工具
配置和内存 no-op processor，结果单列且绝不混入主结论。大 JSON 的输出预算会
有意改变模型可见结果；缓存与重试仅适用于其确定性安全前提成立的工具。所有数值
只代表本机，不代表远端 API 或含模型的端到端任务。

仓库中的 JSON 由本 Windows 主机上 Agents SDK 0.26.0 的五次、tracing-off
主矩阵生成。中位数仅作为本地测量参考：100k 全唯一 FunctionTool 路径中
Native / Lite / Full 分别为 43.48 s / 50.97 s / 122.08 s（没有可复用缓存）；
200 ms loopback HTTP 的 90% 热点重放中 Full 将真实执行从 360 降到 36；大 JSON
将模型可见 token 估算从 22,478,000 降至 1,024,000；flaky HTTP 经过 300 次重试将
任务成功率从 66.67% 提升至 100%；512 次同 key 突发将执行从 512 降至 1。各轮数据、
范围和百分位请以 JSON 为准。

### 单元测试 — `py -3.11 -m pytest -q`

**24 项通过、1 项因未安装可选 smolagents 而跳过**，并增加 OpenAI/MCP
合约往返、注册中心分发、缓存命名空间、同步并发合并、不同 key 并行、异步
single-flight 与异步重试的覆盖。

### 大样本性能测试 — `py -3.11 bench_harness.py`

本机 Python 3.11.9 的确定性样本集为 **100,000 次调用**（10,000 个不同
参数各重复 10 次）；每个未截断结果是 2,048 字符结构化负载。它衡量本地
运行时，不把结果表述为远端 API 的端到端延迟。

| 指标 | 裸调用 | ToolGuard | 变化 |
|---|---:|---:|---:|
| 底层工具执行 | 100,000 | 10,000 | **−90.00%** |
| 模型可见输出 token（估算） | 52,300,000 | 10,000,000 | **−80.88%** |
| ToolGuard 总耗时 | — | 7,339.65 ms | 对 29.32 ms 裸 in-process 循环增量 73.10 µs/调用 |
| guard 延迟 p50 / p95 | — | 0.0086 / 0.5267 ms | 热内存缓存 |
| 1,024 个同 key 并发请求 | 1,024 请求 | 1 次底层执行 | **99.90% 有效去重** |

机器可读结果：`bench_out/harness_benchmark.json`。

### Benchmark — `python bench_tool_guard.py`（确定性场景）

| 场景 | 裸工具 | ToolGuard | 效果 |
|---|---|---|---|
| S1 同一查询 ×3 | 3 次工具执行，约 3036 输出 token（3 次调用） | **1 次执行**，2 次缓存命中，324 输出 token | 执行 −66%，上下文 token −89% |
| S2 100,007 字符输出 | 约 25,001 token 估算进入上下文 | **832 字符 / 约 208 token 估算**（截断） | 输出 token **−99.2%** |
| S3 flaky 工具（2 次 `ConnectionError` 后成功） | 直接崩溃 | **2 次重试后恢复**，status ok | 可靠性 |

### 端到端 demo — `python demo_smol_agent.py`（真实 smolagents `CodeAgent`，脚本模型）

轨迹复现经典"不确定重试"模式：agent 两次调用同一个昂贵工具。治理后：**2 → 1 次工具执行（缓存命中），耗时 0.428s → 0.232s，输出一致**。

原始产物：`bench_out/bench_results.json`、`bench_out/bench_telemetry.jsonl`。

## 诚实的局限

- **token 估算是启发式**（`len/4`），不是真实 tokenizer；以"估算"名义报告。真实 tokenizer 因模型而异。
- **本仓库未做真实 LLM 端到端运行**（未使用 API key）：agent demo 使用脚本模型保证确定性。治理层本身已完全确定性验证。
- **截断是显式 opt-in**；`max_output_tokens=None` 时被治理的 callable 与裸工具行为完全一致。
- 缓存正确性假设工具对相同规范化参数是**确定性的**；有状态或依赖时间的工具应使用 `ignore_args`（如时间戳）或关闭缓存。

## 文件结构

```
tool_guard.py        # 库本体：L1–L4 各层、wrap_callable、wrap_smol_tool
test_tool_guard.py   # 原始治理层测试（pytest）
test_platform.py     # OpenAI/MCP、同步/异步并发测试
bench_tool_guard.py  # 三场景实测 benchmark（无需 LLM）
bench_harness.py     # 100,000 调用跨生态运行时基准
demo_smol_agent.py   # smolagents CodeAgent 端到端 demo（脚本模型）
bench_out/           # 实测产物（results.json + telemetry.jsonl）
```

MIT License。
