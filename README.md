# ToolGuard — framework-agnostic tool-call governance for LLM agents

> 中文版: [README_zh.md](./README_zh.md)

ToolGuard is a drop-in governance layer and portable invocation runtime for the **tool-call step** of LLM agents.
It solves a real, recurring production problem: tool calls are the main source
of uncontrolled cost and unreliability in agent deployments, and mainstream
agent frameworks ship no built-in control layer.

> This is not a reproduction or a micro-optimization of an existing project.
> It is an original system designed from a concrete problem statement, with a
> deterministic test suite and measured benchmarks.

## Problem statement

Four failure modes observed in real agent tool usage:

| # | failure mode | consequence |
|---|---|---|
| 1 | **Duplicate executions** — the agent re-issues the same call (uncertain retry, plan re-check, redundant re-query) | re-pays compute/API/latency; the repeated result re-enters the model context and inflates token spend |
| 2 | **Oversized outputs** — a tool returns a huge payload (full table, large file, page dump) | the whole result is fed to the model, burning context budget or blowing the window |
| 3 | **No budget awareness** — no notion of "how many tokens did my tool I/O just cost" | one wild call can exhaust the context window mid-task |
| 4 | **No observability** — calls, hits, failures, truncations are not recorded | cost cannot be accounted for; bugs cannot be traced |

## Design: four cooperating layers

```
        agent / caller
             │
   L4 Telemetry ── every decision recorded (JSONL) + summary stats
             │
   L3 Policy   ── rate limiting (sliding window) · retry w/ backoff · circuit breaker
             │
   L2 Budget   ── output token estimation + truncation (head+tail | JSON field keep)
             │
   L1 Cache    ── persistent content-addressed result cache (SQLite, TTL, LRU cap)
             │
        underlying tool callable
```

- **L1 Cache** — key = sha1 of canonical (args, sorted kwargs), volatile args
  excludable; persisted in SQLite so hits survive across sessions/processes;
  TTL + LRU size cap.
- **L2 Budget** — transparent token estimate (`len/4` chars per token, reported
  as an *estimate*); oversized results are truncated (head+tail, or whitelisted
  JSON fields) before reaching the model context.
- **L3 Policy** — sliding-window rate limit (fail fast with a clear signal),
  retry with exponential backoff on retryable errors, circuit breaker so a
  failing tool cannot cascade.
- **L4 Telemetry** — one structured record per call (tool, args hash, cache
  status, status, duration, in/out token estimates, truncated, retries, error);
  written to JSONL and summarized (`summary()`).

Tool semantics are preserved: the guarded callable returns the same result,
same schema. Truncation is the only opt-in behavior change.

## Framework-agnostic + smolagents adapter

```python
from tool_guard import ToolGuard

# any callable (OpenAI tool loop, LangChain, LangGraph, plain function…)
search = ToolGuard(my_db_search, name="search", cache_dir=".cache",
                   max_output_tokens=300, telemetry_path="calls.jsonl")
result = search("SELECT * FROM orders WHERE id=42")
search.telemetry.summary()
```

smolagents tools are wrapped into a **real `smolagents.Tool` subclass** — the
agent sees an identical tool (same name / description / inputs / output_type):

```python
from tool_guard import wrap_smol_tool
from smolagents import CodeAgent, Model

agent = CodeAgent(tools=[wrap_smol_tool(my_tool, cache_dir=".cache")], model=model, max_steps=10)
```

## Harness platform: one contract, replaceable ecosystems

`0.2.0` promotes ToolGuard from a callable wrapper into the tool-call plane of
an agent harness. `ToolSpec` is the single object-JSON-Schema contract. A
`ToolRegistry` owns implementations and can expose the same catalog to an
OpenAI-compatible planner or an MCP host, with no vendor SDK dependency.

```python
from tool_guard import ToolRegistry, ToolSpec

registry = ToolRegistry()
registry.register(
    ToolSpec("weather", "Current weather", {
        "type": "object", "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }),
    lambda city: {"city": city, "celsius": 23},
    cache_dir=".toolguard_cache", max_output_tokens=200,
)
openai_tools = registry.list_openai_tools()
mcp_tools = registry.list_mcp_tools()
registry.invoke_openai({"function": {"name": "weather", "arguments": '{"city":"Shanghai"}'}})
registry.invoke_mcp("weather", {"city": "Shanghai"})
```

The runtime supports sync and coroutine implementations (`ToolGuard` and
`AsyncToolGuard`). Equal concurrent calls are single-flight coalesced, while
different keys execute concurrently by default. A memory LRU fronts SQLite and
persistent cache keys are namespaced by tool name; `serialize_calls=True` is
available for non-thread-safe integrations.

## Measured results (all numbers measured on this machine, no LLM involved)

### Fair OpenAI Agents SDK `FunctionTool` comparison

`bench_openai_functiontool.py` is the reproducible integration benchmark. It
does not call a model API: FunctionTool calls are dispatched through the SDK's
`execute_function_tool_calls` path against deterministic Python tools and a
loopback-only HTTP fixture. It compares complementary configurations, not
competing products:

| arm | configuration |
|---|---|
| Native | Agents SDK strict schema, 750 ms async timeout, allow-only SDK tool input/output guardrails, and `max_function_tool_concurrency=64` |
| Native + ToolGuard Lite | exactly the Native SDK configuration plus ToolGuard telemetry; cache, single-flight, output budget, retry and circuit breaker are disabled |
| Native + ToolGuard Full | exactly the Native SDK configuration plus cache, single-flight, a 1,024-token output budget, one retry and circuit breaker |

The main matrix has five isolated repetitions per arm and covers: 100,000
all-unique local function calls, 20 ms and 200 ms local HTTP at requested
0/50/90% hot-cache replays, large JSON, flaky local HTTP, and a 512-request
same-key burst. Replays are fixed-seed Zipf(1.07) hot keys plus unique long
tail keys, so cache targets are explicit. Each trial has a fresh cache; warmup
is excluded; GC runs before measurement. JSON reports median and min/max,
p50/p95/p99, throughput, actual tool executions, success, output tokens,
CPU/RSS, and guardrail counts. It uses `tiktoken` when available and otherwise
labels UTF-8/4 as an estimate.

```powershell
.\.venv-harness-bench\Scripts\python.exe bench_openai_functiontool.py
# small smoke test; never use its artifact for claims
.\.venv-harness-bench\Scripts\python.exe bench_openai_functiontool.py --quick
# separate tracing-on audit (in-memory no-op exporter; still no network/API)
.\.venv-harness-bench\Scripts\python.exe bench_openai_functiontool.py --quick --trace-audit --output bench_out/openai_functiontool_trace_audit.json
```

Artifact: `bench_out/openai_functiontool_benchmark.json`. By default tracing
is off to isolate tool-plane cost. The optional tracing audit changes only the
tracing switch and uses the same SDK/tool configuration with an in-memory
no-op processor; it is reported separately, never blended into the headline.
The large JSON output budget deliberately changes the model-visible result,
whereas cache/retry only apply when their deterministic safety assumptions
hold. Results are local-host measurements, not a claim about remote APIs or an
end-to-end model run.

The checked-in artifact was produced by the five-repetition tracing-off matrix
on this Windows host (Agents SDK 0.26.0). Its median highlights are deliberately
reported as local measurements: the all-unique 100k FunctionTool path took
43.48 s Native, 50.97 s Lite, and 122.08 s Full (no cache reuse); at 90% hot
replay on 200 ms loopback HTTP, Full reduced real executions 360 -> 36; the
large-JSON case reduced model-visible estimated tokens 22,478,000 ->
1,024,000; flaky HTTP improved task success 66.67% -> 100% after 300 retry
attempts; and the 512 same-key burst reduced executions 512 -> 1. See the JSON
for every repetition, ranges and percentiles.

### Unit tests — `py -3.11 -m pytest -q`

**24 passed, 1 skipped** covering: cache hit/miss, kwargs-order invariance,
volatile-arg ignoring, TTL expiry, cross-instance persistence, LRU eviction,
head+tail truncation, JSON-field truncation, rate limiting, retry recovery,
non-retryable error propagation, circuit breaker open, telemetry records +
JSONL, smolagents adapter schema preservation.

### Large benchmark — `py -3.11 bench_harness.py` (deterministic, 100,000 calls)

Measured on this Windows host with Python 3.11.9. The corpus is **10,000
distinct arguments repeated 10 times**, and every uncached result is a
2,048-character structured payload. This is a reproducible runtime benchmark,
not a claim about a remote tool's end-to-end latency.

| metric | baseline | ToolGuard | change |
|---|---:|---:|---:|
| requested calls | 100,000 | 100,000 | — |
| underlying executions | 100,000 | 10,000 | **−90.00%** |
| model-visible output tokens (estimated) | 52,300,000 | 10,000,000 | **−80.88%** |
| ToolGuard wall time | — | 7,339.65 ms | 73.10 µs/call over a 29.32 ms raw in-process loop |
| guard latency p50 / p95 | — | 0.0086 / 0.5267 ms | hot in-memory cache |
| same-key concurrent burst | 1,024 requests | 1 underlying execution | **99.90% effective deduplication** |

Artifact: `bench_out/harness_benchmark.json`. The raw baseline is CPU-only;
add the latency/cost of your real API or database to estimate production
savings.

### Legacy focused benchmark — `py -3.11 bench_tool_guard.py`

| scenario | naive | guarded | effect |
|---|---|---|---|
| S1 same query ×3 | 3 tool executions, ~3036 out-tokens (3 calls) | **1 execution**, 2 cache hits, 324 out-tokens | −66% executions, −89% context tokens |
| S2 100,007-char output | ~25,001 tokens est. into context | **832 chars / ~208 tokens est** (truncated) | **−99.2% output tokens** |
| S3 flaky tool (2× `ConnectionError` then success) | crash | **recovered after 2 retries**, status ok | reliability |

### End-to-end demo — `python demo_smol_agent.py` (real smolagents `CodeAgent`, scripted model)

Trajectory replays the classic "uncertain retry": the agent calls the same
expensive tool twice. Guarded arm: **2 → 1 tool executions (cache hit), wall
0.428 s → 0.232 s, identical output**.

Raw artifacts: `bench_out/bench_results.json`, `bench_out/bench_telemetry.jsonl`,
`bench_out/harness_benchmark.json`.

## Honest limitations

- **Token estimate is a heuristic** (`len/4`), not a real tokenizer; reported as
  an estimate. Real tokenizers vary by model.
- **No real-LLM end-to-end run** in this repo (no API key used): the agent demo
  uses a scripted model for determinism. The governance layer itself is fully
  validated deterministically.
- **Truncation is opt-in**; with `max_output_tokens=None` the guarded callable
  is behavior-identical to the raw tool.
- Cache correctness assumes the tool is **deterministic for equal canonical
  args**; stateful or time-dependent tools should use `ignore_args` (e.g.
  timestamps) or disable caching.

## Layout

```
tool_guard.py        # portable contract, runtime, registry and adapters
test_tool_guard.py   # original governance tests (pytest)
test_platform.py     # OpenAI/MCP bridge and sync/async concurrency tests
bench_tool_guard.py  # 3-scenario measured benchmark (no LLM)
bench_harness.py     # 100,000-call cross-ecosystem runtime benchmark
demo_smol_agent.py   # smolagents CodeAgent end-to-end demo (scripted model)
bench_out/           # measured artifacts (results.json + telemetry.jsonl)
```

MIT license.
