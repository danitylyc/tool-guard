"""Fair OpenAI Agents SDK FunctionTool benchmark; entirely local and deterministic.

Usage (the pinned SDK environment is required):
    .venv-harness-bench\\Scripts\\python.exe bench_openai_functiontool.py
    .venv-harness-bench\\Scripts\\python.exe bench_openai_functiontool.py --quick

This invokes the SDK's batch executor, rather than calling a decorated Python
function directly, so strict schema validation, SDK timeouts, tool guardrails,
and ToolExecutionConfig.max_function_tool_concurrency are all on the path.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from agents import Agent, RunConfig, ToolGuardrailFunctionOutput, ToolInputGuardrail, ToolOutputGuardrail, function_tool, trace
from agents.lifecycle import RunHooks
from agents.run_config import ToolExecutionConfig
from agents.run_context import RunContextWrapper
from agents.run_internal.tool_execution import ToolRunFunction, bind_public_agent, execute_function_tool_calls
from agents.tracing import TracingProcessor, set_trace_processors
from openai.types.responses import ResponseFunctionToolCall

from benchmark_framework import SEED, TrialSpec, as_text, clean_before_trial, environment, process_rss_bytes, summarize_trials, token_counter, write_json, zipf_replay
from tool_guard import AsyncToolGuard, CallPolicy, Telemetry

ROOT, OUT = Path(__file__).parent, Path(__file__).parent / "bench_out"
CONCURRENCY, REPEAT = 64, 5


class CountingTraceProcessor(TracingProcessor):
    """In-memory no-op exporter: tracing work is enabled without any network I/O."""
    def __init__(self) -> None: self.events: Counter[str] = Counter()
    def on_trace_start(self, trace: Any) -> None: self.events["trace_start"] += 1
    def on_trace_end(self, trace: Any) -> None: self.events["trace_end"] += 1
    def on_span_start(self, span: Any) -> None: self.events["span_start"] += 1
    def on_span_end(self, span: Any) -> None: self.events["span_end"] += 1
    def force_flush(self) -> None: pass
    def shutdown(self) -> None: pass


class LocalHTTP:
    """A loopback-only HTTP/1.1 fixture. It never connects to the internet."""
    def __init__(self) -> None:
        self.executions = 0
        self.attempts: Counter[int] = Counter()
        self._server: asyncio.base_events.Server | None = None
        self.port = 0

    async def __aenter__(self) -> "LocalHTTP":
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: Any) -> None:
        assert self._server is not None
        self._server.close(); await self._server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            path = line.decode("ascii", "ignore").split(" ")[1]
            while await reader.readline() not in (b"\r\n", b"\n", b""): pass
            _, delay_s, key_s, flaky_s = path.strip("/").split("/")
            key, flaky = int(key_s), bool(int(flaky_s))
            self.executions += 1; self.attempts[key] += 1
            await asyncio.sleep(float(delay_s))
            if flaky and key % 3 == 0 and self.attempts[key] == 1:
                status, body = "503 Service Unavailable", b'{"error":"temporary"}'
            else:
                status, body = "200 OK", json.dumps({"id": key, "source": "loopback"}).encode()
            writer.write(f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
            await writer.drain()
        finally:
            writer.close(); await writer.wait_closed()

    async def get(self, key: int, delay_s: float, flaky: bool = False) -> dict[str, Any]:
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(f"GET /tool/{delay_s}/{key}/{int(flaky)} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
        await writer.drain()
        status = (await reader.readline()).decode()
        while await reader.readline() not in (b"\r\n", b"\n", b""): pass
        body = await reader.read()
        writer.close(); await writer.wait_closed()
        if " 200 " not in status: raise ConnectionError(body.decode())
        return json.loads(body)


SCENARIOS: dict[str, dict[str, Any]] = {
    "unique_local_function_100k": {"requests": 100_000, "kind": "local", "hit": 0.0},
    "loopback_http_20ms": {"requests": 900, "kind": "http", "delay": .020, "hits": (0.0, .5, .9)},
    "loopback_http_200ms": {"requests": 360, "kind": "http", "delay": .200, "hits": (0.0, .5, .9)},
    "large_json_output": {"requests": 1_000, "kind": "large", "hit": .9},
    "flaky_loopback_http": {"requests": 900, "kind": "flaky", "delay": .020, "hit": 0.0},
    "same_key_concurrent_burst": {"requests": 512, "kind": "burst", "hit": 0.0},
}


def scenario_variants(quick: bool) -> list[tuple[str, dict[str, Any], float]]:
    variants = []
    for name, config in SCENARIOS.items():
        hit_targets = config["hits"] if "hits" in config else (config["hit"],)
        for hit in hit_targets:
            copy = dict(config)
            if quick: copy["requests"] = min(copy["requests"], 128)
            variants.append((name, copy, hit))
    return variants


def build_tool(mode: str, base: Callable[[int], Any], cache_dir: Path, timings: list[float], guardrail_runs: Counter[str]):
    if mode == "native": callable_ = base; guard = None
    elif mode == "lite":
        guard = AsyncToolGuard(base, name="benchmark_tool", cache_enabled=False, cache_dir=None,
                               singleflight_enabled=False, policy=CallPolicy(circuit_max_failures=None))
        callable_ = guard
    elif mode == "full":
        guard = AsyncToolGuard(base, name="benchmark_tool", cache_dir=str(cache_dir), memory_cache_entries=1024,
                               max_output_tokens=1024, policy=CallPolicy(max_retries=1, backoff_base=.001, circuit_max_failures=3))
        callable_ = guard
    else: raise ValueError(mode)

    async def invoke(key: int) -> Any:
        started = time.perf_counter()
        try: return await callable_(key)
        finally: timings.append((time.perf_counter() - started) * 1000)

    def input_guardrail(data: Any) -> ToolGuardrailFunctionOutput:
        guardrail_runs["input"] += 1
        return ToolGuardrailFunctionOutput.allow()

    def output_guardrail(data: Any) -> ToolGuardrailFunctionOutput:
        guardrail_runs["output"] += 1
        return ToolGuardrailFunctionOutput.allow()

    tool = function_tool(invoke, name_override="benchmark_tool", strict_mode=True, timeout=.75,
                         tool_input_guardrails=[ToolInputGuardrail(input_guardrail, "allow_input")],
                         tool_output_guardrails=[ToolOutputGuardrail(output_guardrail, "allow_output")])
    return tool, guard


async def run_trial(name: str, config: dict[str, Any], hit_target: float, mode: str, repetition: int, tracing_on: bool) -> dict[str, Any]:
    clean_before_trial()
    requests = config["requests"]
    spec = TrialSpec(name + f"_hit{int(hit_target * 100)}", mode, repetition, requests, SEED + repetition)
    cache_dir = OUT / "functiontool_cache" / spec.cache_namespace
    shutil.rmtree(cache_dir, ignore_errors=True)
    timings: list[float] = []; guardrail_runs: Counter[str] = Counter(); service_calls = [0]
    async with LocalHTTP() as server:
        async def base(key: int) -> Any:
            service_calls[0] += 1
            if config["kind"] == "local": return {"id": key, "value": key * 7}
            if config["kind"] == "large": return {"id": key, "records": [{"n": item, "text": "x" * 160} for item in range(500)]}
            if config["kind"] == "burst": await asyncio.sleep(.010); return {"id": key, "burst": True}
            return await server.get(key, config["delay"], config["kind"] == "flaky")

        tool, guard = build_tool(mode, base, cache_dir, timings, guardrail_runs)
        if config["kind"] == "burst": replay = [0] * requests
        elif name == "unique_local_function_100k": replay = list(range(requests))
        else: replay = zipf_replay(requests=requests, key_space=requests + 128, hot_hit_ratio=hit_target, seed=spec.seed)
        if mode == "full" and hit_target:
            # Warm distinct hot keys with the same 64-call admission limit.  This
            # phase is deliberately outside timing and telemetry for every trial.
            for offset in range(0, 128, CONCURRENCY):
                await asyncio.gather(*(guard(key) for key in range(offset, min(offset + CONCURRENCY, 128))))
            service_calls[0] = 0; server.executions = 0; server.attempts.clear(); guard._sync.telemetry = Telemetry()

        agent = Agent(name="FunctionTool local benchmark", tools=[tool])
        config_sdk = RunConfig(tracing_disabled=not tracing_on, tool_execution=ToolExecutionConfig(max_function_tool_concurrency=CONCURRENCY))
        processor = CountingTraceProcessor(); set_trace_processors([processor])
        cpu_start, rss_start, started = time.process_time(), process_rss_bytes(), time.perf_counter()
        outputs: list[Any] = []
        with trace("toolguard-functiontool-benchmark", disabled=not tracing_on):
            for offset in range(0, len(replay), CONCURRENCY):
                chunk = replay[offset: offset + CONCURRENCY]
                calls = [ResponseFunctionToolCall(type="function_call", id=f"{repetition}-{offset}-{index}", call_id=f"call-{repetition}-{offset}-{index}", name="benchmark_tool", arguments=json.dumps({"key": key})) for index, key in enumerate(chunk)]
                results, _, _ = await execute_function_tool_calls(bindings=bind_public_agent(agent), tool_runs=[ToolRunFunction(function_tool=tool, tool_call=call) for call in calls], hooks=RunHooks(), context_wrapper=RunContextWrapper(context=None), config=config_sdk)
                outputs.extend(result.output for result in results)
        wall_ms = (time.perf_counter() - started) * 1000
        token_name, count_tokens = token_counter()
        failed = sum(isinstance(output, str) and output.startswith("An error occurred") for output in outputs)
        telemetry = guard.telemetry.summary() if guard else {"calls": 0}
        row = {"repetition": repetition, "requests": requests, "wall_ms": round(wall_ms, 4), "throughput_ops_per_s": round(requests / (wall_ms / 1000), 4), "latency_ms": timings, "tool_executions": service_calls[0], "loopback_http_executions": server.executions, "success_rate": round((requests - failed) / requests, 6), "model_visible_output_tokens": sum(count_tokens(output) for output in outputs), "tokenizer": token_name, "cpu_ms": round((time.process_time() - cpu_start) * 1000, 4), "rss_bytes": process_rss_bytes(), "rss_delta_bytes": None if rss_start is None or process_rss_bytes() is None else process_rss_bytes() - rss_start, "sdk_input_guardrail_runs": guardrail_runs["input"], "sdk_output_guardrail_runs": guardrail_runs["output"], "toolguard": telemetry, "trace_events": dict(processor.events), "requested_cache_hit_ratio": hit_target}
        if guard: guard.close()
        return row


async def main(quick: bool, trace_audit: bool, output_path: Path | None = None) -> dict[str, Any]:
    repetitions = 1 if quick else REPEAT
    traces = [False, True] if trace_audit else [False]
    report: dict[str, Any] = {"benchmark": "OpenAI Agents SDK FunctionTool native vs ToolGuard", "environment": environment(), "configuration": {"sdk": {"strict_schema": True, "timeout_seconds": .75, "input_guardrail": "SDK allow-only guardrail", "output_guardrail": "SDK allow-only guardrail", "max_function_tool_concurrency": CONCURRENCY}, "native": "SDK configuration only", "lite": "same SDK configuration + ToolGuard telemetry only; cache/single-flight/budget/retry/circuit disabled", "full": "same SDK configuration + cache, single-flight, 1024-token output budget, one retry and circuit breaker", "tracing": "Primary matrix has SDK tracing disabled to isolate tool-plane cost. --trace-audit repeats a small identical-config audit with tracing enabled and an in-memory no-op processor; neither mode exports traces or calls an API."}, "methodology": {"no_model_api": True, "network": "loopback local server only", "cache_isolation": "fresh cache namespace per mode/scenario/repetition; warm-up excluded", "gc": "gc.collect before each trial", "latency": "per-call timer around the decorated callable (includes ToolGuard, excludes SDK guardrail/schema); wall time includes the complete SDK executor", "uncertainty": "median plus min/max across five repetitions", "token_note": "uses tiktoken if installed; otherwise explicitly labelled UTF-8/4 estimate"}, "results": {}}
    for tracing_on in traces:
        trace_name = "tracing_on_audit" if tracing_on else "tracing_off_primary"
        report["results"][trace_name] = {}
        for name, config, hit in scenario_variants(quick):
            key = f"{name}__requested_hit_{int(hit * 100)}"
            groups = {}
            for mode in ("native", "lite", "full"):
                trials = [await run_trial(name, config, hit, mode, rep, tracing_on) for rep in range(repetitions)]
                groups[mode] = summarize_trials(trials)
            report["results"][trace_name][key] = groups
    write_json(output_path or OUT / "openai_functiontool_benchmark.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--quick", action="store_true"); parser.add_argument("--trace-audit", action="store_true"); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output or OUT / "openai_functiontool_benchmark.json"
    output = asyncio.run(main(args.quick, args.trace_audit, destination))
    print(json.dumps({"artifact": str(destination), "result_sets": list(output["results"])}, ensure_ascii=False))
