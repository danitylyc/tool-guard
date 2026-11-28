"""Large deterministic benchmark for the portable ToolGuard harness runtime.

Run: py -3.11 bench_harness.py
It exercises 100,000 tool invocations (10,000 distinct inputs x 10 repeats),
not a toy handful of calls. No network or LLM is used, so it is repeatable.
"""
from __future__ import annotations
import json
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from tool_guard import ToolGuard, estimate_tokens

ROOT = os.path.dirname(__file__)
OUT = os.path.join(ROOT, "bench_out")
COUNT, DISTINCT, REPEATS, PAYLOAD_CHARS = 100_000, 10_000, 10, 2_048

def measure(fn):
    start = time.perf_counter(); value = fn(); return value, (time.perf_counter() - start) * 1000

def main():
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "harness_cache")
    shutil.rmtree(cache, ignore_errors=True)
    calls = [0]
    def fetch(record_id: int):
        calls[0] += 1
        return {"id": record_id, "body": "x" * PAYLOAD_CHARS, "source": "synthetic"}
    workload = [n for _ in range(REPEATS) for n in range(DISTINCT)]
    assert len(workload) == COUNT
    def run_raw():
        for n in workload: fetch(n)
    _, raw_ms = measure(run_raw)
    raw_calls = calls[0]
    raw_tokens = raw_calls * estimate_tokens(json.dumps(fetch(0)))
    calls[0] = 0
    guard = ToolGuard(fetch, name="bulk_fetch", cache_dir=cache, max_output_tokens=100, memory_cache_entries=DISTINCT)
    def run_guarded():
        for n in workload: guard(n)
    _, guarded_ms = measure(run_guarded)
    stats = guard.telemetry.summary()
    # A separate concurrent burst tests in-flight coalescing, which ordinary
    # sequential cache benchmarks cannot observe.
    slow_calls = [0]
    def slow(value):
        slow_calls[0] += 1; time.sleep(.003); return {"value": value}
    concurrent = ToolGuard(slow, name="concurrent", cache_dir=os.path.join(cache, "concurrent"))
    _, burst_ms = measure(lambda: list(ThreadPoolExecutor(max_workers=64).map(lambda _: concurrent("same"), range(1_024))))
    burst = concurrent.telemetry.summary()
    report = {
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "workload": {"invocations": COUNT, "distinct_arguments": DISTINCT, "repeats_per_argument": REPEATS, "payload_chars": PAYLOAD_CHARS},
        "baseline": {"tool_executions": raw_calls, "wall_ms": raw_ms, "estimated_output_tokens": raw_tokens},
        "guarded": {"tool_executions": calls[0], "wall_ms": guarded_ms, "telemetry": stats},
        "changes": {
            "execution_reduction_pct": round((1 - calls[0] / raw_calls) * 100, 2),
            "output_token_reduction_pct": round((1 - stats["total_out_tokens"] / raw_tokens) * 100, 2),
            "per_call_overhead_us": round((guarded_ms - raw_ms) * 1000 / COUNT, 3),
        },
        "concurrent_singleflight": {"requests": 1024, "underlying_executions": slow_calls[0], "wall_ms": burst_ms, "telemetry": burst},
    }
    path = os.path.join(OUT, "harness_benchmark.json")
    with open(path, "w", encoding="utf-8") as f: json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("results ->", path)
    guard.close(); concurrent.close()

if __name__ == "__main__": main()
