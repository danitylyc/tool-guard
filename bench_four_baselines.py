"""Reproducible A/B/C/D benchmark: raw, original ToolGuard, new cold, new hot.

Run from the upgraded checkout after creating the companion original worktree:
    py -3.11 bench_four_baselines.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

from tool_guard import Telemetry, ToolGuard

ROOT = Path(__file__).parent
ORIGINAL = ROOT.parent / "tool-guard-original-b26f41b" / "tool_guard.py"
OUT = ROOT / "bench_out"
CALLS, UNIQUE, PAYLOAD = 100_000, 10_000, 2_048
CAP = 100


def load_original():
    spec = importlib.util.spec_from_file_location("tool_guard_original", ORIGINAL)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot load original baseline at {ORIGINAL}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tokens(value) -> int:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return max(1, math.ceil(len(text) / 4))


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(len(values) * p) - 1)] if values else 0


def metrics(name, elapsed_s, executions, output_tokens, telemetry=None):
    records = telemetry._records if telemetry else []
    durations = [r["duration_ms"] for r in records]
    calls = len(records) if records else CALLS
    return {
        "name": name,
        "requests": calls,
        "underlying_executions": executions,
        "effective_dedup_rate": round(1 - executions / calls, 6),
        "wall_ms": round(elapsed_s * 1000, 3),
        "throughput_ops_per_s": round(calls / elapsed_s, 2),
        "model_visible_tokens_est": output_tokens,
        "latency_ms": {"p50": round(percentile(durations, .50), 4), "p95": round(percentile(durations, .95), 4), "p99": round(percentile(durations, .99), 4)},
    }


def main():
    if not ORIGINAL.exists():
        raise SystemExit(f"Missing original source worktree: {ORIGINAL}")
    original = load_original()
    OUT.mkdir(exist_ok=True)
    run_root = OUT / "four_baseline_cache"
    shutil.rmtree(run_root, ignore_errors=True)
    replay = [i % UNIQUE for i in range(CALLS)]

    raw_count = [0]
    def raw_tool(value):
        raw_count[0] += 1
        return f"record={value};" + "x" * PAYLOAD

    # A — ungoverned replay: the economic/control baseline.
    total = 0; started = time.perf_counter()
    for value in replay: total += tokens(raw_tool(value))
    raw = metrics("A_raw_replay", time.perf_counter() - started, raw_count[0], total)

    # B — exact source from commit b26f41b, with its SQLite cache and cap.
    old_count = [0]
    def old_tool(value):
        old_count[0] += 1
        return f"record={value};" + "x" * PAYLOAD
    old = original.ToolGuard(old_tool, name="fetch", cache_dir=str(run_root / "original"), max_output_tokens=CAP)
    total = 0; started = time.perf_counter()
    for value in replay: total += tokens(old(value))
    legacy = metrics("B_original_toolguard_replay", time.perf_counter() - started, old_count[0], total, old.telemetry)
    old.close()

    # C — new runtime, identical replay from an empty cache: fair version comparison with B.
    cold_count = [0]
    def cold_tool(value):
        cold_count[0] += 1
        return f"record={value};" + "x" * PAYLOAD
    cold_guard = ToolGuard(cold_tool, name="fetch", cache_dir=str(run_root / "new_cold"), max_output_tokens=CAP, memory_cache_entries=UNIQUE)
    total = 0; started = time.perf_counter()
    for value in replay: total += tokens(cold_guard(value))
    cold = metrics("C_new_platform_cold_replay", time.perf_counter() - started, cold_count[0], total, cold_guard.telemetry)
    cold_guard.close()

    # D — pre-warm 10k entries, reset only measurements, then measure 100k RAM hits.
    hot_count = [0]
    def hot_tool(value):
        hot_count[0] += 1
        return f"record={value};" + "x" * PAYLOAD
    hot_guard = ToolGuard(hot_tool, name="fetch", cache_dir=str(run_root / "new_hot"), max_output_tokens=CAP, memory_cache_entries=UNIQUE)
    for value in range(UNIQUE): hot_guard(value)
    hot_count[0] = 0
    hot_guard.telemetry = Telemetry()  # preserve warm RAM entries, isolate measured requests
    total = 0; started = time.perf_counter()
    for value in replay: total += tokens(hot_guard(value))
    hot = metrics("D_new_platform_hot_memory", time.perf_counter() - started, hot_count[0], total, hot_guard.telemetry)
    hot_guard.close()

    report = {
        "methodology": {"original_commit": "b26f41b", "requests": CALLS, "replay_unique_arguments": UNIQUE, "payload_chars": PAYLOAD, "output_cap_tokens": CAP, "notes": {"A_B_C_D": "same 100k replay workload", "B_C": "both start with an empty persistent cache", "D": "10k entries pre-warmed in RAM before measured replay", "tokens": "normalized ceil(characters/4) estimate across all arms"}},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "baselines": [raw, legacy, cold, hot],
    }
    report["comparisons"] = {
        "original_vs_raw": {"execution_reduction_pct": round((1 - legacy["underlying_executions"] / raw["underlying_executions"]) * 100, 2), "output_reduction_pct": round((1 - legacy["model_visible_tokens_est"] / raw["model_visible_tokens_est"]) * 100, 2)},
        "new_hot_vs_raw": {"execution_reduction_pct": round((1 - hot["underlying_executions"] / raw["underlying_executions"]) * 100, 2), "output_reduction_pct": round((1 - hot["model_visible_tokens_est"] / raw["model_visible_tokens_est"]) * 100, 2)},
        "new_cold_vs_original": {"throughput_multiplier": round(cold["throughput_ops_per_s"] / legacy["throughput_ops_per_s"], 3), "p95_latency_reduction_pct": round((1 - cold["latency_ms"]["p95"] / legacy["latency_ms"]["p95"]) * 100, 2)},
        "new_hot_vs_original": {"throughput_multiplier": round(hot["throughput_ops_per_s"] / legacy["throughput_ops_per_s"], 3), "p95_latency_reduction_pct": round((1 - hot["latency_ms"]["p95"] / legacy["latency_ms"]["p95"]) * 100, 2)},
    }
    path = OUT / "four_baseline_benchmark.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2)); print("results ->", path)


if __name__ == "__main__":
    main()
