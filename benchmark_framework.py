"""Deterministic, framework-neutral building blocks for integration benchmarks."""
from __future__ import annotations

import bisect
import gc
import json
import math
import os
import platform
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SEED = 20261128


def as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=repr)


def percentile(samples: Iterable[float], fraction: float) -> float:
    values = sorted(samples)
    return values[min(len(values) - 1, math.ceil(len(values) * fraction) - 1)] if values else 0.0


def token_counter() -> tuple[str, Any]:
    try:
        import tiktoken  # type: ignore
        encoder = tiktoken.get_encoding("o200k_base")
        return "tiktoken/o200k_base", lambda value: len(encoder.encode(as_text(value)))
    except ImportError:
        return "estimated/ceil_utf8_chars_per_4", lambda value: max(1, math.ceil(len(as_text(value)) / 4))


def zipf_replay(*, requests: int, key_space: int, hot_hit_ratio: float, seed: int, prewarmed_keys: int = 128) -> list[int]:
    """Hot-plus-long-tail replay with an exact pre-warmed share.

    Hot keys are sampled from Zipf(1.07); cold keys are unique, so the stated
    0/50/90% hit target does not rely on accidental request duplication.
    """
    if not 0 <= hot_hit_ratio <= 1 or key_space < prewarmed_keys:
        raise ValueError("invalid replay parameters")
    rng = random.Random(seed)
    hot_count = round(requests * hot_hit_ratio)
    weights = [1 / (rank + 1) ** 1.07 for rank in range(prewarmed_keys)]
    total, cursor, cdf = sum(weights), 0.0, []
    for weight in weights:
        cursor += weight / total
        cdf.append(cursor)
    replay = [bisect.bisect_left(cdf, rng.random()) for _ in range(hot_count)]
    replay.extend(prewarmed_keys + index for index in range(requests - hot_count))
    rng.shuffle(replay)
    return replay


@dataclass(frozen=True)
class TrialSpec:
    scenario: str
    mode: str
    repetition: int
    requests: int
    seed: int

    @property
    def cache_namespace(self) -> str:
        return f"{self.scenario}__{self.mode}__r{self.repetition}"


def clean_before_trial() -> None:
    gc.collect()


def process_rss_bytes() -> int | None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]
        counters = Counters(); counters.cb = ctypes.sizeof(Counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        return None
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    except (ImportError, AttributeError):
        return None


def environment() -> dict[str, Any]:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(), "seed": SEED}


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"repetitions": len(trials), "per_trial": trials, "median": {}, "range": {}}
    for metric in ("wall_ms", "throughput_ops_per_s", "success_rate", "cpu_ms", "rss_bytes"):
        values = [float(row[metric]) for row in trials if row.get(metric) is not None]
        if values:
            result["median"][metric] = round(statistics.median(values), 4)
            result["range"][metric] = [round(min(values), 4), round(max(values), 4)]
    for metric in ("tool_executions", "model_visible_output_tokens", "sdk_input_guardrail_runs", "sdk_output_guardrail_runs"):
        values = [int(row.get(metric, 0)) for row in trials]
        result["median"][metric] = round(statistics.median(values), 4)
        result["range"][metric] = [min(values), max(values)]
    latencies = [latency for row in trials for latency in row.get("latency_ms", [])]
    result["latency_ms"] = {key: round(percentile(latencies, p), 4) for key, p in (("p50", .5), ("p95", .95), ("p99", .99))}
    return result


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
