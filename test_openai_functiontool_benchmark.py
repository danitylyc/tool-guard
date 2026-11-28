import asyncio
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("agents") is None, reason="OpenAI Agents SDK is in .venv-harness-bench")


def test_functiontool_benchmark_runs_real_sdk_guardrails(tmp_path, monkeypatch):
    import bench_openai_functiontool as benchmark
    monkeypatch.setattr(benchmark, "OUT", tmp_path)
    config = {"requests": 8, "kind": "local", "hit": 0.0}
    row = asyncio.run(benchmark.run_trial("tiny", config, 0.0, "lite", 0, False))
    assert row["requests"] == row["sdk_input_guardrail_runs"] == row["sdk_output_guardrail_runs"] == 8
    assert row["tool_executions"] == 8
    assert row["success_rate"] == 1
