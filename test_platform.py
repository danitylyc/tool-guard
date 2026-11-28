"""Portable-platform and concurrency coverage (stdlib + pytest only)."""
import asyncio
import threading
import time

from tool_guard import AsyncToolGuard, CallPolicy, ToolGuard, ToolRegistry, ToolSpec, spec_from_callable


def test_openai_mcp_round_trip_and_registry(tmp_path):
    spec = ToolSpec("weather", "Get weather", {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    assert ToolSpec.from_openai(spec.to_openai()) == spec
    assert ToolSpec.from_mcp(spec.to_mcp()) == spec
    registry = ToolRegistry()
    registry.register(spec, lambda city: {"city": city, "temp": 23}, cache_dir=str(tmp_path))
    assert registry.list_openai_tools()[0]["function"]["name"] == "weather"
    assert registry.list_mcp_tools()[0]["inputSchema"] == spec.parameters
    assert registry.invoke_openai({"function": {"name": "weather", "arguments": '{"city":"Shanghai"}'}})["temp"] == 23
    mcp = registry.invoke_mcp("weather", {"city": "Shanghai"})
    assert mcp["isError"] is False and "Shanghai" in mcp["content"][0]["text"]


def test_same_arguments_are_scoped_by_tool_name(tmp_path):
    # A shared SQLite DB must not let one tool replay another tool's answer.
    one = ToolGuard(lambda x: "one:" + x, name="one", cache_dir=str(tmp_path))
    two = ToolGuard(lambda x: "two:" + x, name="two", cache_dir=str(tmp_path))
    assert one("x") == "one:x"
    assert two("x") == "two:x"
    assert two.last_meta.cache == "miss"


def test_concurrent_identical_calls_are_singleflight(tmp_path):
    calls, lock, output = [0], threading.Lock(), []
    def slow(x):
        with lock: calls[0] += 1
        time.sleep(.04)
        return x * 2
    guard = ToolGuard(slow, name="slow", cache_dir=str(tmp_path))
    threads = [threading.Thread(target=lambda: output.append(guard(9))) for _ in range(24)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert calls[0] == 1 and output == [18] * 24
    assert guard.telemetry.summary()["coalesced"] >= 20


def test_different_keys_execute_concurrently(tmp_path):
    def slow(x): time.sleep(.04); return x
    guard = ToolGuard(slow, name="parallel", cache_dir=str(tmp_path))
    started = time.perf_counter()
    threads = [threading.Thread(target=lambda n=n: guard(n)) for n in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert time.perf_counter() - started < .20  # no legacy global execution lock


def test_telemetry_only_mode_has_no_singleflight_or_circuit(tmp_path):
    calls = [0]
    def transient(value):
        calls[0] += 1
        raise ConnectionError("expected")
    guard = ToolGuard(transient, name="telemetry_only", cache_dir=str(tmp_path), cache_enabled=False,
                      singleflight_enabled=False, policy=CallPolicy(circuit_max_failures=None))
    for _ in range(8):
        try: guard("same")
        except ConnectionError: pass
    assert calls[0] == 8
    assert guard.telemetry.summary()["errors"] == 8


def test_spec_from_callable():
    def search(query: str, limit: int = 10) -> list: "Search a corpus."; return []
    spec = spec_from_callable(search)
    assert spec.parameters["required"] == ["query"]
    assert spec.parameters["properties"]["limit"]["type"] == "integer"


def test_async_singleflight_and_registry(tmp_path):
    async def run():
        calls = [0]
        async def remote(q):
            calls[0] += 1; await asyncio.sleep(.01); return q.upper()
        guard = AsyncToolGuard(remote, name="remote", cache_dir=str(tmp_path))
        assert await asyncio.gather(*[guard("x") for _ in range(20)]) == ["X"] * 20
        assert calls[0] == 1
        registry = ToolRegistry(); registry.register(ToolSpec("remote"), remote, cache_dir=str(tmp_path / "registry"))
        assert await registry.ainvoke("remote", {"q": "ok"}) == "OK"
    asyncio.run(run())


def test_async_retry_policy(tmp_path):
    async def run():
        attempts = [0]
        async def flaky():
            attempts[0] += 1
            if attempts[0] < 3: raise ConnectionError("temporary")
            return "ok"
        guard = AsyncToolGuard(flaky, name="flaky_async", cache_dir=str(tmp_path), policy=CallPolicy(max_retries=3, backoff_base=.001))
        assert await guard() == "ok"
        assert attempts[0] == 3
    asyncio.run(run())
