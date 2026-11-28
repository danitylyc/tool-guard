"""ToolGuard: portable governance and invocation runtime for agent tools.

ToolSpec is the common contract for OpenAI function tools, MCP and harness
registries. ToolGuard adds cache, budgets, resilience, deduplication and
telemetry without taking a dependency on any agent framework.
"""
from __future__ import annotations
import asyncio, hashlib, inspect, json, math, os, sqlite3, threading, time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr, ensure_ascii=False, separators=(",", ":"))

def canonical_key(args: tuple, kwargs: dict, ignore_args: set[str] = frozenset()) -> str:
    payload = [list(args), {k: v for k, v in kwargs.items() if k not in ignore_args}]
    return hashlib.sha256(_json(payload).encode()).hexdigest()

@dataclass(frozen=True)
class ToolSpec:
    """Portable object-JSON-Schema contract for a tool."""
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=lambda: {"type":"object", "properties":{}})
    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "a").replace("-", "a").isalnum():
            raise ValueError("tool name must contain only letters, numbers, '_' or '-'")
        if self.parameters.get("type", "object") != "object": raise ValueError("parameters must be an object JSON Schema")
    def to_openai(self) -> dict[str, Any]:
        return {"type":"function", "function":{"name":self.name, "description":self.description, "parameters":self.parameters}}
    def to_mcp(self) -> dict[str, Any]:
        return {"name":self.name, "description":self.description, "inputSchema":self.parameters}
    @classmethod
    def from_openai(cls, tool: dict[str, Any]) -> "ToolSpec":
        f = tool.get("function", tool); return cls(f["name"], f.get("description", ""), f.get("parameters", {"type":"object", "properties":{}}))
    @classmethod
    def from_mcp(cls, tool: dict[str, Any]) -> "ToolSpec":
        return cls(tool["name"], tool.get("description", ""), tool.get("inputSchema", {"type":"object", "properties":{}}))

def spec_from_callable(fn: Callable[..., Any], *, name: Optional[str] = None, description: Optional[str] = None) -> ToolSpec:
    types = {str:"string", int:"integer", float:"number", bool:"boolean", dict:"object", list:"array"}
    properties, required = {}, []
    for p in inspect.signature(fn).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD): continue
        schema = {"type": types.get(p.annotation, "string")}
        if p.default is p.empty: required.append(p.name)
        else: schema["default"] = p.default
        properties[p.name] = schema
    params: dict[str, Any] = {"type":"object", "properties":properties}
    if required: params["required"] = required
    return ToolSpec(name or fn.__name__, description if description is not None else (inspect.getdoc(fn) or ""), params)

class DiskCache:
    """Thread-safe SQLite LRU cache; WAL permits multiple reader processes."""
    def __init__(self, path: str, max_entries: int = 10_000):
        self.path, self.max_entries, self._lock = path, max_entries, threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY,value TEXT NOT NULL,created REAL NOT NULL,last_access REAL NOT NULL)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS cache_access ON cache(last_access)"); self._conn.commit()
    def get(self, key: str, ttl: Optional[float] = None) -> Optional[Any]:
        with self._lock:
            row = self._conn.execute("SELECT value,created FROM cache WHERE key=?", (key,)).fetchone()
            if row is None: return None
            if ttl is not None and time.time() - row[1] > ttl:
                self._conn.execute("DELETE FROM cache WHERE key=?", (key,)); self._conn.commit(); return None
            self._conn.execute("UPDATE cache SET last_access=? WHERE key=?", (time.time(), key)); self._conn.commit()
            return json.loads(row[0])
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        del ttl
        with self._lock:
            now = time.time(); self._conn.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?,?)", (key, _json(value), now, now))
            excess = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0] - self.max_entries
            if excess > 0: self._conn.execute("DELETE FROM cache WHERE key IN (SELECT key FROM cache ORDER BY last_access LIMIT ?)", (excess,))
            self._conn.commit()
    def clear(self) -> None:
        with self._lock: self._conn.execute("DELETE FROM cache"); self._conn.commit()
    @property
    def size(self) -> int:
        with self._lock: return self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
    def close(self) -> None:
        with self._lock: self._conn.close()

class MemoryCache:
    """TTL-aware LRU front cache: hot hits avoid SQLite entirely."""
    def __init__(self, max_entries: int = 1024): self.max_entries, self._items, self._lock = max_entries, OrderedDict(), threading.Lock()
    def get(self, key: str, ttl: Optional[float]) -> Optional[Any]:
        with self._lock:
            item = self._items.get(key)
            if item is None: return None
            if ttl is not None and time.time() - item[0] > ttl: del self._items[key]; return None
            self._items.move_to_end(key); return item[1]
    def set(self, key: str, value: Any) -> None:
        if self.max_entries <= 0: return
        with self._lock:
            self._items[key] = (time.time(), value); self._items.move_to_end(key)
            while len(self._items) > self.max_entries: self._items.popitem(last=False)
    def clear(self) -> None:
        with self._lock: self._items.clear()

def estimate_tokens(text: str) -> int: return max(1, math.ceil(len(text) / 4))

class OutputBudget:
    def __init__(self, max_tokens: Optional[int] = None, mode: str = "head_tail", keep_fields: Optional[list[str]] = None):
        if mode not in ("head_tail", "json_fields"): raise ValueError("mode must be head_tail or json_fields")
        self.max_tokens, self.mode, self.keep_fields = max_tokens, mode, keep_fields or []
    def truncate(self, text: str, max_tokens: Optional[int] = None) -> tuple[str, bool]:
        cap = self.max_tokens if max_tokens is None else max_tokens
        if cap is None or estimate_tokens(text) <= cap: return text, False
        if self.mode == "json_fields" and self.keep_fields:
            try:
                obj = json.loads(text); out = json.dumps({k:obj[k] for k in self.keep_fields if k in obj}, ensure_ascii=False)
                if estimate_tokens(out) <= cap: return out, True
            except (ValueError, TypeError): pass
        marker = "\n...[truncated by ToolGuard]...\n"; budget = max(0, cap * 4 - len(marker)); head = int(budget * .6)
        return text[:head] + marker + text[-(budget-head):], True

@dataclass
class CallPolicy:
    max_calls_per_minute: Optional[int] = None; max_retries: int = 0; backoff_base: float = .5
    # None disables the breaker, useful for telemetry-only integrations.
    circuit_max_failures: Optional[int] = 5; circuit_open_seconds: float = 30.; is_retryable: Optional[Callable[[Exception], bool]] = None
    def __post_init__(self) -> None: self._hits, self._lock, self._consecutive_failures, self._circuit_open_until = deque(), threading.Lock(), 0, 0.
    def allow(self) -> bool:
        if self.max_calls_per_minute is None: return True
        with self._lock:
            now = time.time()
            while self._hits and now - self._hits[0] > 60: self._hits.popleft()
            if len(self._hits) >= self.max_calls_per_minute: return False
            self._hits.append(now); return True
    def record_success(self) -> None:
        with self._lock: self._consecutive_failures, self._circuit_open_until = 0, 0.
    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self.circuit_max_failures is not None and self._consecutive_failures >= self.circuit_max_failures: self._circuit_open_until = time.time() + self.circuit_open_seconds
    def circuit_open(self) -> bool:
        with self._lock: return time.time() < self._circuit_open_until
    def is_retryable_error(self, exc: Exception) -> bool: return self.is_retryable(exc) if self.is_retryable else isinstance(exc, (ConnectionError, TimeoutError, OSError))

@dataclass
class CallMeta:
    tool: str; args_hash: str; cache: str; status: str; duration_ms: float; in_tokens: int; out_tokens: int; truncated: bool; retries: int; error: Optional[str] = None
    def as_dict(self) -> dict[str, Any]: d = self.__dict__.copy(); d["ts"] = time.time(); return d

class Telemetry:
    def __init__(self, path: Optional[str] = None, *, flush_each_record: bool = False):
        self.path, self.flush_each_record, self._records, self._lock, self._file = path, flush_each_record, [], threading.Lock(), None
        if path: os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); self._file = open(path, "a", encoding="utf-8")
    def record(self, meta: CallMeta) -> None:
        d = meta.as_dict()
        with self._lock:
            self._records.append(d)
            if self._file:
                self._file.write(json.dumps(d, ensure_ascii=False) + "\n")
                if self.flush_each_record: self._file.flush()
    def summary(self) -> dict[str, Any]:
        with self._lock: records = list(self._records)
        if not records: return {"calls":0}
        durations = sorted(r["duration_ms"] for r in records); at = lambda p: durations[min(len(durations)-1, math.ceil(len(durations)*p)-1)]; n = len(records)
        hits, coal = sum(r["cache"] == "hit" for r in records), sum(r["cache"] == "coalesced" for r in records)
        return {"calls":n, "cache_hits":hits, "coalesced":coal, "cache_hit_rate":hits/n, "effective_dedup_rate":(hits+coal)/n, "truncated":sum(r["truncated"] for r in records), "errors":sum(r["status"] == "error" for r in records), "rate_limited":sum(r["status"] == "rate_limited" for r in records), "total_in_tokens":sum(r["in_tokens"] for r in records), "total_out_tokens":sum(r["out_tokens"] for r in records), "latency_ms":{"p50":at(.5), "p95":at(.95), "max":durations[-1]}}
    def close(self) -> None:
        with self._lock:
            if self._file: self._file.flush(); self._file.close(); self._file = None

@dataclass
class _Flight: event: threading.Event = field(default_factory=threading.Event); result: Any = None; error: Optional[BaseException] = None

class ToolGuard:
    """Sync runtime; concurrent calls with the same key are coalesced once."""
    def __init__(self, fn: Callable[..., Any], *, name: str = "tool", cache_dir: Optional[str] = ".toolguard_cache", cache_ttl: Optional[float] = None, cache_max_entries: Optional[int] = None, memory_cache_entries: int = 1024, ignore_args: Optional[set[str]] = None, max_output_tokens: Optional[int] = None, truncate_mode: str = "head_tail", keep_fields: Optional[list[str]] = None, policy: Optional[CallPolicy] = None, telemetry_path: Optional[str] = None, cache_enabled: bool = True, singleflight_enabled: bool = True, serialize_calls: bool = False):
        self._fn, self.name, self.ignore_args, self.cache_ttl, self.cache_enabled = fn, name, set(ignore_args or ()), cache_ttl, cache_enabled
        self.budget, self.policy, self.telemetry = OutputBudget(max_output_tokens, truncate_mode, keep_fields), policy or CallPolicy(), Telemetry(telemetry_path)
        self.cache = DiskCache(os.path.join(cache_dir, "cache.db"), cache_max_entries if cache_max_entries is not None else 10_000) if cache_dir and cache_enabled else None
        # A zero persistent capacity explicitly means no caching at either tier.
        self.memory_cache = MemoryCache(0 if cache_max_entries == 0 else memory_cache_entries) if cache_enabled else None; self.singleflight_enabled = singleflight_enabled; self.last_meta = None; self._last_lock = threading.Lock(); self._flights = {}; self._flight_lock = threading.Lock(); self._execution_lock = threading.Lock() if serialize_calls else None
    def _key(self, args: tuple, kwargs: dict) -> str: return f"{self.name}:{canonical_key(args, kwargs, self.ignore_args)}"
    def _publish(self, meta: CallMeta) -> None:
        with self._last_lock: self.last_meta = meta
        self.telemetry.record(meta)
    def _cached(self, key: str) -> Optional[Any]:
        value = self.memory_cache.get(key, self.cache_ttl) if self.memory_cache else None
        if value is None and self.cache:
            value = self.cache.get(key, self.cache_ttl)
            if value is not None and self.memory_cache: self.memory_cache.set(key, value)
        return value
    def _meta(self, key: str, cache: str, status: str, start: float, inp: int, result: Any = None, truncated: bool = False, retries: int = 0, error: Optional[str] = None) -> CallMeta:
        return CallMeta(self.name, key, cache, status, (time.perf_counter()-start)*1000, inp, estimate_tokens(result if isinstance(result, str) else _json(result)) if result is not None else 0, truncated, retries, error)
    def __call__(self, *args: Any, **kwargs: Any) -> Any: return self.call_with_meta(*args, **kwargs)[0]
    def call_with_meta(self, *args: Any, **kwargs: Any) -> tuple[Any, CallMeta]:
        start, key, inp = time.perf_counter(), self._key(args, kwargs), estimate_tokens(_json([list(args), kwargs]))
        if self.policy.circuit_open():
            meta = self._meta(key, "disabled", "circuit_open", start, inp, error="circuit breaker open"); self._publish(meta); raise RuntimeError(f"ToolGuard: circuit breaker open for tool '{self.name}'")
        if not self.policy.allow():
            meta = self._meta(key, "disabled", "rate_limited", start, inp, error="rate limit exceeded"); self._publish(meta); raise TimeoutError(f"ToolGuard: rate limit exceeded for tool '{self.name}'")
        cached = self._cached(key) if self.cache_enabled else None
        if cached is not None:
            self.policy.record_success(); meta = self._meta(key, "hit", "ok", start, inp, cached); self._publish(meta); return cached, meta
        if self.singleflight_enabled:
            with self._flight_lock:
                flight = self._flights.get(key)
                if flight is None: flight = _Flight(); self._flights[key] = flight; leader = True
                else: leader = False
        else:
            flight, leader = _Flight(), True
        if not leader:
            flight.event.wait()
            if flight.error: raise flight.error
            meta = self._meta(key, "coalesced", "ok", start, inp, flight.result); self._publish(meta); return flight.result, meta
        retries = 0
        try:
            while True:
                try:
                    if self._execution_lock:
                        with self._execution_lock: raw = self._fn(*args, **kwargs)
                    else: raw = self._fn(*args, **kwargs)
                    if inspect.isawaitable(raw): raise TypeError("async callable requires AsyncToolGuard")
                    break
                except Exception as exc:
                    self.policy.record_failure()
                    if retries < self.policy.max_retries and self.policy.is_retryable_error(exc): retries += 1; time.sleep(min(self.policy.backoff_base*2**(retries-1), 5)); continue
                    meta = self._meta(key, "miss" if self.cache else "disabled", "error", start, inp, retries=retries, error=repr(exc)); self._publish(meta); raise
            self.policy.record_success(); text = raw if isinstance(raw, str) else _json(raw); result, truncated = self.budget.truncate(text); result = result if truncated else raw
            if self.cache_enabled:
                if self.memory_cache: self.memory_cache.set(key, result)
                if self.cache: self.cache.set(key, result)
            flight.result = result; meta = self._meta(key, "miss" if self.cache else "disabled", "ok", start, inp, result, truncated, retries); self._publish(meta); return result, meta
        except BaseException as exc: flight.error = exc; raise
        finally:
            flight.event.set()
            if self.singleflight_enabled:
                with self._flight_lock: self._flights.pop(key, None)
    def clear_cache(self) -> None:
        if self.memory_cache: self.memory_cache.clear()
        if self.cache: self.cache.clear()
    def close(self) -> None:
        self.telemetry.close()
        if self.cache: self.cache.close()

class AsyncToolGuard:
    """Async counterpart with awaitable single-flight coalescing."""
    def __init__(self, fn: Callable[..., Awaitable[Any]], **kwargs: Any): self._fn, self._sync, self._flights, self._flight_lock, self.last_meta = fn, ToolGuard(lambda:None, **kwargs), {}, asyncio.Lock(), None
    @property
    def name(self) -> str: return self._sync.name
    @property
    def telemetry(self) -> Telemetry: return self._sync.telemetry
    @property
    def policy(self) -> CallPolicy: return self._sync.policy
    async def __call__(self, *args: Any, **kwargs: Any) -> Any: return (await self.call_with_meta(*args, **kwargs))[0]
    async def call_with_meta(self, *args: Any, **kwargs: Any) -> tuple[Any, CallMeta]:
        start, key, inp = time.perf_counter(), self._sync._key(args, kwargs), estimate_tokens(_json([list(args), kwargs]))
        if self.policy.circuit_open():
            meta = self._sync._meta(key, "disabled", "circuit_open", start, inp, error="circuit breaker open"); self.last_meta = meta; self.telemetry.record(meta)
            raise RuntimeError(f"ToolGuard: circuit breaker open for tool '{self.name}'")
        if not self.policy.allow():
            meta = self._sync._meta(key, "disabled", "rate_limited", start, inp, error="rate limit exceeded"); self.last_meta = meta; self.telemetry.record(meta)
            raise TimeoutError(f"ToolGuard: rate limit exceeded for tool '{self.name}'")
        cached = self._sync._cached(key) if self._sync.cache_enabled else None
        if cached is not None:
            meta = self._sync._meta(key, "hit", "ok", start, inp, cached); self.last_meta = meta; self.telemetry.record(meta); return cached, meta
        if self._sync.singleflight_enabled:
            async with self._flight_lock:
                future = self._flights.get(key)
                if future is None: future = asyncio.get_running_loop().create_future(); self._flights[key] = future; leader = True
                else: leader = False
        else:
            future, leader = asyncio.get_running_loop().create_future(), True
        if not leader:
            value = await asyncio.shield(future); meta = self._sync._meta(key, "coalesced", "ok", start, inp, value); self.last_meta = meta; self.telemetry.record(meta); return value, meta
        retries = 0
        try:
            while True:
                try:
                    raw = await self._fn(*args, **kwargs); break
                except Exception as exc:
                    self.policy.record_failure()
                    if retries < self.policy.max_retries and self.policy.is_retryable_error(exc):
                        retries += 1; await asyncio.sleep(min(self.policy.backoff_base * 2 ** (retries - 1), 5)); continue
                    meta = self._sync._meta(key, "miss" if self._sync.cache else "disabled", "error", start, inp, retries=retries, error=repr(exc)); self.last_meta = meta; self.telemetry.record(meta); raise
            self.policy.record_success(); text = raw if isinstance(raw, str) else _json(raw); value, truncated = self._sync.budget.truncate(text); value = value if truncated else raw
            if self._sync.cache_enabled:
                if self._sync.memory_cache: self._sync.memory_cache.set(key, value)
                if self._sync.cache: self._sync.cache.set(key, value)
            future.set_result(value); meta = self._sync._meta(key, "miss" if self._sync.cache else "disabled", "ok", start, inp, value, truncated, retries); self.last_meta = meta; self.telemetry.record(meta); return value, meta
        except BaseException as exc: future.set_exception(exc); future.add_done_callback(lambda f:f.exception()); raise
        finally:
            if self._sync.singleflight_enabled:
                async with self._flight_lock: self._flights.pop(key, None)
    def close(self) -> None: self._sync.close()
    def clear_cache(self) -> None: self._sync.clear_cache()

class ToolRegistry:
    """Harness registry able to emit OpenAI/MCP descriptors and dispatch either call format."""
    def __init__(self) -> None: self._tools: dict[str, tuple[ToolSpec, Any]] = {}
    def register(self, spec: ToolSpec, implementation: Callable[..., Any], **kwargs: Any) -> Any:
        if spec.name in self._tools: raise ValueError(f"duplicate tool: {spec.name}")
        kwargs.setdefault("name", spec.name); guard = AsyncToolGuard(implementation, **kwargs) if inspect.iscoroutinefunction(implementation) else ToolGuard(implementation, **kwargs); self._tools[spec.name] = (spec, guard); return guard
    def list_openai_tools(self) -> list[dict[str, Any]]: return [v[0].to_openai() for v in self._tools.values()]
    def list_mcp_tools(self) -> list[dict[str, Any]]: return [v[0].to_mcp() for v in self._tools.values()]
    def invoke(self, name: str, arguments: Optional[dict[str, Any]] = None) -> Any:
        if name not in self._tools: raise KeyError(f"unknown tool: {name}")
        result = self._tools[name][1](**(arguments or {}))
        if inspect.isawaitable(result): raise TypeError("async tool; use ainvoke")
        return result
    async def ainvoke(self, name: str, arguments: Optional[dict[str, Any]] = None) -> Any:
        if name not in self._tools: raise KeyError(f"unknown tool: {name}")
        result = self._tools[name][1](**(arguments or {})); return await result if inspect.isawaitable(result) else result
    def invoke_openai(self, call: dict[str, Any]) -> Any:
        f = call.get("function", call); args = f.get("arguments", {}); return self.invoke(f["name"], json.loads(args) if isinstance(args, str) else args)
    def invoke_mcp(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        try:
            result = self.invoke(name, arguments); return {"content":[{"type":"text", "text":result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)}], "isError":False}
        except Exception as exc: return {"content":[{"type":"text", "text":f"{type(exc).__name__}: {exc}"}], "isError":True}

def wrap_callable(fn: Callable[..., Any], **kwargs: Any) -> ToolGuard: return ToolGuard(fn, **kwargs)

def wrap_smol_tool(tool: Any, **kwargs: Any) -> Any:
    try: from smolagents.tools import Tool # type: ignore
    except ImportError as exc: raise ImportError("smolagents not installed; install it to use wrap_smol_tool") from exc
    if not isinstance(tool, Tool): raise TypeError(f"wrap_smol_tool expects a smolagents.Tool, got {type(tool).__name__}")
    kwargs.setdefault("name", tool.name); guard = ToolGuard(tool.forward, **kwargs)
    class GuardedTool(Tool):
        skip_forward_signature_validation = True
        def __init__(self):
            super().__init__(); self.name, self.description, self.inputs = tool.name, tool.description, tool.inputs; self.output_type = getattr(tool, "output_type", "any")
        def forward(self, *args: Any, **kw: Any) -> Any: return guard(*args, **kw)
        @property
        def guard(self) -> ToolGuard: return guard
    return GuardedTool()
