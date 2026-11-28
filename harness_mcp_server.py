"""Local stdio MCP server used only by benchmark_harness_ecosystems.py."""
import os
from mcp.server.mcpserver import MCPServer
from tool_guard import ToolGuard

server = MCPServer("toolguard-benchmark")
_payload = "x" * 512
def _raw(value: int) -> str:
    return f"record={value};{_payload}"
_guard = ToolGuard(_raw, name="mcp_fetch", cache_dir=os.environ.get("TOOLGUARD_BENCH_CACHE"), max_output_tokens=100)

@server.tool()
def fetch(value: int) -> str:
    return _raw(value) if os.environ.get("TOOLGUARD_BENCH_MODE") == "raw" else _guard(value)

if __name__ == "__main__":
    server.run(transport="stdio")
