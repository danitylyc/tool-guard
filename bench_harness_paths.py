"""Actual harness dispatch benchmark (10k calls per local path, no model API)."""
import asyncio, json, statistics, time, shutil
from agents import function_tool
from agents.tool_context import ToolContext
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, MessagesState
from tool_guard import ToolGuard

N, UNIQUE = 10_000, 1_000

def report(name, elapsed, calls, samples):
    samples.sort(); at=lambda p:samples[min(len(samples)-1, int(len(samples)*p))]
    return {"path":name,"requests":N,"underlying_executions":calls[0],"wall_ms":round(elapsed*1000,2),"ops_s":round(N/elapsed,2),"p50_ms":round(at(.5),4),"p95_ms":round(at(.95),4)}

async def openai_path(mode):
    calls=[0]
    def base(value:int): calls[0]+=1; return f"v={value};"+"x"*512
    fn=base if mode=="raw" else ToolGuard(base,name="oa",cache_dir=f"bench_out/harness_path_cache/oa_{mode}",max_output_tokens=100)
    if mode=="hot":
        for i in range(UNIQUE): fn(i)
        calls[0]=0
    def invoke(value: int) -> str:
        """Fetch a deterministic benchmark record."""
        return fn(value)
    ft=function_tool(invoke, name_override="fetch")
    samples=[]; start=time.perf_counter()
    for i in range(N):
        arg=json.dumps({"value":i%UNIQUE}); ctx=ToolContext(context=None,tool_name="fetch",tool_call_id=str(i),tool_arguments=arg)
        t=time.perf_counter(); await ft.on_invoke_tool(ctx,arg); samples.append((time.perf_counter()-t)*1000)
    return report("openai_agents_function_"+mode,time.perf_counter()-start,calls,samples)

def langgraph_path(mode):
    calls=[0]
    def base(value:int): calls[0]+=1; return f"v={value};"+"x"*512
    fn=base if mode=="raw" else ToolGuard(base,name="lg",cache_dir=f"bench_out/harness_path_cache/lg_{mode}",max_output_tokens=100)
    if mode=="hot":
        for i in range(UNIQUE): fn(i)
        calls[0]=0
    @tool("fetch")
    def fetch(value:int)->str:
        """Fetch a deterministic benchmark record."""
        return fn(value)
    graph=StateGraph(MessagesState); graph.add_node("tools", ToolNode([fetch])); graph.add_edge(START,"tools"); node=graph.compile(); samples=[]; start=time.perf_counter()
    for i in range(N):
        msg=AIMessage(content="",tool_calls=[{"name":"fetch","args":{"value":i%UNIQUE},"id":str(i)}])
        t=time.perf_counter(); node.invoke({"messages":[msg]}); samples.append((time.perf_counter()-t)*1000)
    return report("langgraph_toolnode_"+mode,time.perf_counter()-start,calls,samples)

async def main():
    shutil.rmtree("bench_out/harness_path_cache", ignore_errors=True)
    results=[]
    for mode in ("raw","cold","hot"):
        results.append(await openai_path(mode)); results.append(langgraph_path(mode))
    by_path={item["path"]:item for item in results}; comparisons=[]
    for harness, prefix in (("openai_agents_function","openai_agents_function"),("langgraph_toolnode","langgraph_toolnode")):
        raw=by_path[prefix+"_raw"]
        for mode in ("cold","hot"):
            item=by_path[prefix+"_"+mode]
            comparisons.append({"harness":harness,"mode":mode,
                "underlying_execution_reduction_pct":round((1-item["underlying_executions"]/raw["underlying_executions"])*100,2),
                "throughput_change_pct":round((item["ops_s"]/raw["ops_s"]-1)*100,2),
                "p95_latency_change_pct":round((item["p95_ms"]/raw["p95_ms"]-1)*100,2),
                "wall_time_change_pct":round((item["wall_ms"]/raw["wall_ms"]-1)*100,2)})
    output={"methodology":{"requests_per_path":N,"unique_arguments":UNIQUE,"tool":"deterministic local Python function","note":"percentages compare each harness mode with its own raw path"},"results":results,"comparison_vs_raw":comparisons}
    print(json.dumps(output,ensure_ascii=False,indent=2))
    open("bench_out/harness_path_benchmark.json","w",encoding="utf8").write(json.dumps(output,ensure_ascii=False,indent=2))
if __name__=="__main__": asyncio.run(main())
