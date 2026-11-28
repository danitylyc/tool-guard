import asyncio,json,os,sys,time
from agents.mcp import MCPServerStdio
from smolagents import Tool
from tool_guard import ToolGuard,wrap_smol_tool
N,U=10_000,1_000
def stat(name,t,c): return {"path":name,"requests":N,"underlying_executions":c[0],"wall_ms":round(t*1000,2),"ops_s":round(N/t,2)}
def smol(mode):
 c=[0]
 def base(v): c[0]+=1; return f'v={v};'+ 'x'*512
 fn=base if mode=='raw' else ToolGuard(base,name='smol',cache_dir=f'bench_out/harness_path_cache/smol_{mode}',max_output_tokens=100)
 if mode=='hot':
  for i in range(U): fn(i)
  c[0]=0
 class T(Tool):
  name='fetch'; description='fetch'; inputs={'v':{'type':'integer','description':'id'}}; output_type='string'
  def forward(self,v:int): return fn(v)
 tool=T() if mode=='raw' else wrap_smol_tool(T(),cache_dir=f'bench_out/harness_path_cache/smol_wrap_{mode}',max_output_tokens=100)
 t=time.perf_counter()
 for i in range(N): tool(v=i%U)
 return stat('smolagents_'+mode,time.perf_counter()-t,c)
async def mcp(mode):
 env=dict(os.environ); env['TOOLGUARD_BENCH_MODE']=mode; env['TOOLGUARD_BENCH_CACHE']=os.path.abspath(f'bench_out/harness_path_cache/mcp_{mode}')
 params={'command':sys.executable,'args':[os.path.abspath('harness_mcp_server.py')],'cwd':os.getcwd(),'env':env}
 async with MCPServerStdio(params) as server:
  await server.list_tools()
  if mode=='hot':
   for i in range(U): await server.call_tool('fetch',{'value':i})
  t=time.perf_counter()
  for i in range(N): await server.call_tool('fetch',{'value':i%U})
  return {'path':'openai_agents_mcp_stdio_'+mode,'requests':N,'wall_ms':round((time.perf_counter()-t)*1000,2),'ops_s':round(N/(time.perf_counter()-t),2)}
async def main():
 out=[]
 for mode in ('raw','cold','hot'): out += [smol(mode),await mcp(mode)]
 print(json.dumps(out,indent=2)); open('bench_out/mcp_smol_benchmark.json','w').write(json.dumps(out,indent=2))
asyncio.run(main())
