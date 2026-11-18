"""Private stdio MCP bridge. Only the host's approved observations are exposed."""
from _bootstrap import ROOT
import asyncio,json,sys,time,uuid
from pathlib import Path
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool,ToolAnnotations,TextContent,ImageContent

directory=Path(sys.argv[1]);server=Server('active_reconstruction')
from harness.tool_schema import tools_for_packet
packet=json.loads((directory/'input.json').read_text())
TOOLS=[Tool(**vars(t)) for t in tools_for_packet(packet)]

@server.list_tools()
async def list_tools():return TOOLS

@server.call_tool()
async def call_tool(name,arguments):
    if name not in {t.name for t in TOOLS}:raise ValueError('Tool unavailable in this input contract')
    request_id=uuid.uuid4().hex
    target=directory/'requests'/(request_id+'.json');temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps({'name':name,'arguments':arguments or {}}));temporary.replace(target)
    response=directory/'responses'/(request_id+'.json');deadline=time.monotonic()+1000
    while not response.exists():
        if time.monotonic()>deadline:raise TimeoutError('Executor tool response timeout')
        await asyncio.sleep(.1)
    value=json.loads(response.read_text());images=value.pop('_images',[])
    result=[TextContent(type='text',text=json.dumps(value))]
    result.extend(ImageContent(type='image',data=data,mimeType='image/png') for data in images)
    return result

async def main():
    async with stdio_server() as (read,write):
        await server.run(read,write,server.create_initialization_options())

if __name__=='__main__':asyncio.run(main())
