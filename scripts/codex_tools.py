"""Private stdio MCP bridge. Only the host's approved observations are exposed."""
from _bootstrap import ROOT
import asyncio,json,sys,time,uuid
from pathlib import Path
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool,ToolAnnotations,TextContent,ImageContent

directory=Path(sys.argv[1]);server=Server('active_reconstruction')
def schema(properties,required=()):return {'type':'object','properties':properties,'required':list(required),'additionalProperties':False}
text={'type':'string'};integer={'type':'integer'}
point={'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
component_view=schema({'view_id':integer,'box_xyxy_1000':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
    'positive_points_1000':{'type':'array','items':point,'minItems':1,'maxItems':3},
    'negative_points_1000':{'type':'array','items':point,'maxItems':5}},
    ('view_id','box_xyxy_1000','positive_points_1000','negative_points_1000'))
component=schema({'name':text,'description':text,'views':{'type':'array','items':component_view,'minItems':1}},('name','description','views'))
TOOLS=[
    Tool(name='observe',description='Read current approved camera images and measured robot state, including state/configuration versions.',inputSchema=schema({})),
    Tool(name='memory',description='Read robot configuration, calibrated limits, actual motion feedback and recent task evidence.',inputSchema=schema({})),
    Tool(name='execute_control',description='Submit a short Python control program using documented primitives. End only on end_turn_now=true. On error no action was submitted: correct the code within this turn. Submitted status is NOT execution success.',inputSchema=schema({'code':text,'state_version':integer,'configuration_sha256':text},('code','state_version','configuration_sha256'))),
    Tool(name='reconstruct',description='Fuse only currently acquired registered RGB-D into a new editable textured asset; no language-model subcall or GT. Inspect it afterward.',inputSchema=schema({'voxel_m':{'type':'number'}})),
    Tool(name='inspect_asset',description='Read the latest asset statistics and matching acquired-photo/render pairs. No GT or whole-object success label.',inputSchema=schema({})),
    Tool(name='inspect_view',description='Read a full acquired image and native foreground pixel dimensions before selecting a detail. Coordinates refer to the full image.',inputSchema=schema({'view_id':integer},('view_id',))),
    Tool(name='select_detail',description='Bind a chosen visible material pixel to measured RGB-D. No movement. Use returned target_id in observe_detail through execute_control.',inputSchema=schema({'view_id':integer,'pixel_xy_1000':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2},'reason':text},('view_id','pixel_xy_1000','reason'))),
    Tool(name='edit_asset',description='Execute top-level Blender Python on the retained asset and inspect afterward. inspect_asset documents the texture helper. appearance/grouping must preserve geometry; geometry must change it.',inputSchema=schema({'code':text,'reason':text,'stage':{'enum':['geometry','appearance','grouping']}},('code','reason','stage'))),
    Tool(name='group_components',description='Partition existing measured triangles from YOUR physical-component hypotheses. Use 0..1000 coordinates in full inspect_view images, never review crops. Give complementary visible seeds for repeated instances separately; leave uncertainty explicit. Local SAM/depth only, no model subcall; geometry, UVs and materials retained. Inspect afterward; this is not independent part acceptance.',inputSchema=schema({'parts':{'type':'array','items':component,'minItems':1,'maxItems':24},'uncertainty':text},('parts','uncertainty'))),
    Tool(name='record_review',description='Review the inspected asset. acquire requires target_region and returns refreshed checked views without moving. finish ends the turn immediately. Not independent asset acceptance.',inputSchema=schema({'defects':{'type':'array','items':text},'next_action':{'enum':['acquire','edit','finish']},'reason':text,'target_region':{'enum':['any','initial_minus_z']}},('defects','next_action','reason'))),
    Tool(name='save_lesson',description='Save an episode-local diagnostic hypothesis tied to an actual tool event. Does not certify a reusable skill.',inputSchema=schema({'name':text,'diagnosis':text,'evidence_sequence':integer},('name','diagnosis','evidence_sequence'))),
    Tool(name='finish',description='End the episode after inspecting the current asset, or explicitly report incomplete with a reason. End this turn immediately afterward.',inputSchema=schema({'reason':text},('reason',))),
]
for tool in TOOLS:
    tool.annotations=ToolAnnotations(readOnlyHint=tool.name in ('observe','memory','inspect_asset'),
        destructiveHint=False,openWorldHint=False)

@server.list_tools()
async def list_tools():return TOOLS

@server.call_tool()
async def call_tool(name,arguments):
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
