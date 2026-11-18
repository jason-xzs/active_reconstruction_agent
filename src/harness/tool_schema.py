"""Shared model-facing tool schemas for Codex MCP and CaP adapters."""
from copy import deepcopy
from dataclasses import dataclass

@dataclass
class Tool:
    name: str
    description: str
    inputSchema: dict
    annotations: dict | None = None

def schema(properties,required=()):return {'type':'object','properties':properties,'required':list(required),'additionalProperties':False}
text={'type':'string'};integer={'type':'integer'}
point={'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
component_polygons={'type':'array','maxItems':12,'items':{'type':'array','items':point,'minItems':3,'maxItems':40}}
component_view=schema({'view_id':integer,'box_xyxy_1000':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
    'positive_points_1000':{'type':'array','items':point,'minItems':1,'maxItems':3},
    'negative_points_1000':{'type':'array','items':point,'maxItems':5},
    'include_polygons_xy_1000':component_polygons,'exclude_polygons_xy_1000':component_polygons},
    ('view_id','box_xyxy_1000','positive_points_1000','negative_points_1000'))
component=schema({'name':text,'description':text,'evidence_status':{'enum':['observed','inferred','ambiguous']},
    'exclude_component_names':{'type':'array','items':text,'maxItems':24,'description':'Explicitly subtract these other components from this component in shared views, e.g. exclude visible pegs from a broad frame region. No automatic small-region precedence.'},
    'views':{'type':'array','items':component_view,'minItems':1}},('name','description','views'))
BASE_TOOLS=[
    Tool(name='inspect_capture_mask',description='Inspect raw source RGB and current retained mask in identical enlarged crops with full-image coordinate bounds. Use to locate robot/background pixels that remain after SAM prompting.',inputSchema=schema({'view_id':integer},('view_id',))),
    Tool(name='exclude_capture_region',description='Exactly subtract YOUR polygon around clearly visible robot/background from a saved mask. Use inspect_capture_mask first. Coordinates are 0..1000 in the full original image. This bypasses uncertain SAM output, preserves raw RGB-D and old masks, and requires rebuilding.',inputSchema=schema({'view_id':integer,'polygon_xy_1000':{'type':'array','items':point,'minItems':3,'maxItems':20},'reason':text},('view_id','polygon_xy_1000','reason'))),
    Tool(name='inspect_components',description='Inspect actual exported component identities against their original photos and hypothesis masks. Use after group_components. Shows native evidence cards, not an independent acceptance score.',inputSchema=schema({'component_names':{'type':'array','items':text,'minItems':1,'maxItems':4}},('component_names',))),
    Tool(name='revise_capture_mask',description='Correct robot/background leakage in an acquired reconstruction mask using new image prompts. inspect_view first for full-image coordinates. Preserves the raw photo/depth and original mask; no movement or additional photo count. Reconstruct afterward.',inputSchema=schema({'view_id':integer,'box_xyxy_1000':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},'positive_points_1000':{'type':'array','items':point,'minItems':1,'maxItems':3},'negative_points_1000':{'type':'array','items':point,'maxItems':5},'reason':text},('view_id','box_xyxy_1000','positive_points_1000','negative_points_1000','reason'))),
    Tool(name='inspect_grasp_evidence',description='Review actual pre-closure and current top/left RGB with robot states before judging held. No camera calibration, target position or physics truth.',inputSchema=schema({})),
    Tool(name='capture_views',description='Save current top/right RGB-D using YOUR image-only target prompts; no camera extrinsics. Segmentation does not move the robot.',inputSchema=schema({'views':{'type':'array','minItems':1,'maxItems':2,'items':schema({'camera':{'enum':['top','wrist_right']},'box_xyxy_1000':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},'positive_points_1000':{'type':'array','items':point,'minItems':1,'maxItems':3},'negative_points_1000':{'type':'array','items':point,'maxItems':5}},('camera','box_xyxy_1000','positive_points_1000','negative_points_1000'))},'reason':text},('views','reason'))),
    Tool(name='inspect_depth_many',description='Batch 1..8 agent-selected image pixels in one call (e.g. object and both fingers). Returns raw camera-Z only; no extrinsics or world target coordinates. Prefer this to serial pixel queries.',inputSchema=schema({'samples':{'type':'array','minItems':1,'maxItems':8,'items':schema({'camera':{'enum':['top','wrist_left']},'pixel_xy_1000':point},('camera','pixel_xy_1000'))}},('samples',))),
    Tool(name='inspect_depth',description='At your chosen RGB pixel, inspect camera-Z depth in metres. No target localization, camera extrinsics or world XYZ. Available only in the unknown-extrinsic RGB/depth control context.',inputSchema=schema({'camera':{'enum':['top','wrist_left']},'pixel_xy_1000':point},('camera','pixel_xy_1000'))),
    Tool(name='observe',description='Read current approved camera images and measured robot state, including state/configuration versions.',inputSchema=schema({})),
    Tool(name='memory',description='Read robot configuration, calibrated limits, actual motion feedback and recent task evidence.',inputSchema=schema({})),
    Tool(name='execute_control',description='Submit a short Python control program using documented primitives. End only on end_turn_now=true. On error no action was submitted: correct the code within this turn. Submitted status is NOT execution success.',inputSchema=schema({'code':text,'state_version':integer,'configuration_sha256':text},('code','state_version','configuration_sha256'))),
    Tool(name='reconstruct',description='Fuse only currently acquired registered RGB-D into a new editable textured asset; no language-model subcall or GT. Inspect it afterward.',inputSchema=schema({'voxel_m':{'type':'number'}})),
    Tool(name='inspect_asset',description='Read the latest asset statistics and matching acquired-photo/render pairs. No GT or whole-object success label.',inputSchema=schema({})),
    Tool(name='compare_asset_versions',description='Compare two completed versions listed by inspect_asset against identical raw photos and measured depths, with same-crop A/B renders and paired pixel errors. Shows each candidate with its estimated poses, no GT or automatic winner. Compare before retaining an edit or restoring a version.',inputSchema=schema({'first':text,'second':text},('first','second'))),
    Tool(name='restore_asset_version',description='Restore a completed exported version listed by inspect_asset after an ineffective or harmful edit. Use restore_masks=true to restore that version\'s masks too, only if all acquired RGB-D photos remain identical; new photos cannot be discarded. All candidates remain archived. Inspect afterward; the edit budget is not reset.',inputSchema=schema({'version':text,'reason':text,'restore_masks':{'type':'boolean'}},('version','reason'))),
    Tool(name='inspect_view',description='Read a full acquired image and native foreground pixel dimensions before selecting a detail. Coordinates refer to the full image.',inputSchema=schema({'view_id':integer},('view_id',))),
    Tool(name='select_detail',description='Bind a chosen visible material pixel to measured RGB-D. No movement. Use returned target_id in observe_detail through execute_control.',inputSchema=schema({'view_id':integer,'pixel_xy_1000':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2},'reason':text},('view_id','pixel_xy_1000','reason'))),
    Tool(name='edit_asset',description='Execute top-level Blender Python on the retained asset and inspect afterward. inspect_asset documents the texture helper. appearance/grouping must preserve geometry; geometry must change it.',inputSchema=schema({'code':text,'reason':text,'stage':{'enum':['geometry','appearance','grouping']}},('code','reason','stage'))),
    Tool(name='group_components',description='Partition existing measured triangles from YOUR meaningful visible-component hypotheses. Use 0..1000 coordinates in full inspect_view images, never review crops. Give complementary visible seeds with stable identities across views. When SAM leaks onto neighbors or misses a shaft, include_polygons_xy_1000 supplies an exact union of visible regions instead of SAM; exclude_polygons_xy_1000 cuts holes/neighbors. Empty/omitted inclusions retain SAM. Original foreground/depth/visibility still apply. No model subcall; geometry, UVs and materials retained. Inspect afterward; this is not independent part acceptance.',inputSchema=schema({'parts':{'type':'array','items':component,'minItems':1,'maxItems':24},'uncertainty':text},('parts','uncertainty'))),
    Tool(name='record_review',description='Review the inspected asset. acquire requires target_region and returns refreshed checked views without moving. finish ends the turn immediately. Not independent asset acceptance.',inputSchema=schema({'defects':{'type':'array','items':text},'next_action':{'enum':['acquire','edit','finish']},'reason':text,'target_region':{'enum':['any','initial_minus_z']}},('defects','next_action','reason'))),
    Tool(name='save_lesson',description='Save an episode-local diagnostic hypothesis tied to an actual tool event. Does not certify a reusable skill.',inputSchema=schema({'name':text,'diagnosis':text,'evidence_sequence':integer},('name','diagnosis','evidence_sequence'))),
    Tool(name='finish',description='End after reviewing the current asset. Set incomplete=true to report an observed unrecoverable acquisition/modeling failure, including when no asset exists; this cannot count as workflow success. End this turn immediately afterward.',inputSchema=schema({'reason':text,'incomplete':{'type':'boolean'}},('reason',))),
]
for tool in BASE_TOOLS:
    tool.annotations=dict(readOnlyHint=tool.name in ('observe','memory','inspect_asset','compare_asset_versions'),
        destructiveHint=False,openWorldHint=False)


def tools_for_packet(packet):
    TOOLS=deepcopy(BASE_TOOLS)
    if packet.get('observation',{}).get('phase')=='rgb_control':
        names={'observe','memory','execute_control','save_lesson'}
        if packet.get('purpose')=='manipulation':names.add('inspect_grasp_evidence')
        if packet['observation'].get('depth_inspection_available'):names.add('inspect_depth_many')
        if packet.get('purpose')=='reconstruction':
            names.update(('capture_views','revise_capture_mask','inspect_capture_mask','exclude_capture_region','reconstruct','inspect_asset','compare_asset_versions','restore_asset_version','inspect_view','inspect_components','group_components','edit_asset','record_review','finish'))
        TOOLS=[t for t in TOOLS if t.name in names]
        if packet['observation'].get('task_stage')=='fixed_reconstruction':
            TOOLS=[t for t in TOOLS if t.name not in ('capture_views','execute_control','inspect_depth_many')]
        next(t for t in TOOLS if t.name=='memory').description='Robot configuration, proprioception and RGB action feedback; no camera calibration or target geometry.'
        for t in TOOLS:
            if t.name=='inspect_depth_many':
                t.inputSchema['properties']['samples']['items']['properties']['camera']['enum']=(
                    ['top','wrist_right'] if packet.get('purpose')=='reconstruction' else ['top','wrist_left'])
            if t.name=='reconstruct':
                t.description='Estimate poses and fuse saved RGB-D. For identical photos, preserve previous estimated poses and fused view set by default. voxel_m controls actual surface resolution (0.00025..0.002 m; initially 0.001, otherwise retained). When a clearly observed thin feature is lost in fusion, 0.0005 can recover detail at increased mesh cost; it does not fix missing observations or bad poses. Set reestimate_poses=true only to explicitly re-estimate disputed poses. New photos always require new pose inference. Inspect and compare completed candidates; no GT.'
                t.inputSchema['properties']['voxel_m'].update(minimum=.00025,maximum=.002)
                t.inputSchema['properties']['reestimate_poses']={'type':'boolean'}
            if t.name=='edit_asset':t.description='Run bounded Blender Python on the current measured scene. Mesh objects and their estimated-frame bounds are listed by inspect_asset. Preserve observed geometry unless evidence supports a change; label inferred completion. Unlinked material base colors export to PLY; linked shaders require an explicit vertex-color bake. Inspect afterward.'
            if t.name=='record_review':t.description='Review the current inspected asset and select acquire, edit, or finish with explicit remaining defects. This does not independently certify asset quality.'
    
    else:
        TOOLS=[t for t in TOOLS if t.name not in ('inspect_grasp_evidence','capture_views','inspect_depth_many','inspect_depth','inspect_components','inspect_capture_mask','exclude_capture_region','restore_asset_version','compare_asset_versions')]
    return TOOLS
