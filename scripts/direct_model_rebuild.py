"""Image -> complete Blender program -> fixed-camera render, append-only Responses.
No target mesh/GT enters generation. This is a measured direct-code ablation.
"""
import argparse,base64,copy,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from policy.viga_adapter import validate_scene_code,ASSET_FILES,replayable_output
from policy.visual_context import model_context_image
from runtime.request_budget import request_json
from runtime.credentials import astra_key
from runtime.response_protocol import normalize_response
from PIL import Image,ImageDraw
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,required=True,help='Frozen calibrated run containing inputs/cameras.json and RGB')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--rounds',type=int,default=3)
parser.add_argument('--step',type=int,help=argparse.SUPPRESS)
parser.add_argument('--task',default='Reconstruct the specific target object shown in the acquired RGB views as an editable Blender asset.')
parser.add_argument('--feedback',default='')
parser.add_argument('--edit-checkpoint',action='store_true',help='Edit the supplied accepted scene, preserving unrelated parts; no reconstruction from empty')
parser.add_argument('--views',type=int,help='First N calibrated views for generation; remaining views stay held out')
parser.add_argument('--proposal-code',type=Path,help='Explicit local edit proposal, zero API; only with --edit-checkpoint and one round')
parser.add_argument('--reuse-render',action='store_true');parser.add_argument('--render-only',action='store_true')
a=parser.parse_args()
OUT=a.output.resolve();SOURCE=a.source.resolve()
if not 1<=a.rounds<=6:parser.error('--rounds must be 1..6')
if a.proposal_code and (not a.edit_checkpoint or a.rounds!=1):parser.error('Local proposal needs one checkpoint-edit round')
if SOURCE==OUT:parser.error('Use a separate output to preserve the source')
if a.step is None:
 if a.render_only or a.reuse_render:parser.error('Render replay requires an explicit --step')
 state=SOURCE/'status.json'
 if state.exists() and json.loads(state.read_text()).get('state') in ('running','queued','waiting_retry','waiting_key'):
  parser.error('Freeze the source capture before reconstruction')
 if OUT.exists() and any(OUT.iterdir()):parser.error('Output must be empty; use --step for an explicit resume')
 for step in range(a.rounds):
  result=subprocess.run([sys.executable,__file__,'--source',str(SOURCE),'--output',str(OUT),'--step',str(step),'--rounds',str(a.rounds),
                         '--task',a.task,'--feedback',a.feedback]+(['--edit-checkpoint'] if a.edit_checkpoint else [])+
                         (['--views',str(a.views)] if a.views is not None else [])+
                         (['--proposal-code',str(a.proposal_code.resolve())] if a.proposal_code else []))
  if result.returncode:
   path=OUT/'metadata.json';metadata=json.loads(path.read_text()) if path.exists() else {}
   metadata.update(episode_status='stopped',quality_accepted=False,failed_step=step,child_exit_code=result.returncode,
                   stop_reason='Modeling process stopped; inspect agent_state and the shared budget ledger')
   OUT.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(metadata,indent=2))
   raise SystemExit(result.returncode)
 reports=[json.loads(p.read_text()) for p in (OUT/'agent_state').glob('direct_step_*.json')]
 metadata=json.loads((OUT/'metadata.json').read_text())
 metadata.update(episode_status='completed' if any(r.get('executed') for r in reports) else 'failed',
                 quality_accepted=False,scope='Fixed-RGB code modeling comparison, not a new physical robot episode')
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
 raise SystemExit(0 if metadata['episode_status']=='completed' else 2)
OUT.mkdir(parents=True,exist_ok=True);EXP=OUT/'agent_state';EXP.mkdir(exist_ok=True)
inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
import shutil
if a.step==0:
 for f in (SOURCE/'inputs').iterdir():
  if f.is_file():shutil.copy2(f,inputs/f.name)
 for f in inputs.glob('direct_references_*.png'):f.unlink()
 c=json.loads((inputs/'cameras.json').read_text())
 if a.views is not None:
  if not 2<=a.views<=len(c['views']):raise ValueError('Invalid generation view count')
  heldout_ids=[v['id'] for v in c['views'][a.views:]];c['views']=c['views'][:a.views]
 else:heldout_ids=[]
 if not 2<=len(c['views'])<=8 or [v['id'] for v in c['views']]!=list(range(len(c['views']))):
  raise ValueError('This entry requires 2..8 prepared calibrated views with contiguous IDs')
 for k in ('retained_scene','measurement_mesh','edit_contract','previous_code_is_context','task_instruction','independent_gray_review_enabled'):
  c.pop(k,None)
 c.update(solid_tools=False,constant_color_fastpath=True,appearance_mode='authored',geometry_diagnostics=True,texture_quality='gutters')
 if a.edit_checkpoint:
  if not (SOURCE/'scene.blend').is_file():raise ValueError('Edit requires a completed Blender checkpoint')
  shutil.copy2(SOURCE/'scene.blend',inputs/'prior_scene.blend')
  c.update(solid_tools=True,retained_scene={'filename':'prior_scene.blend','sha256':hashlib.sha256((inputs/'prior_scene.blend').read_bytes()).hexdigest()},
           edit_contract={'stage':'geometry','require_geometry_change':True})
 c['input_protocol']='Direct RGB code ablation. Prepared acquired RGB views, masks for evaluation only, calibrated visual object frame, no prior mesh or simulator truth.'
 if a.edit_checkpoint:c['input_protocol']='Frozen RGB and accepted generated scene; incremental local edits. No target CAD, evaluation images, metrics or true part inventory supplied.'
 (inputs/'cameras.json').write_text(json.dumps(c,indent=2))
 cell_w=max(v['width'] for v in c['views']);cell_h=max(v['height'] for v in c['views'])
 for group in range((len(c['views'])+3)//4):
  canvas=Image.new('RGB',(2*cell_w,2*(cell_h+24)),'white');draw=ImageDraw.Draw(canvas)
  for j,v in enumerate(c['views'][group*4:group*4+4]):
   p=model_context_image(OUT,v,c);im=Image.open(p).convert('RGB');assert im.size==(v['width'],v['height'])
   x=(j%2)*cell_w;y=(j//2)*(cell_h+24);canvas.paste(im,(x,y+24));draw.text((x+5,y+5),f"RGB view {v['id']} / {v['phase']}",fill='black')
  canvas.save(inputs/f'direct_references_{group}.png')
 compact={k:c[k] for k in ('coordinate_system','observed_initial_envelope') if k in c}
 compact['views']=[{k:v[k] for k in ('id','phase','intrinsics','camera_position_object','camera_rotation_ros_to_object')} for v in c['views']]
 prompt=a.task+"""
Use submit_blender_program to build a COMPLETE Blender 4.5 program in an EMPTY scene each time. Inspect the actual calibrated gray and appearance renders before revising. Represent meaningful parts with short stable names, independent transforms and explicit parameters. You may replace full components, move them laterally and change topology. Preserve image-supported asymmetry; distinguish inferred completion from observed detail. Build a connected structural surface where appropriate; retain independent details and authored materials. First solve geometry/proportions, then detailed material and surface structure. Photographed color contains illumination, not intrinsic reflectance.
For mechanical assemblies, expose dimensions in a named parameter dictionary and actually use those parameters in every corresponding primitive/boolean. Avoid unused declared dimensions and duplicated hardcoded copies. Keep bore radius independently editable from outer radius, and preserve shared axes and mating interfaces. A good global silhouette does not certify a hole diameter or a fastener height.
Available imports: bpy, math, mathutils, random, numpy. No file/network/process access, load/save/export, lights/cameras/render operations or source asset. Convert curves to meshes. Set material.diffuse_color and Principled Base Color; portable images evaluate base color, while scene.blend retains full shaders. Use the supplied metric frame and calibrated views. Images are unchanged 320px cells in labeled contact sheets; calibration applies to each cell, not the sheet. Occluding robot parts are not target geometry; an occluded mask is not evidence of missing material.
"""+json.dumps(compact)
 prompt=prompt.replace('unchanged 320px cells',f'unchanged {cell_w}x{cell_h}px cells')
 extra=[]
 if a.edit_checkpoint:
  import trimesh
  current=trimesh.load(SOURCE/'mesh.obj',force='scene',process=False)
  inventory={name:{'bounds_m':mesh.bounds.tolist(),'vertices':len(mesh.vertices)} for name,mesh in current.geometry.items()}
  prompt=prompt.replace('a COMPLETE Blender 4.5 program in an EMPTY scene each time','an INCREMENTAL Blender 4.5 edit; each execution loads the SAME supplied accepted scene')
  prompt=prompt.replace('No file/network/process access, load/save/export, lights/cameras/render operations or source asset.','No file/network/process access, load/save/export or lights/cameras/render operations. The generated checkpoint is already loaded.')
  prompt+='\nPreserve existing supported parts and materials. Inspect the source RGB versus current gray renders. You may ADD a missing part, REPLACE an incorrect part, or change topology locally. Do not recreate the assembly. Identify each edited object and its image evidence. Actual export inventory: '+json.dumps(inventory)
  for v in c['views']:
   gray=SOURCE/'renders/geometry'/f"view_{v['id']}.png"
   if not gray.exists():continue
   panel=Image.new('RGB',(2*cell_w,cell_h+24),'white');draw=ImageDraw.Draw(panel)
   for j,(path,label) in enumerate([(inputs/v['image'],'Observed RGB'),(gray,'Current generated geometry')]):
    im=Image.open(path).convert('RGBA');panel.paste(im,(j*cell_w,24),im.getchannel('A'));draw.text((j*cell_w+4,4),f"{label}: view {v['id']}",fill='black')
   path=inputs/f'edit_evidence_{v["id"]}.png';panel.save(path);extra.append(path)
 def image(p):return {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()}
 history=[{'role':'user','content':[{'type':'input_text','text':prompt},*[image(p) for p in (extra or sorted(inputs.glob('direct_references_*.png')))]]}]
 (OUT/'metadata.json').write_text(json.dumps({'episode_status':'running','task':a.task,'source':str(SOURCE),'GT_used_for_generation':False,'robot_reexecuted':False,'method':'Astra direct complete-program from acquired RGB, no prior mesh; append-only full Responses output replay','model':'gpt-6-astra'},indent=2))
 meta=json.loads((OUT/'metadata.json').read_text());meta.update(edit_checkpoint=a.edit_checkpoint,heldout_view_ids=heldout_ids,
  input_protocol=json.loads((SOURCE/'inputs/cameras.json').read_text()).get('input_protocol',{}),
  source_observations_sha256=hashlib.sha256((SOURCE/'inputs/cameras.json').read_bytes()).hexdigest(),
  input_files_sha256={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.iterdir() if p.is_file()})
 if a.edit_checkpoint:meta.update(method='Astra incremental part addition/replacement from frozen RGB and generated checkpoint',source_scene_sha256=hashlib.sha256((inputs/'prior_scene.blend').read_bytes()).hexdigest())
 from runtime.generation_provenance import inherited_generation_provenance
 source_metadata=json.loads((SOURCE/'metadata.json').read_text()) if (SOURCE/'metadata.json').exists() else {}
 meta.update(inherited_generation_provenance(source_metadata))
 (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
else:history=json.loads((EXP/'direct_history.json').read_text())
if a.feedback:history.append({'role':'user','content':[{'type':'input_text','text':a.feedback}]})
schema={'type':'function','name':'submit_blender_program','description':'Execute a COMPLETE Blender program in an empty scene and return measured fixed-camera renders.','parameters':{'type':'object','properties':{'code':{'type':'string'},'summary':{'type':'string'},'inferred_regions':{'type':'array','items':{'type':'string'}}},'required':['code','summary','inferred_regions'],'additionalProperties':False},'strict':True}
body={'model':'gpt-6-astra','reasoning':{'effort':'high'},'input':replayable_output(history),'tools':[schema],'tool_choice':'required','parallel_tool_calls':False,'store':False,'include':['reasoning.encrypted_content'],'max_output_tokens':8192}
if a.proposal_code:
 proposal=a.proposal_code.read_text();validate_scene_code(proposal)
 response={'output':[{'type':'function_call','id':'local_edit_proposal','call_id':'local_edit_proposal',
  'name':'submit_blender_program','arguments':json.dumps({'code':proposal,'summary':'Explicit local proposal; not an API-generated edit.',
  'inferred_regions':['Added component is a geometric hypothesis; image evidence and held-out verification are required.']})}]}
 meta=json.loads((OUT/'metadata.json').read_text());meta.update(model=None,API_calls=0,proposal_origin='explicit_local_code',
  proposal_sha256=hashlib.sha256(proposal.encode()).hexdigest(),method='Local part-edit proposal against accepted checkpoint, no API')
 (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
elif a.render_only:
 response=json.loads((EXP/f'direct_response_{a.step}.json').read_text())
 saved=json.loads((EXP/'direct_history.json').read_text());first=response['output'][0]['id'];start=next(i for i,m in enumerate(saved) if m.get('id')==first);history=saved[:start]
else:
 from openai import OpenAI
 from runtime.request_budget import RequestReservation
 from runtime.response_stream import terminal_response
 client=OpenAI(base_url='https://ai2robcowork.site/openai/v1',api_key=astra_key(),timeout=240,max_retries=0)
 events={}
 def progress(kind):
  events[kind]=events.get(kind,0)+1
  if sum(events.values())==1:print('SSE response started',flush=True)
  (EXP/f'direct_stream_{a.step}.json').write_text(json.dumps(events))
 with RequestReservation(OUT,'direct_modeling',body) as reservation:
  raw=terminal_response(client,body,progress);reservation.record(raw)
 response=normalize_response(raw.model_dump(exclude_none=True))
 (EXP/f'direct_response_{a.step}.json').write_text(json.dumps(response,indent=2))
# Preserve reasoning, message phases and calls verbatim, in their original order.
history.extend(response['output']);calls=[r for r in response['output'] if r['type']=='function_call'];assert len(calls)==1 and calls[0]['name']=='submit_blender_program'
call=calls[0];args=json.loads(call['arguments']);code=OUT/f'program_{a.step}.py';code.write_text(args['code'])
render=OUT/f'render_{a.step}';render.mkdir(exist_ok=a.render_only)
report={'step':a.step,'API_request_sent':not(a.render_only or a.proposal_code),'summary':args['summary'],'inferred_regions':args['inferred_regions'],'usage':response.get('usage'),'GT_read':False,'input_images':len(list(inputs.glob('direct_references_*.png'))) if a.step==0 else 'append-only source and prior actual renders'}
try:
 validate_scene_code(args['code'])
 env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))};env['LD_LIBRARY_PATH']=str(ROOT.parents[1]/'omnisugar/envs/isaac/lib');env['OPENBLAS_NUM_THREADS']='4';env['OMP_NUM_THREADS']='4'
 blender=ROOT.parents[1]/'omnisugar/software/blender-4.5.3-linux-x64/blender'
 with (render/'execution.log').open('a' if a.reuse_render else 'w') as log:
  result=subprocess.CompletedProcess([],0) if a.reuse_render else subprocess.run([str(blender),'--background','--factory-startup','--threads','4','--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(code.resolve()),str(render.resolve()),str((OUT/'scene.blend').resolve()),str((inputs/'cameras.json').resolve())],env=env,stdout=log,stderr=log,timeout=240)
 if result.returncode:raise RuntimeError((render/'execution.log').read_text()[-4000:])
 report['executed']=True
 # Observed masks are diagnostic, not GT. Preserve local part identity in renders.
 import numpy as np
 scores=[]
 for view in json.loads((inputs/'cameras.json').read_text())['views'][:2]:
  if not view.get('mask') or not (inputs/view['mask']).is_file() or view.get('phase')!='pregrasp':continue
  truth=np.asarray(Image.open(inputs/view['mask']).convert('L'))>127
  pred=np.asarray(Image.open(render/f"view_{view['id']}.png").getchannel('A'))>127
  scores.append(float((pred&truth).sum()/max((pred|truth).sum(),1)))
 report['clean_silhouette_iou']=scores
 for name in ASSET_FILES:
  if (OUT/name).exists():shutil.copy2(OUT/name,render/name)
 tooltext='Program executed. Clean-view silhouette IoU='+json.dumps(scores)+'. This is not full shape accuracy. Inspect the following source/geometry/appearance panels, then improve the actual complete program. Every subsequent execution starts empty. No target mesh/GT was read.'
except Exception as exc:
 report.update(executed=False,error_type=type(exc).__name__,error=str(exc)[:5000])
 previous=[json.loads(p.read_text()) for p in EXP.glob('direct_step_*.json')]
 accepted=[r for r in previous if r.get('executed')]
 if accepted:
  last=max(accepted,key=lambda r:r['step'])
  for name in ASSET_FILES:
   old=OUT/f"render_{last['step']}"/name
   if old.exists():shutil.copy2(old,OUT/name)
   else:(OUT/name).unlink(missing_ok=True)
 tooltext='Program failed; revise the COMPLETE program. '+report['error']
history.append({'type':'function_call_output','call_id':call['call_id'],'output':tooltext})
if report['executed']:
 feedback=[]
 for i in [i for i in (0,1,2,4) if i<len(json.loads((inputs/'cameras.json').read_text())['views'])]:
  v=json.loads((inputs/'cameras.json').read_text())['views'][i]
  width,height=v['width'],v['height'];panel=Image.new('RGB',(3*width,height+24),'white');d=ImageDraw.Draw(panel)
  for j,(p,label) in enumerate([(model_context_image(OUT,v,json.loads((inputs/'cameras.json').read_text())),'Acquired RGB'),(render/'geometry'/f'view_{i}.png','CURRENT geometry'),(render/f'view_{i}.png','CURRENT appearance')]):
   im=Image.open(p).convert('RGBA');panel.paste(im,(j*width,24),im.getchannel('A'));d.text((j*width+5,5),f'view {i}: {label}',fill='black')
  panel.save(render/f'feedback_{i}.png');feedback.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode((render/f'feedback_{i}.png').read_bytes()).decode()})
 history.append({'role':'user','content':[{'type':'input_text','text':'These are actual fixed-camera render comparisons. Read geometry independently from color. Identify biggest observed part/pose/shape mismatch and correct it, preserving supported details. Do not simply repeat the same model.'},*feedback]})
(EXP/'direct_history.json').write_text(json.dumps(history));(EXP/f'direct_step_{a.step}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
