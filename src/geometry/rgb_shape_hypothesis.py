"""Ask the selected API model which visible low-texture shape prior is justified."""
import base64,hashlib,io,json,time,urllib.request,urllib.error
from pathlib import Path
import numpy as np
from PIL import Image
from policy.agent_gateway import AgentConfig,AgentAPIError
from runtime.response_protocol import ResponseServiceError,normalize_response,service_attempts,is_transient_service_error,service_retry_exhausted,wait_for_service_retry


def assess_cuboid(records,masks,output,call):
    cfg=AgentConfig.from_env('perception');content=[{'type':'input_text','text':'Assess the visible TARGET shape in these RGB crops. Select cuboid ONLY if the complete visible target is one rigid rectangular box resting on one planar face: straight edges, rectangular planar faces, consistent across views, no visible rounded parts, holes, protruding parts or multiple assembled solids. Otherwise select unknown. This is a hypothesis about visible shape, not certification of hidden faces. Do not estimate dimensions or 3D pose. Report camera IDs where robot occlusion makes the silhouette incomplete.'}]
    ids=[];manifest=[]
    for r,m in zip(records,masks):
        if np.sum(m)<80:continue
        name=str(r['step'])+'_'+r['camera'];ids.append(name);y,x=np.where(m);im=Image.open(r['rgb']).convert('RGB');crop=(max(0,int(x.min())-24),max(0,int(y.min())-24),min(im.width,int(x.max())+25),min(im.height,int(y.max())+25));im=im.crop(crop);im.thumbnail((768,768));buffer=io.BytesIO();im.save(buffer,format='PNG')
        content.extend([{'type':'input_text','text':'View '+name},{'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()}]);manifest.append({'view':name,'rgb':r['rgb'],'sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),'crop_xyxy':crop})
    fields={'hypothesis':{'type':'string','enum':['cuboid','unknown']},'visible_evidence':{'type':'string'},'robot_occluded_views':{'type':'array','items':{'type':'string','enum':ids}}}
    tool={'type':'function','name':'report_shape_hypothesis','description':'A visible shape hypothesis only, no dimensions or hidden geometry.','strict':True,'parameters':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}
    body={'model':cfg.model,'reasoning':{'effort':cfg.reasoning_effort},'store':False,'input':[{'role':'user','content':content}],'tools':[tool],'tool_choice':{'type':'function','name':'report_shape_hypothesis'},'parallel_tool_calls':False}
    event={'call':call,'role':'RGB_shape_hypothesis','model':cfg.model,'reasoning_effort':cfg.reasoning_effort,'image_count':len(ids),'transport_attempts':[]};start=time.monotonic();invalid=0
    try:
        for attempt in service_attempts():
            try:
                req=urllib.request.Request(cfg.base_url.rstrip('/')+'/responses',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+cfg.api_key},method='POST')
                from runtime.request_budget import request_json
                payload=normalize_response(request_json(Path(output),'RGB_shape_hypothesis',req.full_url,body,dict(req.header_items()),cfg.timeout_s))
                calls=[x for x in payload.get('output',[]) if x.get('type')=='function_call'];assert len(calls)==1 and calls[0]['name']=='report_shape_hypothesis'
                answer=json.loads(calls[0]['arguments']);assert set(answer)==set(fields) and answer['hypothesis'] in ['cuboid','unknown'] and isinstance(answer['visible_evidence'],str) and isinstance(answer['robot_occluded_views'],list) and set(answer['robot_occluded_views'])<=set(ids)
                event['transport_attempts'].append({'attempt':attempt+1,'status':'valid'});break
            except (urllib.error.URLError,TimeoutError,ConnectionError,ValueError,KeyError,TypeError,AssertionError,ResponseServiceError) as error:
                event['transport_attempts'].append({'attempt':attempt+1,'status':'failed','error_type':type(error).__name__})
                if is_transient_service_error(error):
                    if service_retry_exhausted(attempt):raise
                    wait_for_service_retry(error,attempt);continue
                invalid+=1
                if invalid>=3:raise
                time.sleep(2)
        event.update(status='valid',response_id=payload.get('id'),response_model=payload.get('model'),usage=payload.get('usage'))
        report={'answer':answer,'inputs':manifest,'GT_read':False,'sensor_depth_used':False,'model':cfg.model,'reasoning_effort':cfg.reasoning_effort};(Path(output)/'vision'/f'shape_hypothesis_{call:02d}.json').write_text(json.dumps(report,indent=2));return report
    except Exception as error:
        event.update(status='failed',error_type=type(error).__name__);raise AgentAPIError('RGB shape assessment failed: '+type(error).__name__) from None
    finally:
        event['elapsed_s']=time.monotonic()-start
        with (Path(output)/'perception_api.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
