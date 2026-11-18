"""Offline geometry, mesh structure and an explicitly adapted Procedura-style judge."""
from _bootstrap import ROOT
import argparse,base64,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image,ImageDraw
from evaluation.mesh_topology import topology
from evaluate_triangle_distance import metrics


def hard_surface(mesh):
    mesh=mesh.copy();mesh.merge_vertices(merge_tex=True,merge_norm=True)
    angles=mesh.face_adjacency_angles
    lengths=np.linalg.norm(np.diff(mesh.vertices[mesh.face_adjacency_edges],axis=1)[:,0],axis=1)
    return dict(shrp60_mm=float(lengths[angles>np.pi/3].sum()*1000),
        dih95_deg=float(np.degrees(np.percentile(angles,95))) if len(angles) else None,
        topology=topology(mesh),scope='Metric shipped geometry after merging coordinate-identical UV seam vertices; raw edge lengths are scale dependent and noise can increase them. Not an accuracy score.')


def normalized_scores(result):
    if result.get('unassessable') is not False:return None
    keys=('geometry','aesthetics','semantics')
    if any(type(result.get(k)) is not int or not 1<=result[k]<=10 for k in keys):
        raise ValueError('Judge returned invalid axis scores')
    normalized={k:(result[k]-1)/9 for k in keys}
    return dict(normalized,overall=sum(normalized.values())/3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--description',required=True)
    p.add_argument('--judge',action='store_true',help='One paid Sol/medium request using the frozen adapted rubric')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    mesh=trimesh.load(a.mesh,force='mesh',process=False);gt=trimesh.load(a.reference,force='mesh',process=False)
    digest=hashlib.sha256(a.mesh.read_bytes()).hexdigest()
    result=dict(mesh_sha256=digest,reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        surface=metrics(mesh,gt,n=10000),prediction_edges=hard_surface(mesh),reference_edges=hard_surface(gt),
        full_asset_acceptance_assessed=False,GT_used_for_generation=False)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    render=out/'gray_views'
    blender='/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'
    with (out/'render.log').open('w') as log:
        subprocess.run([blender,'-b','--threads','4','--python-exit-code','2','--python',
            str(ROOT/'scripts/blender_render_mesh_judge.py'),'--','--mesh',str(a.mesh.resolve()),'--output',str(render)],
            stdout=log,stderr=log,check=True,timeout=300)
    canvas=Image.new('RGB',(1536,1080),'white');draw=ImageDraw.Draw(canvas)
    draw.text((10,8),'Candidate '+digest[:16]+' / fixed gray-clay views',fill='black')
    for i in range(6):canvas.paste(Image.open(render/f'view_{i}.png'),((i%3)*512,32+(i//3)*520))
    canvas.save(out/'gray_views.jpg',quality=94)
    if not a.judge:return
    from policy.agent_gateway import AgentConfig
    from runtime.request_budget import request_json
    from runtime.response_protocol import normalize_response
    config=AgentConfig.from_env('reconstruction')
    if config.model not in ('gpt-6-sol','gpt-5.6-sol'):raise ValueError('Only authorized Sol model allowed')
    rubric=(ROOT/'prompts/engineering_asset_judge.txt').read_text()
    (out/'judge_protocol.json').write_text(json.dumps(dict(
        protocol='Procedura-inspired adapted judge, NOT exact original reproduction',
        rubric=rubric,rubric_sha256=hashlib.sha256(rubric.encode()).hexdigest(),
        model=config.model,effort=config.reasoning_effort,description=a.description,
        method_identity_hidden=True,GT_or_reference_photos_shown=False,
        normalization='clamp((v-1)/9); overall is mean of three axes',
        geometry_normalized_for_render_only=True,
        limitations='Different judge and reconstructed rubric; same-model preference possible. No metric precision, completeness or edit success can be inferred.'),indent=2))
    body={'model':config.model,'reasoning':{'effort':config.reasoning_effort},'max_output_tokens':1500,
          'input':[{'role':'user','content':[{'type':'input_text','text':rubric+'\nObject description: '+a.description},
            {'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode((out/'gray_views.jpg').read_bytes()).decode()}]}]}
    response=request_json(out,'engineering_blind_judge',config.base_url.rstrip('/')+'/responses',body,
        {'Authorization':'Bearer '+config.api_key,'Content-Type':'application/json'},180)
    payload=normalize_response(response)
    text='\n'.join(block['text'] for item in payload['output'] for block in item.get('content',[])
                   if block.get('type')=='output_text')
    if not text:raise ValueError('No judge response text')
    (out/'judge_response.txt').write_text(text)
    text=text.strip()
    if text.startswith('```'):text='\n'.join(text.splitlines()[1:-1])
    judged=json.loads(text)
    (out/'judge.json').write_text(json.dumps(dict(raw=judged,normalized=normalized_scores(judged)),indent=2))


if __name__=='__main__':main()
