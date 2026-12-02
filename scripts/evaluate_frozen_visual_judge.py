"""Offline, blinded P3D visual rubric on frozen predictions; never policy feedback.

Uses the pinned upstream rubric and clay renderer verbatim. The local adaptation
is a common metric camera rig for already rigid-aligned outputs and account CLI
as the judge transport/model. Scores are not the original paper's scores.
"""
from _bootstrap import ROOT
import argparse,ast,hashlib,json,math,os,random,re,subprocess,logging
from pathlib import Path
from types import SimpleNamespace
from typing import Optional,Union,List
import numpy as np
import trimesh

METHODS=('raw_tsdf','estimated_tsdf','viga','procedura','codex')
BLENDER='/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_cache_token(obj,method,mesh_digest,rig):
    return hashlib.sha256(json.dumps([obj,method,mesh_digest,rig],sort_keys=True).encode()).hexdigest()[:16]


def review_cache_key(prompt,images,schema,model,effort):
    return hashlib.sha256(json.dumps([prompt,images,schema,model,effort],sort_keys=True).encode()).hexdigest()


def existing_judgments(root):
    from jsonschema import validate,ValidationError
    cache={}
    for p in Path(root).rglob('score_inputs.json'):
        score=p.with_name('score.json')
        try:
            inputs=json.loads(p.read_text());value=json.loads(score.read_text())
            validate(value,inputs['schema'])
            key=review_cache_key(inputs['prompt'],[x['sha256'] for x in inputs['images']],inputs['schema'],inputs['model'],inputs['reasoning_effort'])
            cache.setdefault(key,score)
        except (ValueError,FileNotFoundError,KeyError,ValidationError):continue
    return cache


def upstream_judge(source):
    tree=ast.parse(source.read_text())
    names={'extract_json_object','_generate_text','judge_default_result','_normalize_image_list','llm_judge_score'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if len(tree.body)!=len(names):raise ValueError('Pinned upstream judge functions changed')
    namespace=dict(json=json,re=re,Path=Path,Union=Union,List=List,Optional=Optional,logger=logging.getLogger(__name__))
    exec(compile(tree,str(source),'exec'),namespace)
    return namespace['llm_judge_score']


def prepare(benchmark,out,sources,objects=None,methods=None,frozen_rigs=None):
    renderer=sources/'p3d_render_blender.py';rows=[]
    objects=objects or ('drill','clamp','assembly11');methods=methods or METHODS
    for obj in objects:
        case=benchmark/obj;selection=json.loads((case/'source_selection.json').read_text())
        paths={'reference':Path(selection['source'])/'gt_mesh.ply'}
        paths.update({m:case/'offline_evaluation'/f'{m}_aligned.ply' for m in methods})
        meshes={m:trimesh.load(p,force='mesh',process=False) for m,p in paths.items()}
        bounds=np.array([m.bounds for m in meshes.values()]);lo=bounds[:,0].min(0);hi=bounds[:,1].max(0)
        center=(lo+hi)/2;distance=np.linalg.norm(hi-lo)/2/math.sin(.3)*1.15
        rig=dict(center=center.tolist(),distance=float(distance),fov=.6,resolution=768,
            directions=[[30,45],[30,225],[-30,135],[-30,315]],renderer_sha256=digest(renderer))
        if frozen_rigs is not None:
            rig=dict(frozen_rigs[obj])
            if rig['renderer_sha256']!=digest(renderer) or rig['fov']!=.6 or rig['resolution']!=768:
                raise ValueError('Incompatible frozen visual evaluation rig')
            if rig['directions']!=[[30,45],[30,225],[-30,135],[-30,315]]:
                raise ValueError('Different frozen evaluation directions')
            center=np.asarray(rig['center'],dtype=float);distance=float(rig['distance'])
        case_out=out/obj;case_out.mkdir(parents=True,exist_ok=True)
        reference_images=None
        for method,mesh in meshes.items():
            token=render_cache_token(obj,method,digest(paths[method]),rig)
            folder=case_out/token;folder.mkdir(exist_ok=True)
            image_paths=[folder/f'view_{i:03d}.png' for i in range(4)]
            if not all(p.exists() for p in image_paths):
                np.savez(folder/'mesh.npz',vertices=np.asarray(mesh.vertices,dtype=np.float32),faces=np.asarray(mesh.faces,dtype=np.int32))
                views=[]
                for i,(elev,azim) in enumerate(((30,45),(30,225),(-30,135),(-30,315))):
                    if rig.get('poses'):
                        views.append(dict(rig['poses'][i],out=str(image_paths[i])))
                        continue
                    e,z=np.radians([elev,azim]);eye=center+distance*np.array([np.cos(e)*np.cos(z),np.cos(e)*np.sin(z),np.sin(e)])
                    forward=(center-eye)/distance;right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
                    views.append(dict(eye=eye.tolist(),center=center.tolist(),right=right.tolist(),up=up.tolist(),fwd=(-forward).tolist(),out=str(image_paths[i])))
                (folder/'views.json').write_text(json.dumps(views))
                command=[BLENDER,'--background','--factory-startup','--threads','4','--python-exit-code','1','--python',str(renderer),'--',str(folder/'mesh.npz'),str(folder),'0.6','768',str(folder/'views.json')]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.getenv('P3D_EVAL_GPU','1'),LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
                with (folder/'render.log').open('w') as log:subprocess.run(command,stdout=log,stderr=log,env=env,check=True,timeout=900)
            if method=='reference':reference_images=image_paths;continue
            # Millimetre size errors supplement the VLM's scale-free impression.
            reference=meshes['reference'];angles=mesh.face_adjacency_angles;edges=mesh.face_adjacency_edges
            lengths=np.linalg.norm(mesh.vertices[edges[:,0]]-mesh.vertices[edges[:,1]],axis=1)
            rows.append(dict(object=obj,method=method,blind_id=token,mesh=str(paths[method]),mesh_sha256=digest(paths[method]),
                render_rig=rig,
                images=[str(p) for p in image_paths],reference_images=[str(p) for p in reference_images],
                image_sha256={str(p):digest(p) for p in image_paths+reference_images},
                size_error_xyz_mm=(abs(mesh.extents-reference.extents)*1000).tolist(),
                sharp_edge_length_above_60deg_mm=float(lengths[angles>np.pi/3].sum()*1000),
                dihedral_p95_deg=float(np.percentile(np.degrees(angles),95)) if len(angles) else None))
            (out/'manifest.json').write_text(json.dumps(rows,indent=2))
            print('prepared',obj,method,flush=True)
    protocol=dict(rubric_source_sha256=digest(sources/'p3d_p3dbench_metrics_judge.py'),renderer_sha256=digest(renderer),
        renderer='Unmodified official P3D Blender clay script, 768px, 128 samples, four canonical directions',
        adaptation='Same metric camera center/distance per object across every frozen aligned method and GT; no scale fitting, no mesh repair, no component nudging',
        judge_model='gpt-6-sol',reasoning_effort='medium',authentication='chatgpt',
        render_rig_reused=frozen_rigs is not None,
        GT_evaluation_only=True,online_feedback_allowed=False,method_names_hidden=True,
        objects=list(objects),methods=list(methods),
        scope='Development objects, fixed photos. Different judge/model and camera fitting from published benchmark; one judge sample per asset, no statistical superiority claim. Gray-clay Aes is not color fidelity.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    return rows


def judge(rows,out,sources,reuse_cache=None):
    from harness.account_vision import account_json
    rubric=upstream_judge(sources/'p3d_p3dbench_metrics_judge.py')
    schema=dict(type='object',properties={k:dict(type='number',minimum=1,maximum=10) for k in ('geometry','semantic','aesthetics')},required=['geometry','semantic','aesthetics','reason'],additionalProperties=False)
    schema['properties']['reason']=dict(type='string')
    config=SimpleNamespace(model='gpt-6-sol',reasoning_effort='medium')
    order=list(rows);random.Random(72026).shuffle(order);results=[]
    for row in order:
        for p,h in row['image_sha256'].items():
            if digest(p)!=h:raise ValueError('Frozen render changed')
        folder=out/'judgments'/row['blind_id'];folder.mkdir(parents=True,exist_ok=True)
        class Client:
            def generate(self,prompt,images,**kwargs):
                if (folder/'score.json').exists():value=json.loads((folder/'score.json').read_text())
                else:
                    key=review_cache_key(prompt,[digest(p) for p in images],schema,config.model,config.reasoning_effort)
                    previous=(reuse_cache or {}).get(key)
                    if previous:
                        value=json.loads(previous.read_text())
                        (folder/'score.json').write_text(json.dumps(value,indent=2))
                        (folder/'score_reuse.json').write_text(json.dumps(dict(source=str(previous),same_prompt_images_schema_model=True,new_model_request=False),indent=2))
                    else:value=account_json(folder,'score',prompt,images,schema,config,GT_input=True)
                return SimpleNamespace(text=json.dumps(value))
        scored=rubric(Client(),row['images'],row['reference_images'],condition_text='',enable_semantic=True)
        if scored.get('error'):raise RuntimeError(scored['error'])
        normalized={k:(scored[k]-1)/9 for k in ('geometry','semantic','aesthetics')}
        if scored['semantic']<4 and scored['aesthetics']>3:raise ValueError('Judge violated upstream semantic/aesthetic gate')
        results.append(dict(object=row['object'],method=row['method'],blind_id=row['blind_id'],scores_1_10=scored,
            normalized=normalized,overall=float(np.mean(list(normalized.values()))),
            size_error_xyz_mm=row['size_error_xyz_mm'],mesh_sha256=row['mesh_sha256']))
        (out/'results.json').write_text(json.dumps(results,indent=2));print('judged',row['blind_id'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark',type=Path,default=ROOT/'experiments/uncalibrated_benchmark_v2')
    p.add_argument('--sources',type=Path,default=ROOT/'experiments/uncalibrated_loop_v7/sources');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--objects',nargs='+');p.add_argument('--methods',nargs='+',choices=METHODS)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--judge-only',action='store_true')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.judge_only:
        protocol=json.loads((out/'protocol.json').read_text())
        if digest(a.sources/'p3d_p3dbench_metrics_judge.py')!=protocol['rubric_source_sha256']:raise ValueError('Frozen rubric changed')
        rows=json.loads((out/'manifest.json').read_text())
        expected=len(protocol.get('objects',['drill','clamp','assembly11']))*len(protocol.get('methods',METHODS))
        if len(rows)!=expected:raise ValueError('Complete the declared frozen cases before judging')
    else:rows=prepare(a.benchmark.resolve(),out,a.sources.resolve(),a.objects,a.methods)
    if not a.prepare_only:judge(rows,out,a.sources.resolve())


if __name__=='__main__':main()
