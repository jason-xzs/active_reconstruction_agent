"""Pinned Hunyuan single-image shape prior, before any metric fitting/evaluation.

The generated mesh is normalized, not metric reconstruction. It is never used
as an observation or as proof that an unobserved surface has been acquired.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step',type=int,required=True);p.add_argument('--camera',required=True)
    p.add_argument('--gpu',default='3');p.add_argument('--seed',type=int,default=12345)
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Freeze input first')
    keys={tuple(k) for k in json.loads((source/'snapshot.json').read_text())['clean_reference_keys']}
    if (a.step,a.camera) not in keys:raise ValueError('Choose a clean RGB reference')
    records=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines()]
    r=next(r for r in records if (r['step'],r['camera'])==(a.step,a.camera))
    if r.get('depth_npy'):raise ValueError('Single-RGB prior refuses sensor depth')
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    rgb=Image.open(r['rgb']).convert('RGBA');mask=np.load(r['mask_npy']).astype(bool)
    rgb.putalpha(Image.fromarray(mask.astype('uint8')*255));rgb.save(out/'input_RGBA.png')
    software=WORKSPACE/'omnisugar';upstream=WORKSPACE/'code/upstream/Hunyuan3D-2'
    sys.path[:0]=[str(software/'software/hunyuan-deps'),str(upstream)]
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    weights=software/'models/Hunyuan3D-2/hunyuan3d-dit-v2-0'
    checkpoint=weights/'model.fp16.safetensors'
    pipeline=Hunyuan3DDiTFlowMatchingPipeline.from_single_file(str(checkpoint),str(weights/'config.yaml'),
        device='cuda',dtype=torch.float16,use_safetensors=True)
    torch.cuda.reset_peak_memory_stats()
    mesh=pipeline(image=rgb,num_inference_steps=30,octree_resolution=384,num_chunks=8000,
        mc_algo='mc',generator=torch.Generator(device='cuda').manual_seed(a.seed),output_type='trimesh')[0]
    mesh.export(out/'normalized_prior.ply');mesh.export(out/'normalized_prior.glb')
    report={'episode_status':'completed','framework':'Official Hunyuan3D-2 single RGB shape prior',
        'source_record':r,'input_rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
        'input_mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest(),
        'model_provenance':json.loads((weights.parent/'download_provenance.json').read_text()),
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'source_sha256':{str(q.relative_to(upstream)):hashlib.sha256(q.read_bytes()).hexdigest() for q in upstream.rglob('*.py')},
        'seed':a.seed,'inference_steps':30,'octree_resolution':384,'peak_allocated_GPU_GB':torch.cuda.max_memory_allocated()/1e9,
        'elapsed_s':time.monotonic()-started,'api_calls':0,'sensor_depth_used':False,'GT_used_for_generation':False,
        'metric_scale':False,'quality_status':'unreviewed','quality_pass':False,
        'limitations':'Generated shape prior includes inferred hidden surfaces. Metric alignment and independent quality evaluation still required.'}
    (out/'metadata.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('source_record','source_sha256')}),flush=True)


if __name__=='__main__':main()
