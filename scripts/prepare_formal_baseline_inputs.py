"""Independent sensor-only preprocessing for fixed-photo comparison methods.

Uses an existing deterministic camera-depth plane segmenter, DA3, and observed
overlap refinement. Never reads capture metadata, simulator poses or any Agent
prediction. The original RGB bytes go to both generative baselines.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.camera_depth_mask import tabletop_mask
from sensing.uncalibrated_input import ALLOWED
from run_development_cohort import save


def prepare(source,out,device):
    start=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    data=json.loads(source.read_text())
    if set(data)!={'camera_extrinsics','records'} or data['camera_extrinsics']!='unknown':
        raise ValueError('Only sanitized pose-free sensor input is permitted')
    if not 2<=len(data['records'])<=12:raise ValueError('Expected 2..12 raw sensor photographs')
    records=[];audits=[]
    for row in data['records']:
        if set(row)-ALLOWED or any(k in row for k in ('mask_npy','mask_source')):
            raise ValueError('Common preprocessing must start from raw RGB-D, not prior masks')
        if row.get('intrinsics_source')!='factory_sensor_metadata':raise ValueError('Undeclared intrinsic provenance')
        mask,proof=tabletop_mask(np.load(row['depth_npy']),row['intrinsics'])
        path=out/f'mask_{row["id"]:02d}.npy';np.save(path,mask)
        records.append(dict(row,mask_npy=str(path),mask_source=proof['mask_source']))
        audits.append(dict(view_id=row['id'],**proof,rgb_sha256=hashlib.sha256(Path(row['rgb']).read_bytes()).hexdigest(),
            depth_sha256=hashlib.sha256(Path(row['depth_npy']).read_bytes()).hexdigest()))
    inputs=out/'inputs.json';save(inputs,dict(camera_extrinsics='unknown',records=records))
    save(out/'segmentation.json',dict(views=audits,source_manifest=str(source),source_manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_code_sha256=hashlib.sha256(Path(tabletop_mask.__code__.co_filename).read_bytes()).hexdigest(),
        model_requests=0,depends_on_ours=False,known_extrinsics=False,GT_used=False))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    def run(script,args,name):
        with (out/name).open('w') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,args)],env=env,stdout=log,stderr=log)
        return result.returncode
    initial=out/'initial'
    if run('reconstruct_unknown_extrinsics.py',['--inputs',inputs,'--output',initial,'--device',device,
            '--refine-measured-overlap','--surface-metric-init','--crop-foreground'],'initial.log'):
        raise RuntimeError('Independent pose/scale estimation failed; keep this preprocessing failure')
    refined=out/'joint'
    code=run('refine_unknown_pose_graph.py',['--source',initial,'--output',refined],'joint.log')
    # Fixed sensor-only rule, never compare to a target mesh or a method score.
    joint=json.loads((refined/'report.json').read_text()) if (refined/'report.json').exists() else {}
    selected=refined if code==0 and len(joint.get('fused_view_ids',[]))>=2 and joint.get('triangles',0)>0 else initial
    package=out/'shared_observations'
    if run('prepare_estimated_pose_package.py',['--asset',selected,'--native-inputs',inputs,'--raw-rgb','--output',package],'package.log'):
        raise RuntimeError('Sensor-only RGB package export failed')
    for i,row in enumerate(records):
        if (package/'inputs'/f'view_{i}.png').read_bytes()!=Path(row['rgb']).read_bytes():
            raise ValueError('Baseline RGB differs from the declared raw observation')
    result=dict(state='completed',source=str(source),selected_measurement=str(selected),package=str(package),
        elapsed_s=time.monotonic()-start,model_requests=0,depends_on_ours=False,GT_used=False,
        raw_RGB_identical=True,estimated_poses=True,dense_depth_given_to_RGB_baselines=False,
        joint_refinement_completed=code==0,selection_rule='Use connected joint estimate if produced, otherwise retain initial sensor estimate; no GT selection',
        scope='Independent common preprocessing cost is charged to VIGA/Procedura and the TSDF reference; native RGB algorithms do not query dense depth.')
    save(out/'status.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:2');a=p.parse_args()
    try:result=prepare(a.inputs.resolve(),a.output.resolve(),a.device)
    except Exception as exc:
        save(a.output/'status.json',dict(state='failed',error=f'{type(exc).__name__}: {exc}',depends_on_ours=False,GT_used=False));raise
    print(json.dumps(result))


if __name__=='__main__':main()
