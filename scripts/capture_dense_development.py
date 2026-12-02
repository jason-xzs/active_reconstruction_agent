"""Prepare continuous development RGB-D sequences for native tracking diagnostics."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
from runtime.recorded_process import run_recorded


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    objects={r['id']:r for r in json.loads((a.cohort/'cohort.json').read_text())['objects']}
    selected=['ycb_035_power_drill','ycb_025_mug','fusion_53728_43e862fe']
    (out/'protocol.json').write_text(json.dumps(dict(objects=selected,views_per_ring=36,elevations_deg=[25,45],frames_per_object=72,
        selection='Previously exposed development objects: textured tool, handle symmetry, structured assembly',model_calls=0,formal_test=False,
        intended_use='Native BundleSDF input-adequacy diagnostic; not an equal-photo-count comparison with the 12-view main table.',
        native_input_contract='RGB, camera-Z depth, factory K, first-frame image-selected segmentation followed by RGB video propagation. No camera/object extrinsics or GT masks.',
        capture_role='Static virtual camera fixture only; not robot acquisition.',
        capture_privileged_fields='Retained only for evaluation; raw export must explicitly drop poses and calibrated foreground masks.'),indent=2))
    rows=[];env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    for identity in selected:
        case=out/identity;case.mkdir();job=case/'capture_job';job.mkdir();asset=Path(objects[identity]['asset_json'])
        command=['/share/personal/xiangzishang/omnisugar/envs/isaac/bin/python',str(ROOT/'scripts/capture_sim_fixture.py'),
            '--asset',str(asset),'--output',str(case/'capture'),'--views','36','--elevations-deg','25','45',
            '--width','512','--height','512','--render-device','cuda:3']
        row=dict(object=identity,state='running',asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest());rows.append(row)
        (out/'status.json').write_text(json.dumps(dict(state='running',objects=rows),indent=2));start=time.monotonic()
        with (job/'run.log').open('w') as log:result,interrupted=run_recorded(command,job,log,env,ROOT)
        row.update(state='interrupted' if interrupted else 'completed' if result.returncode==0 else 'failed',exit_code=result.returncode,elapsed_s=time.monotonic()-start)
        (job/'status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
        if interrupted:break
    (out/'status.json').write_text(json.dumps(dict(state='completed' if len(rows)==3 and all(r['state']=='completed' for r in rows) else 'incomplete',objects=rows),indent=2))


if __name__=='__main__':main()
