"""Controlled pose-only development replay; all model outputs and masks are frozen."""
from _bootstrap import ROOT
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from measurement_reference import measurement_candidates


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('effective','benchmark','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    objects=json.loads(a.effective.read_text())['objects']
    protocol=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objects=[r['object'] for r in objects],
        variants=['retained_measurement','joint_geometry','joint_geometry_color'],model_calls=0,formal_test=False,
        identical_RGB_depth_masks_initial_poses=True,retained_fusion_resolution=True,
        selection_uses_GT=False,default_method_changed=False,
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['scripts/refine_unknown_pose_graph.py','src/geometry/fusion_resolution.py']},
        purpose='Test whether joint view constraints and observed color repair correspondence without resampling masks or using reference poses.')
    save(out/'protocol.json',protocol);rows=[]
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    for item in objects:
        identity=item['object'];run=Path(item['run']);meta=json.loads((run/'metadata.json').read_text())
        if meta['episode_status'] not in ('completed','failed','incomplete'):raise ValueError('Source model still running')
        measured=measurement_candidates(run/'unknown_workspace')
        source=Path(meta['selected_asset'])
        # A constructed asset can carry an inherited pose report; use an actual
        # measured export for a pose-only comparison, before any Blender edits.
        if (source/'construction.json').exists() or not (source/'processed_depths.npz').exists():source=measured[-1]
        for variant in protocol['variants']:
            case=out/identity/variant;case.mkdir(parents=True);target=case/'estimated_tsdf'
            row=dict(object=identity,variant=variant,state='running',source=str(source));rows.append(row);save(out/'status.json',dict(state='running',rows=rows))
            start=time.monotonic()
            try:
                if variant=='retained_measurement':target.symlink_to(source,target_is_directory=True)
                else:
                    command=[sys.executable,str(ROOT/'scripts/refine_unknown_pose_graph.py'),'--source',str(source),'--output',str(target)]
                    if variant=='joint_geometry_color':command.append('--colored-fine')
                    with (case/'generation.log').open('w') as log:subprocess.run(command,stdout=log,stderr=log,env=env,check=True)
                row['generation_terminal']=True
                # Reference access is confined to evaluation, after generation.
                shutil.copy2(a.benchmark/identity/'source_selection.json',case/'source_selection.json')
                from evaluate_uncalibrated_benchmark import evaluate
                metric=evaluate(case,'estimated_tsdf',20000)['rigid_aligned_shape']
                report=json.loads((target/'report.json').read_text())
                row.update(state='completed',surface_mm=metric['symmetric_distance_mm']['mean'],f2=metric['fscore_at_2mm'],f5=metric['fscore_at_5mm'],
                    fused_views=len(report['fused_view_ids']),mesh_sha256=hashlib.sha256((target/'candidate.ply').read_bytes()).hexdigest())
            except Exception as exc:row.update(state='failed',error=type(exc).__name__+': '+str(exc))
            row['elapsed_s']=time.monotonic()-start;save(case/'status.json',row);save(out/'status.json',dict(state='running',rows=rows));print(json.dumps(row),flush=True)
    summary={}
    for variant in protocol['variants']:
        selected=[r for r in rows if r['variant']==variant];valid=[r for r in selected if r['state']=='completed']
        summary[variant]=dict(completed=len(valid),total=len(selected),
            mean_surface_mm=sum(r['surface_mm'] for r in valid)/len(valid) if len(valid)==len(selected) else None,
            mean_f2=sum(r.get('f2',0) for r in selected)/len(selected),mean_f5=sum(r.get('f5',0) for r in selected)/len(selected))
    save(out/'status.json',dict(state='completed',rows=rows,summary=summary,default_method_changed=False))


if __name__=='__main__':main()
