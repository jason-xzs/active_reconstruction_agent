"""Evaluate a finished independent Procedura run; GT is read only here."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import trimesh
from reconstruction import save_report
from evaluate_asset_quality import quality
from runtime.result_paths import resolve_artifact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--reference-run',type=Path,help='Offline reference only, required for a frozen RGB package without capture metadata')
    p.add_argument('--allow-partial',action='store_true',help='Export a stopped draft for failure diagnostics; never count as a completed asset')
    p.add_argument('--geometry-only',action='store_true',help='Metric geometry diagnostics only; no paint-quality claim or render regeneration')
    a=p.parse_args();run=a.run.resolve()
    state=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
    if state.get('state') in ('running','queued','waiting_key','waiting_retry'):raise ValueError('Evaluate only after the generation process exits')
    meta=json.loads((run/'metadata.json').read_text())
    if meta['episode_status']=='running':raise ValueError('Generation is still running')
    source=resolve_artifact(a.reference_run or meta['source'])
    source_meta=json.loads((source/'metadata.json').read_text())
    if a.allow_partial and not (run/'mesh.ply').exists() and (run/'draft.scad').exists():
        from evaluation.procedura_assets import export_metric_mesh
        meta['geometry_conversion']=export_metric_mesh(run,ROOT/'scripts/openscad_local.sh','draft.scad')
    if not (run/'mesh.ply').exists():raise ValueError('No metric geometry retained; do not fabricate a score')
    mesh=trimesh.load(run/'mesh.ply',force='mesh',process=False)
    gt=resolve_artifact(source/'gt_mesh.ply');gt=gt if gt.exists() else None
    metrics=save_report(mesh,run/'mesh.ply',gt)
    metrics.update(ground_truth_available=gt is not None,alignment='authored metric coordinates, no GT fitting',
        failed_generation_retained=meta['episode_status']!='completed')
    if gt is not None:
        from evaluate_triangle_distance import metrics as surface_metrics
        surface=surface_metrics(mesh,trimesh.load(gt,force='mesh',process=False))
        (run/'triangle_surface_metrics.json').write_text(json.dumps(surface,indent=2))
    merged=mesh.copy();merged.merge_vertices()
    angles=merged.face_adjacency_angles
    lengths=np.linalg.norm(np.diff(merged.vertices[merged.face_adjacency_edges],axis=1)[:,0],axis=1)
    metrics['hard_surface_diagnostics']={'sharp_edge_length_above_60deg_mm':float(lengths[angles>np.pi/3].sum()*1000),
        'dihedral_p95_deg':float(np.degrees(np.percentile(angles,95))) if len(angles) else None,
        'scope':'Mesh-edge diagnostics; do not interpret more sharp edges as better organic reconstruction'}
    (run/'metrics.json').write_text(json.dumps(metrics,indent=2))
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    software=WORKSPACE/'omnisugar/software'
    env['OPENSCAD_PATH']=str(ROOT/'scripts/openscad_local.sh')
    if (run/'final_painted.scad').exists() and (run/'final_painted.mtl').exists():
        with (run/'metric_paint_export.log').open('w') as log:
            subprocess.run([str(software/'bun/bin/bun'),'run',str(ROOT/'scripts/procedura_metric_paint.ts'),str(run)],
                env=env,stdout=log,stderr=log,check=True,timeout=1200)
    else:
        mesh.export(run/'mesh.obj')
    # A portable metric asset containing only the prediction and its authored
    # materials. The reference mesh is never included in this export.
    asset=trimesh.load(run/'mesh.obj',force='scene',process=False)
    asset.export(run/'mesh.glb')
    if gt is not None and not a.geometry_only:
        shutil.copy2(gt,run/'gt_mesh.ply')
        frame=resolve_artifact(source/'evaluation/reference_frame.json')
        if frame.exists():
            (run/'evaluation').mkdir(exist_ok=True);shutil.copy2(frame,run/'evaluation/reference_frame.json')
        reference=Path(source_meta['asset']['reference_mesh']) if source_meta.get('asset') else ROOT/'assets'/dict(
            cube='textured_cube.obj',doll='toy_doll.obj',teddy='scanned_teddy/teddy.obj')[source_meta['object']]
        env['LD_LIBRARY_PATH']=str(software.parent/'envs/isaac/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
        with (run/'comparison_render.log').open('w') as log:
            subprocess.run([str(software/'blender-4.5.3-linux-x64/blender'),'--background','--factory-startup','--threads','4',
                '--python-exit-code','2','--python',str(ROOT/'scripts/blender_asset_comparison.py'),'--','--run',str(run),
                '--reference',str(reference),'--scale',str(source_meta.get('object_scale',1))],env=env,stdout=log,stderr=log,check=True,timeout=600)
        subprocess.run([sys.executable,str(ROOT/'scripts/assemble_asset_comparison.py'),'--run',str(run)],check=True)
        quality(run)
    meta.update(metrics=metrics,offline_evaluated=True,offline_reference_run=str(source),
        reference_supplied_after_generation=True,evaluation_scope='geometry_only' if a.geometry_only else 'geometry_and_render_diagnostics')
    (run/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps({'name':run.name,'generation_status':meta['episode_status'],
        'chamfer_mm':metrics.get('chamfer_mean_m',0)*1000,'fscore_at_5mm':metrics.get('fscore_at_5mm')}))


if __name__=='__main__':main()
