"""Evaluate frozen baseline predictions; GT is confined to this evaluator."""
from _bootstrap import ROOT
import argparse,json,hashlib,datetime
from pathlib import Path
import trimesh
from evaluate_triangle_distance import metrics
from evaluate_parts import visible_surface_audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    cases=[('stage_colmap',out/'stage_colmap',ROOT/'outputs/assembly_stage','same_six_RGB_views'),
           ('stage_da3',out/'stage_da3',ROOT/'outputs/assembly_stage','same_six_RGB_views'),
           ('stage_visual_hull',out/'stage_visual_hull_oriented',ROOT/'outputs/assembly_stage','same_six_RGB_views'),
           ('stage_agent_initial',ROOT/'outputs/assembly_stage',ROOT/'outputs/assembly_stage','same_six_RGB_views_cached_agent_result'),
           ('teddy_open3d',out/'teddy_open3d',ROOT/'outputs/teddy_sensor_loop','same_registered_RGBD_frames'),
           ('teddy_project_tsdf',out/'teddy_project_tsdf',ROOT/'outputs/teddy_sensor_loop','same_registered_RGBD_frames'),
           ('teddy_open3d_075',out/'teddy_open3d_075',ROOT/'outputs/teddy_sensor_loop','same_registered_RGBD_frames_online_voxel_size'),
           ('teddy_project_tsdf_075',out/'teddy_project_tsdf_075',ROOT/'outputs/teddy_sensor_loop','same_registered_RGBD_frames_online_voxel_size')]
    rows=[]
    for name,path,reference,condition in cases:
        meta=json.loads((path/'metadata.json').read_text());assert meta['episode_status']=='completed'
        pred=trimesh.load(path/'mesh.ply',force='mesh',process=False);gt=trimesh.load(reference/'gt_mesh.ply',force='mesh',process=False)
        frozen=hashlib.sha256((path/'mesh.ply').read_bytes()).hexdigest();mp=path/'triangle_surface_metrics.json'
        full=json.loads(mp.read_text()) if mp.exists() else metrics(pred,gt)
        if not mp.exists() and path.is_relative_to(out):mp.write_text(json.dumps(full,indent=2))
        row=dict(name=name,path=str(path.relative_to(ROOT)),condition=condition,geometry_seconds=meta.get('geometry_seconds'),
            full_surface_mean_mm=full['symmetric_distance_mm']['mean'],full_surface_p95_mm=full['symmetric_distance_mm']['p95'],
            full_surface_F1=full['fscore_at_1mm'],full_surface_F2=full['fscore_at_2mm'],full_surface_F5=full['fscore_at_5mm'],mesh_sha256=frozen)
        if name.startswith('stage'):
            cal=ROOT/'outputs/assembly_stage/inputs/cameras.json';views=json.loads(cal.read_text())['views']
            visible=visible_surface_audit({'whole':pred},{'whole':gt},[dict(predicted='whole',reference='whole')],views,samples=10000)['matches'][0]
            row['six_input_camera_exterior']=visible
        rows.append(row);print(json.dumps(row),flush=True)
    left=json.loads((out/'teddy_open3d/protocol.json').read_text())['input_records'];right=json.loads((out/'teddy_project_tsdf/protocol.json').read_text())['input_records'];assert left==right
    for name in ('teddy_open3d_075','teddy_project_tsdf_075'):
        assert json.loads((out/name/'protocol.json').read_text())['input_records']==left
    result=dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),API_calls=0,new_robot_episodes=0,formal_benchmark=False,rows=rows,
        RGBD_shared_input_count=len(left),RGBD_input_hashes_equal=True,
        metric_protocol='10,000 area samples in each direction to complete opposite triangle surface; fixed native metric frame, no ICP or fitted scale. Exterior restriction uses the same six input cameras for all stage methods, not method-dependent camera choices.',
        timing_scope='One backend run, including its input preparation/import/model load; excludes acquisition and shared pose estimation. Concurrent jobs ran on the host; no statistical speed claim.',
        limitations=['Two development objects, not unseen test statistics or SOTA evidence.','Stage poses are known static fixture calibration, not autonomous initialization.','Current stage Agent result is cached; its runtime is not comparable to newly timed baselines.','RGB-D backends share raw registered frames, masks and poses; the project method additionally performs its own spatial/component rejection.','DA3 + TSDF is an explicit adaptation using local pretrained weights, not an official DA3 mesh benchmark.','COLMAP has sparse support under six weakly textured views; retain this failure instead of treating it as a strong SOTA comparator.'])
    (out/'baseline_metrics.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
