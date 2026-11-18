"""Separate missing measured surface from label loss within proposed RGB regions.

These regions are model hypotheses, not independent semantic ground truth.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,sys
from pathlib import Path
import numpy as np
from group_observed_components import match_records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','partition','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    archive=np.load(a.partition/'surface_labels.npz');labels=archive['labels']
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
        o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(archive['vertices']),o3d.utility.Vector3iVector(archive['faces']))))
    views=json.loads((a.inputs/'cameras.json').read_text())['views']
    records=match_records(views,json.loads((a.inputs/'rgbd_calibration.json').read_text())['color_observations'])
    parts=json.loads((a.partition/'proposal.json').read_text())['parts'];rows=[]
    for index,part in enumerate(parts):
        totals={k:0 for k in ('pixels','missing_surface_3mm','surface_present_wrong_label','surface_present_correct_label')}
        per_view=[]
        for seed in part['views']:
            view=next(v for v in views if v['id']==seed['view_id'])
            if view.get('pose_overlap_accepted') is False:continue
            path=a.partition/'part_masks'/f"part_{index:02d}_view_{view['id']:02d}.npy"
            if not path.exists():continue
            depth=np.load(records[view['id']]['depth_npy']);mask=np.load(path).astype(bool)&np.isfinite(depth)&(depth>0)
            y,x=np.where(mask);fx,fy,cx,cy=view['intrinsics'];rotation=np.asarray(view['camera_rotation_ros_to_object'])
            directions=np.c_[(x-cx)/fx,(y-cy)/fy,np.ones(len(x))]@rotation.T
            origins=np.broadcast_to(view['camera_position_object'],directions.shape)
            hit=scene.cast_rays(o3d.core.Tensor(np.c_[origins,directions].astype(np.float32)))
            z=hit['t_hit'].numpy();ids=hit['primitive_ids'].numpy();present=np.isfinite(z)&(np.abs(z-depth[y,x])<=.003)
            correct=np.zeros(len(x),bool);correct[present]=labels[ids[present]]==index
            row=dict(view_id=view['id'],pixels=len(x),missing_surface_3mm=int((~present).sum()),
                surface_present_wrong_label=int((present&~correct).sum()),surface_present_correct_label=int(correct.sum()))
            per_view.append(row)
            for key in totals:totals[key]+=row[key]
        rows.append(dict(part=part['name'],**totals,views=per_view))
    result=dict(parts=rows,GT_read=False,scope='Projection of proposed region pixels onto generated geometry. Missing means no first-hit depth match within 3mm; wrong-label means a matching surface exists but is assigned elsewhere. Incorrect input polygons can select another physical surface; these counts do not establish semantic accuracy.')
    (a.output/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
