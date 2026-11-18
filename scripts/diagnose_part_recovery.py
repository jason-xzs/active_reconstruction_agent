"""Separate missing geometry from instance grouping, using frozen offline truth.

This produces diagnostics, never an online repaired asset or a new acceptance
threshold. A union-surface recall bounds what any relabeling alone can recover.
"""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment
from PIL import Image
from evaluate_parts import obj_parts,observed_surface_points
from geometry.model_ray_visibility import ModelRayVisibility
from sensing.vision_geometry import transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--partition',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    frozen=json.loads((a.partition/'parts_evaluation.json').read_text())
    predicted=obj_parts(a.partition/'mesh.obj');reference=obj_parts(a.reference)
    frame=np.asarray(frozen['reference_to_prediction'])
    for mesh in reference.values():mesh.apply_transform(frame)
    selection=json.loads((a.case/'source_selection.json').read_text());source=Path(selection['source'])
    records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
    known=np.array(json.loads((source/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
    gauge=frame@np.linalg.inv(known)
    views=[]
    for i in selection['selected_record_indices']:
        r=records[i];t=gauge@np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        w,h=Image.open(r['rgb']).size
        views.append(dict(camera_position_object=t[:3,3],camera_rotation_ros_to_object=t[:3,:3],intrinsics=r['intrinsics'],width=w,height=h))
    def points(parts,seed):
        union=trimesh.util.concatenate(list(parts.values()));rays=ModelRayVisibility(union.vertices,union.faces)
        return {name:observed_surface_points(mesh,rays,views,seed=seed)[0] for name,mesh in parts.items()},union
    pp,union=points(predicted,3);rp,_=points(reference,5)
    pn=list(predicted);rn=list(reference)
    # Cache each distance once. All outputs use the original common alignment.
    pd={(n,t):trimesh.proximity.closest_point(reference[t],pp[n])[1] for n in pn for t in rn}
    rd={(n,t):trimesh.proximity.closest_point(predicted[n],rp[t])[1] for n in pn for t in rn}
    ceilings={t:trimesh.proximity.closest_point(union,rp[t])[1] for t in rn}
    sensitivity=[]
    for mm in (1,2,5):
        tol=mm/1000
        precision=np.array([[(pd[n,t]<=tol).mean() if len(pd[n,t]) else 0 for t in rn] for n in pn])
        recall=np.array([[(rd[n,t]<=tol).mean() if len(rd[n,t]) else 0 for t in rn] for n in pn])
        for fraction in (.6,.8,.9):
            good=(precision>=fraction)&(recall>=fraction)
            support=np.array([[min(len(pp[n]),len(rp[t]))>=32 for t in rn] for n in pn]);good&=support
            cost=-(100*(max(len(pn),len(rn))+1)*good+precision+recall)
            ii,jj=linear_sum_assignment(cost)
            sensitivity.append(dict(tolerance_mm=mm,minimum_fraction=fraction,matched_parts=int(good[ii,jj].sum()),
                geometry_recall_ceiling_parts=int(sum(len(d)>=32 and (d<=tol).mean()>=fraction for d in ceilings.values()))))
    per_part=[]
    for target in rn:
        old=next((r for r in frozen['visible_exterior']['matches'] if r.get('reference')==target),{})
        per_part.append(dict(reference=target,visible_samples=len(rp[target]),matched_prediction=old.get('predicted'),
            matched_precision_2mm=old.get('precision'),matched_recall_2mm=old.get('recall'),
            union_surface_recall={str(mm):float((ceilings[target]<=mm/1000).mean()) if len(ceilings[target]) else None for mm in (1,2,5)}))
    edit=json.loads((a.partition/'edit_audit.json').read_text())
    result=dict(GT_evaluation_only=True,API_calls=0,alignment_source=str(a.partition/'parts_evaluation.json'),
        input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in (a.partition/'mesh.obj',a.reference)},
        per_part=per_part,threshold_sensitivity=sensitivity,
        edit_execution=dict(predicted_groups=edit['predicted_objects'],isolated_edit_passed=edit['passed']),
        interpretation='Union recall is an upper bound for relabeling this frozen surface. Low union recall requires geometry/pose repair or new observations. High union recall with low matched recall indicates split/misassigned instances. Diagnostic thresholds are not user acceptance criteria; conditional visible samples do not evaluate hidden interiors.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(output=str(a.output),threshold_sensitivity=sensitivity,edit_execution=result['edit_execution'])))


if __name__=='__main__':main()
