"""C2 E1 check: use already acquired evidence before spending another view.

Same two continuous edit controls as benchmark_c2_images. Decisions and fitted
parameters freeze before validation images open. No target mesh or model API.
This diagnoses edit-first decisions; it does not certify E3 view-gain prediction.
"""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np,trimesh
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from reconstruction import load_observations
from sensing.measured_depth import surface_packet
from sensing.vision_geometry import transform


def packet(rows):
    points=[];normals=[]
    for row in rows:
        rgb=np.array(Image.open(row['rgb']).convert('RGB'));depth=np.load(row['depth_npy']);mask=np.load(row['mask_npy'])
        p,n,_=surface_packet([row],[rgb],[mask],[depth],table_height_m=None)
        pose=transform(row['object_pos_xyz'],row['object_quat_wxyz'])
        points.append((p-pose[:3,3])@pose[:3,:3]);normals.append(n@pose[:3,:3])
    p=np.concatenate(points);n=np.concatenate(normals)
    return p,n,cKDTree(p)


def loss_function(current,displacement,measured):
    p,n,tree=measured;distance,index=tree.query(current);support=distance<.008
    if support.sum()<80:raise ValueError('Insufficient existing correspondence support')
    def loss(delta):
        candidate=current[support]+displacement[support]*delta
        distance,index=tree.query(candidate)
        residual=np.sum((candidate-p[index])*n[index],axis=1)
        # Fixed support and capped residuals prevent dropping hard samples.
        return float(np.mean(np.minimum(residual**2,.004**2)))
    return loss,int(support.sum())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--observations',type=Path,required=True);p.add_argument('--initial-ids',type=int,nargs='+',required=True)
    p.add_argument('--validation-ids',type=int,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if set(a.initial_ids)&set(a.validation_ids):raise ValueError('Current and validation views overlap')
    rows=load_observations(a.observations);initial=packet([rows[i] for i in a.initial_ids])
    mesh=trimesh.load(a.model,force='mesh',process=False);points,_=trimesh.sample.sample_surface(mesh,1800,seed=347)
    center=np.median(points,axis=0);cases=[]
    def control(xyz,axis):
        d=np.zeros_like(xyz);d[:,axis]=np.tanh((xyz[:,axis]-center[axis])/.008)
        if axis==2:d*=((1-np.tanh((xyz[:,2]-center[2])/.01))*.5)[:,None]
        return d
    for label,axis in [('lateral_surface',0),('rear_surface',2)]:
        displacement=control(points,axis)
        for perturbation in (-.002,.002):
            current=points+displacement*perturbation
            loss,support=loss_function(current,displacement,initial)
            fit=minimize_scalar(loss,bounds=(-.004,.004),method='bounded',options={'xatol':1e-6})
            before=loss(0);after=loss(float(fit.x))
            # Only propose a bounded edit supported by current measurements.
            # Independent verification is required before committing it.
            action='edit_then_verify' if before>0 and after<.95*before else 'inspect_operator_or_acquire'
            cases.append(dict(edit=label,axis=axis,perturbation_m=perturbation,parameter_delta_m=float(fit.x),
                current_before_m2=before,current_after_m2=after,current_support=support,action=action))
    frozen=dict(cases=cases,initial_ids=a.initial_ids,validation_ids=a.validation_ids,
        source_mesh_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),GT_read=False,API_calls=0,
        future_images_opened=False,new_views_requested=0,scope='Existing RGB-D fit before acquisition; validation has not yet been opened')
    (out/'frozen_decisions.json').write_text(json.dumps(frozen,indent=2))
    validation=packet([rows[i] for i in a.validation_ids]);results=[]
    for i,case in enumerate(cases):
        displacement=control(points,case['axis']);current=points+displacement*case['perturbation_m']
        loss,support=loss_function(current,displacement,validation);before=loss(0);after=loss(case['parameter_delta_m'])
        accepted=case['action']=='edit_then_verify' and after<=before+1e-8
        candidate=mesh.copy();candidate.vertices+=control(mesh.vertices,case['axis'])*(case['perturbation_m']+case['parameter_delta_m'])
        directory=out/f'case_{i}';directory.mkdir();candidate.export(directory/'candidate.ply')
        results.append(dict(**case,validation_before_m2=before,validation_after_m2=after,validation_support=support,
            validation_passed=accepted,committed=False,reason='Development heldout evidence supports edit' if accepted else 'Keep original; edit rejected',
            candidate_sha256=hashlib.sha256((directory/'candidate.ply').read_bytes()).hexdigest()))
    report=dict(results=results,existing_evidence_edit_passes=sum(r['validation_passed'] for r in results),
        cases=len(results),API_calls=0,new_robot_episode=False,GT_read=False,E3_view_ranking_certified=False,
        scope='E1 current-evidence diagnostic with two manually defined controls and planted perturbations. No new-view ranking or autonomous semantic-operator claim.')
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
