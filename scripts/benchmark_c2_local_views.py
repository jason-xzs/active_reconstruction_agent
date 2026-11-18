"""E3 diagnostic with local controls and already-consumed editor evidence.

Reuses a previously frozen E1 patch protocol, never tunes patches to E3 results.
The prior asset was built from both initial views: this controlled withholding
study is not a fresh acquisition or independent generalization benchmark.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr
import trimesh

from diagnose_c2_existing_evidence import packet
from geometry.model_ray_visibility import ModelRayVisibility
from motion.edit_conditioned_views import rank_edit_views
from reconstruction import load_observations
from sensing.vision_geometry import transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--patch-protocol',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(a.patch_protocol.read_text())
    if hashlib.sha256(a.model.read_bytes()).hexdigest()!=protocol['model_sha256']:
        raise ValueError('E1 patch protocol does not belong to this generated asset')
    mesh=trimesh.load(a.model,force='mesh',process=False)
    xyz,face=trimesh.sample.sample_surface(mesh,6000,seed=1907)
    normals=mesh.face_normals[face];rows=load_observations(a.observations)
    centers=np.asarray(protocol['patch_centers']);directions=np.asarray(protocol['patch_directions'])
    radii=np.asarray(protocol['radii_m']);fields=[]
    for c,d,r in zip(centers,directions,radii):
        w=np.maximum(0,1-np.sum((xyz-c)**2,axis=1)/r**2)**2
        fields.append(w[:,None]*d)
    field=np.stack(fields,axis=-1)
    affected=np.linalg.norm(field,axis=1).max(1)>.01
    ray=ModelRayVisibility(mesh.vertices,mesh.faces);visible=[];jacobians=[]
    for row in rows:
        local=np.linalg.inv(transform(row['object_pos_xyz'],row['object_quat_wxyz']))@transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        eye=local[:3,3];pc=(xyz-eye)@local[:3,:3]
        toeye=eye-xyz;toeye/=np.linalg.norm(toeye,axis=1)[:,None]
        fx,fy,cx,cy=row['intrinsics'];uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        mask=affected&(pc[:,2]>.03)&((normals*toeye).sum(1)>.3)&(uv[:,0]>=0)&(uv[:,0]<512)&(uv[:,1]>=0)&(uv[:,1]<512)
        ids=np.flatnonzero(mask);mask[ids]&=ray.visible(eye,xyz[ids]);visible.append(mask)
        jacobians.append(np.einsum('nc,ncd->nd',normals[mask],field[mask])*.004)
    validation_ids=protocol['validation_ids'];initial_ids=protocol['sufficient_editor_measurement_ids']
    surface=(field[affected]*.004).reshape(-1,field.shape[-1]);rankings={}
    for initial in initial_ids:
        candidates=[dict(name=str(i),jacobian=j,cost_seconds=1.,feasible=len(j)>=20)
            for i,j in enumerate(jacobians) if i not in validation_ids+[initial]]
        rankings[str(initial)]=rank_edit_views(jacobians[initial],candidates,surface,feature_sigma=.001)
    plan=dict(patch_protocol=str(a.patch_protocol.resolve()),patch_protocol_sha256=hashlib.sha256(a.patch_protocol.read_bytes()).hexdigest(),
        model_sha256=protocol['model_sha256'],rankings=rankings,validation_ids=validation_ids,initial_ids=initial_ids,
        planted_errors_m=[-.002,.002],GT_read=False,future_images_opened=False,API_calls=0,
        metric='Common local validation point-to-plane squared error reduction after fitting existing evidence',
        scope=__doc__)
    (out/'frozen_plan.json').write_text(json.dumps(plan,indent=2))
    # Ranking is now immutable; only now open recorded pixels/depth/masks.
    measurements={i:packet([r]) for i,r in enumerate(rows)}
    for r in rows:
        from PIL import Image
        if Image.open(r['rgb']).size!=(512,512):raise ValueError('Expected declared 512 x 512 camera protocol')
    def fit(current,ids):
        packets=[]
        for i in ids:
            points,n,tree=measurements[i];use=np.flatnonzero(visible[i])
            distance,_=tree.query(current[use]);use=use[distance<.008]
            if len(use)<20:raise ValueError('Insufficient fixed measured support')
            packets.append((use,points,n,tree))
        def residual(theta):
            q=current+np.einsum('ncd,d->nc',field,theta);result=[]
            for ids,points,n,tree in packets:
                _,idx=tree.query(q[ids]);result.append(np.sum((q[ids]-points[idx])*n[idx],axis=1))
            return np.concatenate(result)
        fitted=least_squares(residual,np.zeros(field.shape[-1]),bounds=(-.004,.004),
            loss='soft_l1',f_scale=.001,diff_step=.001,max_nfev=60,gtol=1e-10,xtol=1e-10,ftol=1e-10)
        return current+np.einsum('ncd,d->nc',field,fitted.x),fitted.x
    validation=packet([rows[i] for i in validation_ids]);results=[]
    for initial in initial_ids:
        ranking=rankings[str(initial)]
        for sign in (-1,1):
            current=xyz+field.sum(2)*sign*.002
            base,base_delta=fit(current,[initial])
            vp,vn,vt=validation;use=affected&np.logical_or.reduce([visible[i] for i in validation_ids])
            distance,_=vt.query(current);use&=distance<.008
            if use.sum()<20:raise ValueError('Insufficient fixed validation support')
            def loss(q):
                _,idx=vt.query(q[use]);res=np.sum((q[use]-vp[idx])*vn[idx],axis=1)
                return float(np.mean(np.minimum(res**2,.004**2)))
            before=loss(base);trials=[]
            for candidate in ranking['candidates']:
                if not candidate['feasible']:continue
                i=int(candidate['name']);updated,delta=fit(current,[initial,i]);after=loss(updated)
                trials.append(dict(view=i,predicted_score=candidate['score'],actual_reduction_m2=before-after,
                    validation_before_mm=1000*np.sqrt(before),validation_after_mm=1000*np.sqrt(after),delta_m=delta.tolist()))
            correlation=spearmanr([t['predicted_score'] for t in trials],[t['actual_reduction_m2'] for t in trials]).statistic
            selected=next((t for t in trials if str(t['view'])==ranking['selected']),None)
            scores=np.array([t['predicted_score'] for t in trials]);spread=float(np.ptp(scores)/max(scores.max(),1e-30))
            results.append(dict(initial=initial,perturbation_m=sign*.002,baseline_delta_m=base_delta.tolist(),trials=trials,
                selected=selected,spearman=float(correlation) if np.isfinite(correlation) else None,
                regret_m2=max(t['actual_reduction_m2'] for t in trials)-selected['actual_reduction_m2'] if selected else None,
                predicted_gain_relative_spread=spread))
    report=dict(results=results,GT_read=False,API_calls=0,new_robot_episode=False,complete_C2_validated=False,
        E3_local_gate_passed=all(r['spearman'] is not None and r['spearman']>=.5 for r in results),
        prior_global_E3_result_replaced=False,scope=__doc__,limitations=[
            'Fixed generated local controls and planted errors; no semantic operator discovery.',
            'Ideal recorded calibration; all view costs are one, no physical motion.',
            'Prior asset already used both initial-condition views; withholding is editor-only.',
            'Validation is evaluation only in this script; no candidate selected from its score.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(gate=report['E3_local_gate_passed'],cases=[{k:r[k] for k in ('initial','perturbation_m','spearman','regret_m2','predicted_gain_relative_spread')} for r in results]),indent=2))


if __name__=='__main__':main()
