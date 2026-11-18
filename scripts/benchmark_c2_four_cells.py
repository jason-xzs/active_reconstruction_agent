"""Controlled E1 on a prior reconstructed surface and actual saved RGB-D.

Two local controls avoid the previous globally tied one-parameter experiment.
The prior mesh was reconstructed from views 0 and 4. Withholding a measurement
here changes constraints supplied to the local editor, NOT the information ever
used to build the prior asset. This is explicitly not unseen acquisition success.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import trimesh

from diagnose_c2_existing_evidence import packet
from geometry.model_ray_visibility import ModelRayVisibility
from motion.edit_conditioned_views import rank_edit_views
from motion.edit_decision import decide_local_edit
from reconstruction import load_observations
from sensing.vision_geometry import transform


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path, default=ROOT/'experiments/sim_readiness/mug_initial_tsdf/mesh.ply')
    p.add_argument('--observations', type=Path, default=ROOT/'experiments/sim_readiness/mug_fixture/observations.jsonl')
    p.add_argument('--disjoint-patches',action='store_true',help='Select compact generated patches whose support is absent from the opposite initial view; retain original median-centred diagnostic')
    p.add_argument('--disable-observability-gate',action='store_true',help='Controlled ablation: residual-only editing; use a nonbinding 1 m uncertainty bound')
    p.add_argument('--region-residual-gate',action='store_true',help='Apply unchanged residual bounds separately to every observed local control region, so one patch cannot hide another')
    a = p.parse_args(); out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    mesh = trimesh.load(a.model, force='mesh', process=False)
    xyz, face = trimesh.sample.sample_surface(mesh, 6000, seed=1907)
    normals = mesh.face_normals[face]
    rows = load_observations(a.observations)
    rays = ModelRayVisibility(mesh.vertices, mesh.faces)
    visible = []
    for r in rows:
        camera = np.linalg.inv(transform(r['object_pos_xyz'], r['object_quat_wxyz'])) @ transform(r['camera_pos_xyz'], r['camera_quat_wxyz'])
        eye = camera[:3,3]; pc = (xyz - eye) @ camera[:3,:3]
        direction = eye - xyz; direction /= np.linalg.norm(direction, axis=1)[:,None]
        fx, fy, cx, cy = r['intrinsics']; uv = pc[:,:2] / np.maximum(pc[:,2,None], 1e-9) * [fx,fy] + [cx,cy]
        eligible = (pc[:,2] > .03) & ((normals * direction).sum(1) > .3) & (uv[:,0] >= 0) & (uv[:,0] < 512) & (uv[:,1] >= 0) & (uv[:,1] < 512)
        ids = np.flatnonzero(eligible); eligible[ids] &= rays.visible(eye, xyz[ids]); visible.append(eligible)
    # Freeze two compact, opposite visible patches from generated geometry only.
    centers, directions, radii = [], [], []
    for current, other in [(0,4),(4,0)]:
        ids = np.flatnonzero(visible[current] & ~visible[other])
        if len(ids) < 80:raise ValueError('No suitable opposite generated-surface patches')
        if a.disjoint_patches:
            gap=cKDTree(xyz[visible[other]]).query(xyz[ids])[0]
            radius=np.minimum(.025,.8*gap)
            tree=cKDTree(xyz[visible[current]])
            size=np.array([len(tree.query_ball_point(xyz[i],r)) for i,r in zip(ids,radius)])
            chosen=int(np.argmax(size));index=ids[chosen];r=float(radius[chosen])
            if size[chosen]<30 or r<.004:raise ValueError('No sufficiently large view-disjoint generated patch')
        else:
            median = np.median(xyz[ids], axis=0)
            index = ids[np.argmin(np.linalg.norm(xyz[ids] - median, axis=1))];r=.025
        centers.append(xyz[index]);directions.append(normals[index]);radii.append(r)
    centers, directions = np.array(centers), np.array(directions)
    def controls(points, kind):
        fields = []
        for center, direction, radius in zip(centers, directions, radii):
            relative = points - center
            weight = np.maximum(0, 1 - np.sum(relative**2,axis=1) / radius**2)**2
            if kind == 'alternating_patch':
                tangent = np.cross(direction, [0.,0.,1.])
                if np.linalg.norm(tangent) < .1:tangent = np.cross(direction, [0.,1.,0.])
                tangent /= np.linalg.norm(tangent)
                weight *= np.sin(np.pi * (relative @ tangent) / radius)
            fields.append(weight[:,None] * direction)
        return np.stack(fields,axis=-1)
    true_controls = controls(xyz,'uniform_patch')
    affected = np.linalg.norm(true_controls,axis=1).max(1) > .01
    protocol = dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        prior_asset_generation_ids=[0,4], sufficient_editor_measurement_ids=[0,4], insufficient_editor_measurement_ids=[0],
        validation_ids=[3,7], patch_centers=centers.tolist(), patch_directions=directions.tolist(),
        parameter_bound_m=.004, planted_errors_m=[-.002,.002], radii_m=radii,disjoint_patches=a.disjoint_patches,
        patch_visible_sample_counts={str(i):[int(((np.linalg.norm(true_controls[:,:,k],axis=1)>.01)&visible[i]).sum()) for k in range(2)] for i in (0,4)},
        adequate_operator='uniform_patch', inadequate_operator='alternating_patch',
        feature_sigma_m=.001, maximum_uncertainty_m=1. if a.disable_observability_gate else .0005, residual_limit_m=.00075,
        observability_gate_enabled=not a.disable_observability_gate,
        region_residual_gate=a.region_residual_gate,
        GT_mesh_read=False, future_images_opened=False, region_selection='Generated geometry and declared camera calibration only',
        scope=__doc__)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    cache={}; accessed=[]
    def measurement(index):
        if index not in cache:
            cache[index]=packet([rows[index]]); accessed.append(index)
        return cache[index]
    def fit(current, field, ids):
        training=[]
        for index in ids:
            points, normal, tree = measurement(index)
            use = affected & visible[index]
            # Support stays fixed while parameters change; hard points cannot vanish.
            mask = np.flatnonzero(use)
            distances, _ = tree.query(current[mask]); mask=mask[distances < .008]
            if len(mask)<20:raise ValueError('Insufficient fixed local residual support')
            training.append((mask,points,normal,tree))
        def residual(theta):
            candidate=current + np.einsum('ncd,d->nc',field,theta)
            residuals=[]
            for indices, points, normal, tree in training:
                _,match=tree.query(candidate[indices])
                residuals.append(np.sum((candidate[indices]-points[match])*normal[match],axis=1))
            return np.concatenate(residuals)
        fit_result=least_squares(residual,np.zeros(2),bounds=(-.004,.004),loss='soft_l1',f_scale=.001,
            diff_step=.001,max_nfev=60,gtol=1e-10,xtol=1e-10,ftol=1e-10)
        theta=fit_result.x
        columns=[]
        for k in range(2):
            step=np.zeros(2);step[k]=.00008
            columns.append((residual(theta+step)-residual(theta-step))/.04)
        j=np.stack(columns,axis=1)
        surface=(field[affected]*.004).reshape(-1,2)
        before=float(np.sqrt(np.mean(np.minimum(residual(np.zeros(2))**2,.004**2))))
        after=float(np.sqrt(np.mean(np.minimum(residual(theta)**2,.004**2))))
        regions=[]
        if a.region_residual_gate:
            before_rows=residual(np.zeros(2));after_rows=residual(theta)
            for k in range(len(centers)):
                # Region support is fixed by the declared spatial patch, not
                # by whether the tested operator happens to move a pixel.
                selected=np.concatenate([np.linalg.norm(true_controls[indices,:,k],axis=1)>.01
                    for indices,_,_,_ in training])
                if selected.sum()<20:continue  # Missing support remains an observability decision.
                regions.append(dict(region=k,samples=int(selected.sum()),
                    before_rmse_m=float(np.sqrt(np.mean(np.minimum(before_rows[selected]**2,.004**2)))),
                    after_rmse_m=float(np.sqrt(np.mean(np.minimum(after_rows[selected]**2,.004**2))))))
        decision=decide_local_edit(j,surface,before,after,
            maximum_uncertainty_m=1. if a.disable_observability_gate else .0005,region_residuals=regions)
        return dict(parameter_delta_m=theta.tolist(),decision=decision,measurement_ids=ids),j,surface
    cases=[]
    for sign in (-1,1):
        for sufficient in (True,False):
            for kind in ('uniform_patch','alternating_patch'):
                current=xyz+true_controls.sum(2)*(sign*.002)
                ids=[0,4] if sufficient else [0]
                field=controls(xyz,kind);case_id=len(cases)
                first,j,surface=fit(current,field,ids)
                case=dict(id=case_id,editor_measurements_sufficient=sufficient,initial_operator=kind,
                    initial_operator_adequate=kind=='uniform_patch',perturbation_m=sign*.002,
                    decisions=[first],acquired_ids=[],revised_operator=False)
                if first['decision']['action']=='acquire':
                    candidates=[]
                    for index in (1,2,4,5,6):
                        if index in ids:continue
                        mask=affected & visible[index]
                        sensitivity=np.einsum('nc,ncd->nd',normals[mask],field[mask])*.004
                        candidates.append(dict(name=str(index),jacobian=sensitivity,cost_seconds=1.,feasible=mask.sum()>=20))
                    ranking=rank_edit_views(j,candidates,surface,feature_sigma=.001)
                    case['ranking']=ranking
                    (out/f'case_{case_id}_before_acquisition.json').write_text(json.dumps(case,indent=2))
                    if ranking['selected'] is not None:
                        selected=int(ranking['selected']);ids=ids+[selected];case['acquired_ids']=[selected]
                        fitted,j,surface=fit(current,field,ids);case['decisions'].append(fitted)
                latest=case['decisions'][-1]
                if latest['decision']['action']=='revise_operation':
                    alternate='uniform_patch' if kind=='alternating_patch' else 'alternating_patch'
                    field=controls(xyz,alternate);case['revised_operator']=alternate
                    fitted,j,surface=fit(current,field,ids);case['decisions'].append(fitted)
                latest=case['decisions'][-1]
                case['final_action']=latest['decision']['action']
                theta=np.array(latest['parameter_delta_m'])
                candidate=mesh.copy()
                candidate.vertices += controls(mesh.vertices,'uniform_patch').sum(2)*(sign*.002)
                final_kind=case['revised_operator'] or kind
                candidate.vertices += np.einsum('ncd,d->nc',controls(mesh.vertices,final_kind),theta)
                candidate.export(out/f'case_{case_id}_candidate.ply')
                case['candidate_sha256']=hashlib.sha256((out/f'case_{case_id}_candidate.ply').read_bytes()).hexdigest()
                case['edited_samples']=current+np.einsum('ncd,d->nc',field,theta)
                cases.append(case)
    frozen=[{k:v for k,v in c.items() if k!='edited_samples'} for c in cases]
    (out/'frozen_decisions.json').write_text(json.dumps(dict(cases=frozen,opened_measurements=accessed,
        validation_opened=False,API_calls=0),indent=2))
    validation=packet([rows[i] for i in (3,7)])
    points,normals_measured,tree=validation
    for c in cases:
        original=xyz+true_controls.sum(2)*c['perturbation_m']
        sample=affected & (visible[3] | visible[7])
        distance,_=tree.query(original);sample &= distance<.008
        if sample.sum()<20:raise ValueError('Insufficient validation support')
        def rmse(values):
            _,match=tree.query(values[sample]);res=np.sum((values[sample]-points[match])*normals_measured[match],axis=1)
            return float(np.sqrt(np.mean(np.minimum(res**2,.004**2))))
        c['validation_before_mm']=1000*rmse(original)
        c['validation_after_mm']=1000*rmse(c.pop('edited_samples'))
        c['validation_improved']=c['validation_after_mm']<c['validation_before_mm']
    report=dict(cases=cases,API_calls=0,GT_mesh_read=False,new_robot_episode=False,automatic_region_discovery=False,
        observability_gate_enabled=not a.disable_observability_gate,
        region_residual_gate=a.region_residual_gate,
        predefined_operator_library=True,prior_asset_was_built_from_both_editor_condition_views=True,
        complete_C2_validated=False,E3_ranking_gate_replaced=False,
        scope='E1 controlled local-measurement availability on one prior asset; not new-object information isolation or autonomous robot acquisition.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps([{k:c[k] for k in ('id','editor_measurements_sufficient','initial_operator','acquired_ids','revised_operator','final_action','validation_before_mm','validation_after_mm')} for c in cases],indent=2))


if __name__=='__main__':main()
