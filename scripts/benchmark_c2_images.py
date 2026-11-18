"""C2 E2/E3 development check on saved RGB-D images, without oracle correspondences.

Camera ranking sees generated geometry, allowed edit and camera calibration only.
Future depth/masks are opened AFTER ranking. Numerical fitting uses measured
nearest-surface associations. Simulation images are not real-robot evidence.
"""
from _bootstrap import ROOT
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sensing.vision_geometry import transform
from sensing.measured_depth import surface_packet
from reconstruction import load_observations
from geometry.model_ray_visibility import ModelRayVisibility
from motion.edit_conditioned_views import rank_edit_views


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--validation-ids',type=int,nargs='+',default=[0,7,12],help='Freeze front/oblique/rear validation coverage; never selected by fit scores')
    parser.add_argument('--weighted-fit',action='store_true',help='Use the same fixed camera noise weights in fitting as in the prediction')
    parser.add_argument('--condition-on-initial',action='store_true',help='Explicitly require existing evidence (also the default whenever initial IDs are supplied)')
    parser.add_argument('--legacy-ignore-initial',action='store_true',help='Historical ablation only: reproduce the old missing-initial-evidence defect')
    parser.add_argument('--model',type=Path,default=ROOT/'outputs/teddy_sensor_loop/mesh.ply')
    parser.add_argument('--observations',type=Path,default=ROOT/'data/captures/teddy_static_diagnostics/observations.jsonl')
    parser.add_argument('--initial-ids',type=int,nargs='*',default=[],help='Already consumed by the initial model; exclude from future view candidates')
    parser.add_argument('--image-size',type=int,nargs=2,default=[768,768],metavar=('WIDTH','HEIGHT'),help='Declared sensor dimensions; checked when images become available')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    if args.legacy_ignore_initial and args.condition_on_initial:raise ValueError('Conflicting existing-evidence modes')
    if args.initial_ids and not args.legacy_ignore_initial:args.condition_on_initial=True
    source=args.model.resolve()
    mesh=trimesh.load(source,process=False)
    points,faces=trimesh.sample.sample_surface(mesh,1800,seed=347)
    normals=mesh.face_normals[faces]
    # Metadata only at planning time: no future RGB, masks or depth arrays.
    rows=load_observations(args.observations)
    if set(args.initial_ids)&set(args.validation_ids):raise ValueError('Initial and validation views must be disjoint')
    if args.condition_on_initial and not args.initial_ids:raise ValueError('Existing-evidence conditioning requires declared initial views')
    # A single moving sensor has the same camera name in many frames. Use a
    # unique frame identity, otherwise its measurement dictionary is overwritten.
    rows=[dict(r,source_camera=r['camera'],camera=f"view_{i}_{r['camera']}") for i,r in enumerate(rows)]
    candidates=[r for i,r in enumerate(rows) if i not in args.validation_ids+args.initial_ids]
    validation=[rows[i] for i in args.validation_ids]
    initial=[rows[i] for i in args.initial_ids] if args.condition_on_initial else []
    initial_names={r['camera'] for r in initial}
    ray=ModelRayVisibility(mesh.vertices,mesh.faces)
    views=[]
    for row in candidates+initial:
        local=np.linalg.inv(transform(row['object_pos_xyz'],row['object_quat_wxyz']))@transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        eye=local[:3,3];direction=eye-points;distance=np.linalg.norm(direction,axis=1)
        direction/=distance[:,None]
        facing=np.sum(normals*direction,axis=1)
        pc=(points-eye)@local[:3,:3];fx,fy,cx,cy=row['intrinsics']
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*[fx,fy]+[cx,cy]
        visible=(pc[:,2]>.03)&(facing>.3)&(uv[:,0]>=0)&(uv[:,0]<args.image_size[0])&(uv[:,1]>=0)&(uv[:,1]<args.image_size[1])
        ids=np.flatnonzero(visible);visible[ids]&=ray.visible(eye,points[ids])
        views.append(dict(name=row['camera'],visible=visible,weight=np.sqrt(np.maximum(facing,0))/(distance/.20),camera_local=local.tolist(),existing=row['camera'] in initial_names))
    existing_views=[v for v in views if v['existing']];views=[v for v in views if not v['existing']]
    center=np.median(points,axis=0);cases=[];controls={};vertex_controls={}
    def edit_displacement(xyz,axis):
        sign=np.tanh((xyz[:,axis]-center[axis])/.008)
        displacement=np.zeros_like(xyz);displacement[:,axis]=sign
        if axis==2:displacement*=((1-np.tanh((xyz[:,2]-center[2])/.01))*.5)[:,None]
        return displacement
    for name,axis in [('lateral_surface',0),('rear_surface',2)]:
        # Smooth independent edit operators on the same current generated mesh.
        displacement=edit_displacement(points,axis)
        controls[name]=displacement
        vertex_controls[name]=edit_displacement(mesh.vertices,axis)
        surface=(displacement*.004).reshape(-1,1)
        scored=[]
        for view in views:
            ids=view['visible'];sensitivity=np.sum(normals*displacement,axis=1)*.004
            scored.append(dict(name=view['name'],jacobian=(sensitivity[ids]*view['weight'][ids])[:,None],cost_seconds=1.,feasible=bool(ids.sum()>100)))
        current_rows=[]
        for view in existing_views:
            ids=view['visible'];sensitivity=np.sum(normals*displacement,axis=1)*.004
            current_rows.append((sensitivity[ids]*view['weight'][ids])[:,None])
        existing=np.concatenate(current_rows) if current_rows else np.zeros((0,1))
        ranking=rank_edit_views(existing,scored,surface,feature_sigma=.001)
        ranking['existing_feature_rows']=len(existing)
        cases.append(dict(edit=name,ranking=ranking))
    planning=dict(cases=cases,model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  future_images_opened=False,GT_read=False,parameter_range_m=.004,
                  weighted_fit=args.weighted_fit,
                  condition_on_initial=args.condition_on_initial,
                  validation_ids=args.validation_ids,
                  initial_ids=args.initial_ids,observations=str(args.observations),image_size=args.image_size,
                  scope='Generated-surface visibility and edit-normal sensitivity; uniform abstract action costs, no robot IK.')
    (out/'frozen_plan.json').write_text(json.dumps(planning,indent=2))
    # Measurement access begins only after the decision artifact is frozen.
    measured={}
    for row in candidates+validation+initial:
        rgb=np.array(Image.open(row['rgb']).convert('RGB'));depth=np.load(row['depth_npy']);mask=np.load(row['mask_npy'])
        if list(rgb.shape[1::-1])!=args.image_size:raise ValueError('Declared camera dimensions differ from acquired image')
        world,normal,_=surface_packet([row],[rgb],[mask],[depth],table_height_m=None)
        if len(world)<120:raise ValueError('Insufficient measured surface; refuse empty/NaN evaluation')
        pose=transform(row['object_pos_xyz'],row['object_quat_wxyz'])
        local=(world-pose[:3,3])@pose[:3,:3];n=normal@pose[:3,:3]
        measured[row['camera']]=(local,n,cKDTree(local))
    validation_points=np.concatenate([measured[r['camera']][0] for r in validation])
    validation_normals=np.concatenate([measured[r['camera']][1] for r in validation])
    validation_tree=cKDTree(validation_points)
    results=[]
    for case in cases:
        displacement=controls[case['edit']]
        for perturbation in [-.002, .002]:
            current=points+displacement*perturbation
            trials=[]
            for view in views:
                if not next(c for c in case['ranking']['candidates'] if c['name']==view['name'])['feasible']:continue
                ids=view['visible'];observed,n,tree=measured[view['name']]
                training_packets=[]
                for training_view in [view]+existing_views:
                    mask=training_view['visible'];obs,normal,lookup=measured[training_view['name']]
                    distance,_=lookup.query(current[mask]);support=distance<.008
                    if support.sum()<80:raise ValueError('Insufficient fixed fitting support')
                    sample=current[mask][support];control=displacement[mask][support]
                    weight=training_view['weight'][mask][support]**2 if args.weighted_fit else np.ones(support.sum())
                    training_packets.append((sample,control,obs,normal,lookup,weight))
                def loss(delta):
                    residuals=[];weights=[]
                    for sample,control,obs,normal,lookup,weight in training_packets:
                        candidate=sample+control*delta
                        _,idx=lookup.query(candidate)
                        residuals.append(np.sum((candidate-obs[idx])*normal[idx],axis=1))
                        weights.append(weight)
                    return float(np.average(np.minimum(np.concatenate(residuals)**2,.004**2),weights=np.concatenate(weights)))
                fit=minimize_scalar(loss,bounds=(-.004,.004),method='bounded',options={'xatol':1e-6})
                delta=float(fit.x);before=loss(0);after=loss(delta)
                # Common validation camera is not used in view ranking or fitting.
                obs,n,tree=validation_points,validation_normals,validation_tree
                distance,index=tree.query(current)
                common=distance<.008
                def validation_loss(value):
                    sample=current[common]+displacement[common]*value
                    distance,idx=tree.query(sample)
                    residual=np.sum((sample-obs[idx])*n[idx],axis=1)
                    return float(np.mean(np.minimum(residual**2,.004**2)))
                vb=validation_loss(0);va=validation_loss(delta)
                accepted=after<before*.95 and va<=vb+1e-8
                prediction=next(r['score'] for r in case['ranking']['candidates'] if r['name']==view['name'])
                trials.append(dict(camera=view['name'],delta_m=delta,training_before_m2=before,training_after_m2=after,
                                   validation_before_m2=vb,validation_after_m2=va,actual_reduction_m2=vb-va,
                                   predicted_score=prediction,edit_accepted=accepted))
            selected=next(r for r in trials if r['camera']==case['ranking']['selected'])
            correlation=spearmanr([r['predicted_score'] for r in trials],[r['actual_reduction_m2'] for r in trials])
            best=max(r['actual_reduction_m2'] for r in trials)
            # Export the executable whole-mesh edit; samples alone are not an asset.
            directory=out/(case['edit']+('_minus' if perturbation<0 else '_plus'))
            directory.mkdir()
            before_mesh=mesh.copy();before_mesh.vertices+=vertex_controls[case['edit']]*perturbation
            edited=before_mesh.copy();edited.vertices+=vertex_controls[case['edit']]*selected['delta_m']
            before_mesh.export(directory/'before.ply');edited.export(directory/'candidate.ply')
            (edited if selected['edit_accepted'] else before_mesh).export(directory/'accepted.ply')
            scores=np.array([r['predicted_score'] for r in trials])
            spread=float((scores.max()-scores.min())/max(scores.max(),1e-30))
            results.append(dict(edit=case['edit'],planted_perturbation_m=perturbation,selected=selected,
                                spearman_prediction_actual=float(correlation.statistic) if np.isfinite(correlation.statistic) else None,
                                regret_m2=best-selected['actual_reduction_m2'],trials=trials,
                                predicted_gain_relative_spread=spread,
                                ranking_nearly_tied_at_one_percent=spread<.01,
                                ranking_confidence_calibrated=False,
                                mesh_artifact=str(directory.relative_to(out)/'accepted.ply'),
                                mesh_sha256=hashlib.sha256((directory/'accepted.ply').read_bytes()).hexdigest()))
    report=dict(API_calls=0,new_robot_episode=False,real_robot_photos=False,simulator_acquired_RGBD=True,
                ideal_correspondences=False,actual_depth_masks_used=True,GT_mesh_read=False,
                weighted_fit=args.weighted_fit,
                condition_on_initial=args.condition_on_initial,
                fitting_support='Frozen before optimization per view; hard samples cannot leave the objective after editing',
                view_choice_changes=cases[0]['ranking']['selected']!=cases[1]['ranking']['selected'],
                results=results,validation_cameras=[r['camera'] for r in validation],
                E3_quality_gate_passed=all(r['spearman_prediction_actual'] is not None and r['spearman_prediction_actual']>=.5 for r in results),
                limitations=['Known development object and ideal static camera calibration; not unseen-object success.',
                             'Two continuous edits with planted perturbations; no semantic part/operator discovery.',
                             'Measured nearest-surface associations and local depth-plane loss; not color or complete-asset acceptance.',
                             'Validation view used for edit acceptance; not an untouched final test.',
                             'No new physical acquisition, actual action timing, model decision or complete C2 policy integration.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('results','limitations')}))
    print(json.dumps([dict(edit=r['edit'],perturbation=r['planted_perturbation_m'],selected=r['selected']['camera'],accepted=r['selected']['edit_accepted'],correlation=r['spearman_prediction_actual']) for r in results]))


if __name__=='__main__':main()
