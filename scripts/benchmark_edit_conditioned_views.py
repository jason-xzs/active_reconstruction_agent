"""Zero-API E2 smoke test, with ideal correspondences and orthographic cameras.

This is a synthetic mechanism check, NOT a reconstruction benchmark score.
Same current box, initial view and candidate cameras; only edit freedom changes.
"""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from motion.edit_conditioned_views import normalized_jacobian,rank_edit_views


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    signs=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]],float)
    initial=signs*np.array([.02,.015,.01]);camera_axes={'front':[0,1],'side':[2,1]};scale=4000.;sigma=.5
    reports=[]
    for edit,axis in [('width',0),('depth',2)]:
        def mesh(p):
            result=initial.copy();result[:,axis]+=signs[:,axis]*p[0];return result
        def feature(camera,p):return mesh(p)[:,camera_axes[camera]]*scale
        surface=normalized_jacobian(mesh,[0.],[.004])
        observed=normalized_jacobian(lambda p:feature('front',p),[0.],[.004])
        candidates=[dict(name=name,jacobian=normalized_jacobian(lambda p:feature(name,p),[0.],[.004]),cost_seconds=1.,feasible=True) for name in camera_axes]
        ranking=rank_edit_views(observed,candidates,surface,feature_sigma=sigma)
        errors={p:[] for p in ['fixed_front','fixed_side','random','edit_conditioned']}
        for seed in range(24):
            rng=np.random.default_rng(seed);truth=rng.uniform(-.003,.003)
            # Paired noise and measurements are evaluation-only, generated AFTER
            # the planner made its choice without truth or future observations.
            initial_rgb=feature('front',[truth]).ravel()+rng.normal(0,sigma,16)
            future={name:feature(name,[truth]).ravel()+rng.normal(0,sigma,16) for name in camera_axes}
            choices={'fixed_front':'front','fixed_side':'side','random':rng.choice(list(camera_axes)), 'edit_conditioned':ranking['selected']}
            for policy,camera in choices.items():
                selected=next(c for c in candidates if c['name']==camera)
                j=np.vstack([observed,selected['jacobian']]);residual=np.r_[initial_rgb-feature('front',[0]).ravel(),future[camera]-feature(camera,[0]).ravel()]
                q=np.linalg.solve(j.T@j/sigma**2+np.eye(1),j.T@residual/sigma**2)
                estimated=mesh(q*.004);actual=mesh([truth]);errors[policy].append(float(np.sqrt(np.mean(np.sum((estimated-actual)**2,axis=1)))*1000))
        reports.append(dict(edit=edit,ranking=ranking,paired_trials=24,mean_surface_point_error_mm={p:float(np.mean(v)) for p,v in errors.items()},trial_errors_mm=errors))
    report=dict(API_calls=0,robot_executed=False,formal_benchmark=False,oracle_correspondences=True,orthographic_projection=True,
        target_C2_test='E2: same state/cameras, different allowed edit coordinates',cases=reports,
        surface_metric='Eight equally weighted box corners, not an area integral',
        selected_view_changes=reports[0]['ranking']['selected']!=reports[1]['ranking']['selected'],
        limitations=['Known point correspondences and calibrated projection; no segmentation, occlusion, pose drift, material or motion feasibility.',
          'One continuous edit parameter per case; does not test operator replacement, topology decisions or real object capture.'],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/motion/edit_conditioned_views.py']})
    (args.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({r['edit']:dict(selected=r['ranking']['selected'],errors=r['mean_surface_point_error_mm']) for r in reports},indent=2))


if __name__=='__main__':main()
