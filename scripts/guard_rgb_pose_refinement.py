"""Retain only bounded, reprojection-improving independent fixed-point poses."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np


def guard(source,proposal,output):
    source=Path(source);proposal=Path(proposal);output=Path(output)
    if output.exists():raise ValueError('Guard output already exists')
    result=json.loads(proposal.read_text());protocol=json.loads((source/'protocol.json').read_text())
    if result.get('GT_read') is not False or result.get('sensor_depth_used') is not False or not result.get('fixed_triangulated_points'):
        raise ValueError('Per-view rollback requires RGB-only optimization with fixed metric points')
    sys.path.insert(0,os.getenv('PYCOLMAP_ROOT',str(WORKSPACE/'omnisugar/software/pycolmap-cuda12')))
    import pycolmap
    model=pycolmap.Reconstruction(str(proposal.parent/'triangulated'))
    records={r['name']:r for r in protocol['records']};images={im.name:im for im in model.images.values()}
    before_all=[];after_all=[];retained=0;rejected=[];audits=[]
    def errors(points,xy,T,K):
        pc=(points-T[:3,3])@T[:3,:3]
        uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-12)*K[:2]+K[2:]
        return np.linalg.norm(uv-xy,axis=1)
    for change in result['changes']:
        name=change['name'];record=records[name];im=images[name]
        tracks=[p for p in im.points2D if p.has_point3D() and p.point3D_id in model.points3D]
        old=np.array(record['T_object_camera']);new=np.array(change['T_object_camera']);K=np.array(record['colmap_intrinsics'])
        # Fixed camera anchors are copied exactly from the protocol. COLMAP's
        # quaternion round trip is not a proposed camera refinement.
        if change['fixed']:
            new=old.copy()
            change.update(T_object_camera=old.tolist(),translation_change_m=0.,rotation_change_deg=0.)
        if not tracks:
            audits.append({'name':name,'retained':bool(change['fixed']),'reason':'fixed_anchor_without_tracks' if change['fixed'] else 'no_tracks'})
            if not change['fixed']:rejected.append(name)
            change.update(T_object_camera=old.tolist(),translation_change_m=0.,rotation_change_deg=0.,fixed_by_guard=True)
            continue
        points=np.array([model.points3D[p.point3D_id].xyz for p in tracks]);xy=np.array([p.xy for p in tracks])
        before=errors(points,xy,old,K);after=errors(points,xy,new,K)
        stats=lambda a:{'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.quantile(a,.95))}
        a,b=stats(before),stats(after)
        bounded=change['translation_change_m']<.02 and change['rotation_change_deg']<15
        improving=bool(np.isfinite(after).all() and b['mean']<=a['mean']+1e-6 and b['median']<=a['median']+1e-6
            and b['p95']<=max(a['p95']*1.1,a['p95']+.1))
        keep=(change['fixed'] and np.allclose(old,new,atol=1e-9,rtol=0)) or (not change['fixed'] and bounded and improving and len(tracks)>=12)
        audits.append({'name':name,'tracks':len(tracks),'retained':keep,'bounded':bounded,'improving':improving,
            'before_reprojection_px':a,'after_proposed_reprojection_px':b})
        before_all.extend(before);after_all.extend(after if keep else before)
        if not keep:
            rejected.append(name)
            change.update(proposed_translation_change_m=change['translation_change_m'],
                proposed_rotation_change_deg=change['rotation_change_deg'],translation_change_m=0.,rotation_change_deg=0.,
                T_object_camera=old.tolist(),fixed_by_guard=True)
        elif not change['fixed'] and (change['translation_change_m']>1e-8 or change['rotation_change_deg']>1e-7):retained+=1
    before_mean=float(np.mean(before_all));after_mean=float(np.mean(after_all))
    result.update(accepted=bool(retained and after_mean<before_mean),
        method='per_view_guarded_fixed_point_RGB_bundle_adjustment',
        unguarded_optimizer_after_mean_reprojection_px=result['after_mean_reprojection_px'],
        before_mean_reprojection_px=before_mean,after_mean_reprojection_px=after_mean,
        per_view_guard={'retained_refinements':retained,'rejected_views_restored':rejected,'audits':audits,
            'fixed_point_independence':'Other poses do not change when an invalid camera update is rolled back; triangulated points were fixed.',
            'proposal':str(proposal),'proposal_sha256':hashlib.sha256(proposal.read_bytes()).hexdigest()},
        limits='Reprojection improvement on fitted RGB tracks is not GT pose accuracy or independent held-out validation. Shape/appearance validation is still required.')
    output.write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--proposal',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=guard(a.source,a.proposal,a.output);print(json.dumps({k:r[k] for k in ('accepted','before_mean_reprojection_px','after_mean_reprojection_px')}))
