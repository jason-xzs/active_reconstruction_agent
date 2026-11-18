"""Global coordinate repair from already supplied calibrated masks, no target CAD.

This corrects gross translation/scale mistakes before attempting local edits.
It cannot repair wrong topology, discover parts or certify complete geometry.
"""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np,trimesh
from scipy.optimize import minimize
from geometry.rgb_silhouette_fit import silhouette


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validation-ids',type=int,nargs='+',default=[2,6]);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cal=json.loads((a.inputs/'cameras.json').read_text());views=cal['views']
    rows=json.loads((a.inputs/'rgbd_calibration.json').read_text())['color_observations']
    # Read shared foreground masks only. No depth arrays or evaluation files.
    masks=[np.load(r['mask_npy'],allow_pickle=False).astype(bool) for r in rows]
    if len(views)!=len(masks):raise ValueError('Each calibrated view requires its own supplied mask')
    for view,mask in zip(views,masks):
        if mask.shape!=(view['height'],view['width']) or mask.sum()<30:
            raise ValueError('Invalid supplied foreground mask')
        if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
            raise ValueError('Truncated silhouettes do not constrain a global scale fit')
    train=[i for i,v in enumerate(views) if v['id'] not in a.validation_ids]
    valid=[i for i,v in enumerate(views) if v['id'] in a.validation_ids]
    if len(train)<3 or not valid:raise ValueError('Need three fitting views and independent checking views')
    mesh=trimesh.load(a.source/'mesh.ply',force='mesh',process=False);pivot=mesh.bounds.mean(0)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or max(mesh.extents)<=0:
        raise ValueError('Need finite nonempty generated geometry')
    # A common 3D centre from image centroids supplies only a coarse start.
    A=[];b=[]
    for i in train:
        v=views[i];yy,xx=np.where(masks[i]);fx,fy,cx,cy=v['intrinsics']
        ray=np.array([(xx.mean()-cx)/fx,(yy.mean()-cy)/fy,1.])@np.array(v['camera_rotation_ros_to_object']).T
        ray/=np.linalg.norm(ray);proj=np.eye(3)-np.outer(ray,ray);A.append(proj);b.append(proj@v['camera_position_object'])
    center=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0]
    extent=float(np.max(mesh.extents))
    def vertices(x):return (mesh.vertices-pivot)*x[0]+pivot+x[1:]*extent
    def scores(x,indices):
        result=[]
        for i in indices:
            rendered=silhouette(vertices(x),mesh.faces,views[i]);observed=masks[i]
            result.append(float((rendered&observed).sum()/max(1,(rendered|observed).sum())))
        return result
    def loss(x):
        try:return 1-float(np.mean(scores(x,train)))
        except ValueError:return 2.
    baseline=np.r_[1.,0.,0.,0.];starts=[baseline,np.r_[1.,(center-pivot)/extent]]
    fits=[minimize(loss,x,method='Powell',bounds=[(.5,1.5),(-1.,1.),(-1.,1.),(-1.,1.)],
        options=dict(maxfev=1200,xtol=1e-4,ftol=1e-6)) for x in starts]
    fit=min(fits,key=lambda r:r.fun);x=fit.x
    T=np.eye(4);T[:3,:3]*=x[0];T[:3,3]=pivot*(1-x[0])+x[1:]*extent
    plan=dict(transform=T.tolist(),scale=float(x[0]),translation_about_pivot_m=(x[1:]*extent).tolist(),
        train_view_ids=[views[i]['id'] for i in train],validation_view_ids=a.validation_ids,
        training_iou_before=scores(baseline,train),training_iou_after=scores(x,train),
        validation_used_for_optimization=False,source_mesh_sha256=hashlib.sha256((a.source/'mesh.ply').read_bytes()).hexdigest(),
        input_mask_sha256=[hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest() for r in rows],
        GT_read=False,depth_values_read=False,API_calls=0)
    (out/'frozen_fit.json').write_text(json.dumps(plan,indent=2))
    vb=scores(baseline,valid);va=scores(x,valid)
    accepted=bool(np.mean(plan['training_iou_after'])>np.mean(plan['training_iou_before'])+.005
        and np.mean(va)>np.mean(vb)+.005 and min(np.array(va)-vb)>=-.02)
    candidate=mesh.copy();candidate.apply_transform(T);candidate.export(out/'candidate.ply')
    report=dict(**plan,validation_iou_before=vb,validation_iou_after=va,repair_accepted=accepted,full_asset_accepted=False,
        source_scene=str((a.source/'scene.blend').resolve()),output=str(out),
        scope='Global similarity correction from shared observed masks; unchanged topology and part IDs. Validation views were also available to the earlier generative Agent, so this is a repair check, not an untouched final test.')
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
