"""Calibrated six-view RGB silhouette baseline, with input-derived bounds."""
from _bootstrap import ROOT
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np,trimesh
from skimage.measure import marching_cubes


def build(records,voxel):
    cameras=[];rays=[];centres=[]
    for r in records:
        t=np.array(r['T_object_camera']);mask=np.load(r['mask']);k=np.array(r['intrinsics']);y,x=np.where(mask)
        ray=np.array([(np.median(x)-k[2])/k[0],(np.median(y)-k[3])/k[1],1.]);ray=t[:3,:3]@ray;ray/=np.linalg.norm(ray)
        rays.append(ray);centres.append(t[:3,3]);cameras.append((t,k,mask))
    matrices=np.eye(3)[None]-np.einsum('ni,nj->nij',rays,rays);centre=np.linalg.lstsq(matrices.sum(0),np.einsum('nij,nj->i',matrices,centres),rcond=None)[0]
    radii=[]
    for t,k,mask in cameras:
        pc=(centre-t[:3,3])@t[:3,:3];y,x=np.where(mask)
        radii.append(max(np.ptp(x)/k[0],np.ptp(y)/k[1])*pc[2]*.8)
    radius=max(radii);lo=centre-radius;hi=centre+radius
    if not .01<radius<1:raise ValueError('Unbounded silhouette search volume')
    def occupancy(low,high,step):
        dims=np.ceil((high-low)/step).astype(int)+1
        if np.prod(dims)>12000000:raise ValueError('Voxel budget exceeded')
        grid=np.stack(np.meshgrid(*[low[i]+np.arange(dims[i])*step for i in range(3)],indexing='ij'),axis=-1).reshape(-1,3);inside=np.ones(len(grid),bool)
        for t,k,mask in cameras:
            ids=np.flatnonzero(inside);pc=(grid[ids]-t[:3,3])@t[:3,:3];uv=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]).astype(int);h,w=mask.shape
            valid=(pc[:,2]>.01)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);ok=np.flatnonzero(valid);valid[ok]&=mask[uv[ok,1],uv[ok,0]];inside[ids]=valid
        return grid,inside,dims
    coarse=.003;grid,inside,_=occupancy(lo,hi,coarse)
    if inside.sum()<20:raise ValueError('No consistent silhouette intersection')
    lo=grid[inside].min(0)-2*coarse;hi=grid[inside].max(0)+2*coarse
    grid,inside,dims=occupancy(lo,hi,voxel);field=np.pad(inside.reshape(tuple(dims)),1).astype(np.uint8)
    vertices,faces,_,_=marching_cubes(field,.5,spacing=(voxel,)*3);vertices+=lo-voxel
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    if mesh.volume<0:mesh.invert()
    return mesh,dict(voxel_m=voxel,input_derived_search_center=centre.tolist(),input_derived_search_radius_m=radius,refined_bounds=[lo.tolist(),hi.tolist()],occupied_voxels=int(inside.sum()),silhouette_views=len(records))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--voxel-m',type=float,default=.001);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);protocol=json.loads((a.input/'protocol.json').read_text());started=time.monotonic()
    if protocol.get('sensor_depth_used') is not False or protocol.get('GT_geometry_used_for_generation') is not False:raise ValueError('Need audited RGB input')
    mesh,report=build(protocol['records'],a.voxel_m);mesh.export(out/'mesh.ply');mesh.export(out/'mesh.obj')
    meta=dict(method='Calibrated RGB visual hull',episode_status='completed',API_calls=0,sensor_depth_used=False,GT_pose_used_for_generation=True,GT_geometry_used_for_generation=False,
        image_ids=protocol['image_ids'],holdout_images_read=False,robot_reexecuted=False,new_agent_episode=False,part_instances_produced=False,
        source_protocol_sha256=hashlib.sha256((a.input/'protocol.json').read_bytes()).hexdigest(),mesh_sha256=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest(),
        geometry_seconds=time.monotonic()-started,limitations='Cannot recover concavities not constrained by silhouettes; no generated-mesh or target-CAD clipping.')
    report.update(**meta);(out/'protocol.json').write_text(json.dumps(report,indent=2));(out/'metadata.json').write_text(json.dumps(meta,indent=2));(out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
