"""Select one native observed RGB sample per mesh vertex, preserving geometry.

TSDF color averages can blend different surfaces under uncertain poses. This
bounded alternative uses measured depth, first-hit visibility, and image quality
for source selection. It does not repair pose/geometry or invent hidden texture.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from geometry.model_ray_visibility import ModelRayVisibility
from sensing.uncalibrated_input import load_pose_free


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--all-views',action='store_true',help='Diagnostic ablation only: bypass the accepted-pose filter')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());data=load_pose_free(a.inputs)
    report=json.loads((a.source/'report.json').read_text())
    if report.get('input_manifest_sha256')!=hashlib.sha256(a.inputs.read_bytes()).hexdigest():raise ValueError('Stale source input manifest')
    mesh=trimesh.load(a.source/'candidate.ply',force='mesh',process=False);v=mesh.vertices;n=mesh.vertex_normals
    original=np.array(mesh.visual.vertex_colors);colors=original.copy();chosen=np.full(len(v),-1,int);best=np.zeros(len(v));visibility=ModelRayVisibility(v,mesh.faces)
    by_view=[]
    from scipy.ndimage import distance_transform_edt,map_coordinates
    accepted=set(report['fused_view_ids'])
    for i,r in enumerate(data['records']):
        if not a.all_views and i not in accepted:continue
        t=np.array(report['T_reference_camera'][i]);pc=(v-t[:3,3])@t[:3,:3];fx,fy,cx,cy=r['intrinsics'];z=pc[:,2]
        uv=pc[:,:2]/np.maximum(z[:,None],1e-9)*[fx,fy]+[cx,cy]
        rgb=np.array(Image.open(r['rgb']).convert('RGB'));d=np.load(r['depth_npy']);m=np.load(r['mask_npy']).astype(bool);h,w=m.shape
        valid=(z>.03)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2)
        ids=np.flatnonzero(valid);xy=np.rint(uv[ids]).astype(int);depth=d[xy[:,1],xy[:,0]];edge=distance_transform_edt(m)
        ok=m[xy[:,1],xy[:,0]]&np.isfinite(depth)&(depth>0)&(abs(depth-z[ids])<.003)&(edge[xy[:,1],xy[:,0]]>=2)
        ids=ids[ok]
        ids=ids[visibility.visible(t[:3,3],v[ids],tolerance_m=.0003)]
        xy=np.rint(uv[ids]).astype(int);error=abs(d[xy[:,1],xy[:,0]]-z[ids]);direction=t[:3,3]-v[ids];direction/=np.linalg.norm(direction,axis=1)[:,None]
        incidence=np.abs((n[ids]*direction).sum(1));score=incidence**2*(min(fx,fy)/z[ids])**2*np.exp(-error/.0015)*np.minimum(1,edge[xy[:,1],xy[:,0]]/5)
        use=score>best[ids];selected=ids[use];best[selected]=score[use];chosen[selected]=i
        for c in range(3):colors[selected,c]=np.rint(map_coordinates(rgb[:,:,c].astype(float),[uv[selected,1],uv[selected,0]],order=1,mode='nearest')).astype('uint8')
        by_view.append(dict(view_id=i,depth_visible_vertices=len(ids),selected_at_step=len(selected)))
    mesh.visual.vertex_colors=colors;mesh.export(out/'candidate.ply')
    copied=trimesh.load(out/'candidate.ply',force='mesh',process=False)
    if not np.array_equal(mesh.faces,copied.faces) or not np.allclose(mesh.vertices,copied.vertices,atol=1e-7,rtol=0):raise ValueError('Color edit changed mesh geometry')
    for f in a.source.iterdir():
        if f.name=='processed_depths.npz' or f.name.startswith('input_'):shutil.copy2(f,out/f.name)
    report.update(appearance_source='Single best native RGB per vertex, depth and self-visibility checked; original color retained when unsupported',offline_variant_only=True,GT_used=False,API_calls=0)
    (out/'report.json').write_text(json.dumps(report,indent=2));np.save(out/'vertex_source_view.npy',chosen)
    audit=dict(geometry_preserved=True,source=str(a.source.resolve()),source_mesh_sha256=hashlib.sha256((a.source/'candidate.ply').read_bytes()).hexdigest(),
        colored_vertices=int((chosen>=0).sum()),total_vertices=len(chosen),changed_vertices=int((np.abs(colors[:,:3].astype(float)-original[:,:3]).max(1)>1).sum()),
        accepted_pose_filter=not a.all_views,by_view=by_view,selected_source_counts={str(i):int((chosen==i).sum()) for i in np.unique(chosen)},
        input_manifest_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),GT_read=False,API_calls=0,
        limitations='Estimated poses can still assign the wrong surface. Existing geometry and unsupported original colors retained. No hidden-surface texture claim.')
    (out/'color_reprojection.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit))


if __name__=='__main__':main()
