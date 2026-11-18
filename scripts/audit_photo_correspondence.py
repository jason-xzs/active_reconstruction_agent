"""Blender: trace acquired photo pixels into a generated texture, without GT."""
import argparse,json,sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector,Quaternion
from mathutils.bvhtree import BVHTree


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--index',type=int,required=True);p.add_argument('--roi',type=int,nargs=4,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    row=json.loads(a.observations.read_text().splitlines()[a.index]);bpy.ops.wm.open_mainfile(filepath=str(a.scene.resolve()))
    source=bpy.data.images.load(row['rgb'],check_existing=False);w,h=source.size
    raw=np.array(source.pixels[:]).reshape(h,w,4)[::-1,:,:3];x0,y0,x1,y1=a.roi
    if not 0<=x0<x1<=w or not 0<=y0<y1<=h:raise ValueError('Invalid acquired ROI')
    depth=np.load(row['depth_npy']);mask=np.load(row['mask_npy']).astype(bool)
    triangles=[];uvs=[];textures=[];face_textures=[]
    for obj in bpy.context.scene.objects:
        if obj.type!='MESH':continue
        mesh=obj.data;mesh.calc_loop_triangles();images=[]
        for mat in mesh.materials:
            nodes=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image] if mat and mat.use_nodes else []
            if len(nodes)!=1:raise ValueError('Diagnostic requires one baked image per material')
            image=nodes[0].image;tw,th=image.size
            images.append(len(textures));textures.append(np.array(image.pixels[:],dtype=np.float32).reshape(th,tw,4)[:,:,:3])
        for tri in mesh.loop_triangles:
            triangles.append([obj.matrix_world@mesh.vertices[i].co for i in tri.vertices])
            uvs.append([mesh.uv_layers.active.data[i].uv[:] for i in tri.loops]);face_textures.append(images[tri.material_index])
    triangles=np.asarray(triangles);uvs=np.asarray(uvs)
    bvh=BVHTree.FromPolygons([Vector(v) for v in triangles.reshape(-1,3)],np.arange(len(triangles)*3).reshape(-1,3).tolist(),all_triangles=True)
    rc=np.asarray(Quaternion(row['camera_quat_wxyz']).to_matrix());ro=np.asarray(Quaternion(row['object_quat_wxyz']).to_matrix())
    tc=np.asarray(row['camera_pos_xyz']);to=np.asarray(row['object_pos_xyz']);eye=(tc-to)@ro
    fx,fy,cx,cy=row['intrinsics'];shape=(y1-y0,x1-x0)
    sampled=np.ones((*shape,3));facing=np.zeros(shape);gap=np.full(shape,np.nan);hits=np.zeros(shape,bool)
    source_step=np.full(shape,np.nan);face_steps={}
    for y in range(y0,y1):
        for x in range(x0,x1):
            if not mask[y,x]:continue
            ray=np.array([(x-cx)/fx,(y-cy)/fy,1.])@rc.T@ro;ray/=np.linalg.norm(ray)
            location,normal,index,distance=bvh.ray_cast(Vector(eye),Vector(ray))
            if location is None:continue
            at=np.asarray(location);v=triangles[index];delta=at-v[0];e=np.array([v[1]-v[0],v[2]-v[0]])
            bary=np.linalg.lstsq(e.T,delta,rcond=None)[0];uv=np.array([1-bary.sum(),*bary])@uvs[index]
            tex=textures[face_textures[index]];th,tw=tex.shape[:2];q=uv*[tw,th]-.5
            ij=np.floor(q).astype(int);d=q-ij;xx,yy=ij;dx,dy=d
            color=(tex[yy%th,xx%tw]*(1-dx)*(1-dy)+tex[yy%th,(xx+1)%tw]*dx*(1-dy)
                +tex[(yy+1)%th,xx%tw]*(1-dx)*dy+tex[(yy+1)%th,(xx+1)%tw]*dx*dy)
            i,j=y-y0,x-x0;sampled[i,j]=color;facing[i,j]=np.dot(np.asarray(normal),-ray)
            pc=(at@ro.T+to-tc)@rc;gap[i,j]=pc[2]-depth[y,x];hits[i,j]=True
            if index not in face_steps:
                projected=(v@ro.T+to-tc)@rc
                projected=projected[:,:2]/projected[:,2,None]*[fx,fy]+[cx,cy]
                e_raw=projected[1:]-projected[0];e_uv=(uvs[index][1:]-uvs[index][0])*[tw,th]
                face_steps[index]=float(np.linalg.svd(np.linalg.solve(e_uv,e_raw),compute_uv=False).max())
            source_step[i,j]=face_steps[index]
    np.savez_compressed(out/'pixel_audit.npz',source_rgb=raw[y0:y1,x0:x1],texture_rgb=sampled,
        facing=facing,depth_gap_m=gap,hits=hits,source_pixels_per_atlas_texel=source_step)
    error=np.abs(sampled-raw[y0:y1,x0:x1]).mean(2)
    report=dict(observation_index=a.index,raw_roi=a.roi,hit_pixels=int(hits.sum()),
        texture_rgb_MAE=float(error[hits].mean()),facing_below_point6_fraction=float((facing[hits]<.6).mean()),
        depth_gap_p95_mm=float(np.quantile(np.abs(gap[hits]),.95)*1000),
        source_pixels_per_atlas_texel_quantiles=np.quantile(source_step[hits],[.5,.9,.95,1]).tolist(),
        scope=__doc__,GT_read=False,API_calls=0)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(report)


if __name__=='__main__':main()
