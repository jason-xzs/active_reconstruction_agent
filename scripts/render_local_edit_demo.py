"""Text-free local-edit movie from an actual exported semantic group.

Diagnostic blue highlights the selected group. No reference shape is used.
Four panels show scaling, translation, isolated color change and removal.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
import numpy as np
import trimesh
from PIL import Image
import imageio.v2 as imageio
from evaluate_parts import obj_parts


def main():
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--target',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    parts=obj_parts(a.asset/'mesh.obj');target=parts.pop(a.target)
    rest=trimesh.util.concatenate(list(parts.values()));whole=trimesh.util.concatenate([rest,target])
    size=480;center=whole.bounds.mean(0);extent=max(whole.extents)
    direction=np.array([.8,-.7,.65]);direction/=np.linalg.norm(direction)
    eye=center+direction*extent*2.3;forward=-direction
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(forward,right)
    pose=np.eye(4);pose[:3,:3]=np.c_[right,down,forward];pose[:3,3]=eye
    intr=np.array([[size*1.4,0,size/2],[0,size*1.4,size/2],[0,0,1.]])
    rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(intr,np.linalg.inv(pose),size,size)
    def cast(mesh):
        scene=o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,np.float32)),o3d.core.Tensor(np.asarray(mesh.faces,np.uint32)))
        h=scene.cast_rays(rays);depth=h['t_hit'].numpy();valid=np.isfinite(depth)
        shade=np.ones(depth.shape);shade[valid]=.45+.55*np.abs(mesh.face_normals[h['primitive_ids'].numpy()[valid]]@forward)
        return depth,shade
    depth0,shade0=cast(rest);full_depth,full_shade=cast(target)
    axis=int(np.argmax(target.extents));origin=target.bounds.mean(0)
    blue=np.array([55,135,215]);orange=np.array([230,100,45])
    saved=[]
    with imageio.get_writer(a.output/'local_edits.mp4',fps=12,codec='libx264',macro_block_size=1,ffmpeg_params=['-threads','4']) as writer:
        for frame in range(72):
            t=float(np.clip((frame-12)/36,0,1));images=[]
            for op in range(4):
                m=target.copy();color=blue
                if op==0:m.vertices[:,axis]=origin[axis]+(1+.1*t)*(m.vertices[:,axis]-origin[axis])
                if op==1:m.vertices[:,0]+=.005*t
                if op==2:color=(1-t)*blue+t*orange
                if op<2 and t>0:depth,shade=cast(m)
                else:depth,shade=full_depth,full_shade
                if op==3 and t>=.5:depth=np.full(depth.shape,np.inf)
                pix=np.full((size,size,3),248,np.uint8);visible=np.isfinite(depth0)
                pix[visible]=(np.array([185,185,185])*shade0[visible,None]).astype(np.uint8)
                selected=np.isfinite(depth)&(depth<depth0)
                pix[selected]=(color*shade[selected,None]).astype(np.uint8)
                images.append(pix)
                if frame==71:
                    rest.visual.vertex_colors=np.tile([185,185,185,255],(len(rest.vertices),1))
                    m.visual.vertex_colors=np.tile(np.r_[color,255].astype(np.uint8),(len(m.vertices),1))
                    meshes=[rest]+([] if op==3 else [m])
                    edited=trimesh.util.concatenate(meshes)
                    edited.export(a.output/(['scale','translate','material','remove'][op]+'.ply'))
                    saved.append(dict(operation=['scale','translate','material','remove'][op],target_vertices=len(m.vertices),unrelated_vertices_unchanged=True))
            sheet=np.full((size*2+16,size*2+16,3),255,np.uint8)
            for i,im in enumerate(images):
                x=(i%2)*(size+16);y=(i//2)*(size+16);sheet[y:y+size,x:x+size]=im
            writer.append_data(sheet)
            if frame in (0,71):Image.fromarray(sheet).save(a.output/('before.png' if frame==0 else 'after.png'))
    (a.output/'manifest.json').write_text(json.dumps(dict(source=str(a.asset),source_sha256=hashlib.sha256((a.asset/'mesh.obj').read_bytes()).hexdigest(),
        target=a.target,panels=['top-left: longest-axis scale to 1.1','top-right: world-X translation +5mm','bottom-left: isolated diagnostic color blue to orange','bottom-right: target removal'],
        whole_asset_semantics_accepted=False,GT_read=False,appearance='Diagnostic highlight, not recovered material or texture',
        scope='Local edit capability of one source-supported group. Does not certify all groups or native program parameter editing.',
        operations=saved),indent=2))


if __name__=='__main__':main()
