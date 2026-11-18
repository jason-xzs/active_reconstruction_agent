"""Shared-camera gray geometry review of frozen aligned baseline outputs."""
from _bootstrap import ROOT
import argparse,json,sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    names=['drill','clamp','assembly11'];methods=['reference','raw_tsdf','estimated_tsdf','viga','procedura','codex']
    labels=['Reference','DA3 + TSDF','Overlap TSDF','VIGA','Procedura','Codex + measured mesh']
    scenes={};bounds={}
    for name in names:
        case=a.root/name;source=Path(json.loads((case/'source_selection.json').read_text())['source'])
        reference=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
        bounds[name]=(reference.bounds.mean(0),float(max(reference.extents)))
        for method in methods:
            mesh=reference if method=='reference' else trimesh.load(case/'offline_evaluation'/(method+'_aligned.ply'),force='mesh',process=False)
            scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.core.Tensor(np.array(mesh.vertices,np.float32)),o3d.core.Tensor(np.array(mesh.faces,np.uint32)))
            scenes[name,method]=(scene,np.array(mesh.face_normals))
    size=256;header=48;rowheight=284;width=len(methods)*size;height=header+len(names)*rowheight
    font=ImageFont.load_default()
    out=a.root/'review';out.mkdir(exist_ok=True)
    writer=imageio.get_writer(out/'geometry_comparison.mp4',fps=6,macro_block_size=1,ffmpeg_params=['-threads','4'])
    try:
        for frame in range(24):
            sheet=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(sheet)
            draw.text((8,5),'Geometry only | same cameras and scale | rigid alignment, no scale fitting | fixed-record diagnostic',fill='black',font=font)
            for col,label in enumerate(labels):draw.text((col*size+8,27),label,fill='black',font=font)
            for row,name in enumerate(names):
                center,extent=bounds[name];angle=(frame/24*2*np.pi)+np.pi/4
                offset=np.array([np.cos(angle)*.84,np.sin(angle)*.84,.54])*extent*2.8;eye=center+offset
                forward=-offset/np.linalg.norm(offset);right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(forward,right)
                camera=np.eye(4);camera[:3,:3]=np.array([right,down,forward]).T;camera[:3,3]=eye
                intrinsic=np.array([[320,0,size/2],[0,320,size/2],[0,0,1.]])
                rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(intrinsic,np.linalg.inv(camera),size,size)
                for col,method in enumerate(methods):
                    scene,normals=scenes[name,method];hit=scene.cast_rays(rays);valid=np.isfinite(hit['t_hit'].numpy())
                    ids=hit['primitive_ids'].numpy()[valid];light=np.array([.4,-.6,.7]);light/=np.linalg.norm(light)
                    shade=np.clip(145+75*np.abs(normals[ids]@light),0,255).astype(np.uint8)
                    image=np.full((size,size,3),245,np.uint8);image[valid]=shade[:,None]
                    sheet.paste(Image.fromarray(image),(col*size,header+row*rowheight+24))
                draw.text((8,header+row*rowheight+3),name,fill='black',font=font)
            if frame==0:sheet.save(out/'geometry_comparison.jpg',quality=93)
            writer.append_data(np.array(sheet))
    finally:writer.close()
    (out/'protocol.json').write_text(json.dumps(dict(appearance_evaluated=False,
        shared_camera=True,shared_scale=True,alignment='offline whole-object rigid ICP, no rescaling',
        frames=24,GT_evaluation_only=True),indent=2))


if __name__=='__main__':main()
