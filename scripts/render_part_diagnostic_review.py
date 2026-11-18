"""Common-camera offline part review, preserving metric scale and rigid alignment."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import trimesh
import imageio.v2 as imageio
from evaluate_parts import obj_parts


def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--partitions',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    palette=np.array([[230,104,75],[63,145,211],[86,177,119],[179,110,198],[228,181,69],[60,179,187],[209,102,155],[146,157,73],[102,123,198],[197,142,95],[109,177,164],[183,118,130],[145,142,205],[115,145,169]])/255
    sources=[('Reference: 11 CAD parts',obj_parts(a.reference),np.eye(4))]
    evidence=[]
    for folder in a.partitions:
        report=json.loads((folder/'parts_evaluation.json').read_text())
        n=report['visible_exterior']['matched_visible_parts'];err=report['whole_shape']['symmetric_distance_mm']['mean']
        title=f'{folder.name}: {n}/11 at 2mm, {err:.2f}mm'
        sources.append((title,obj_parts(folder/'mesh.obj'),np.linalg.inv(report['reference_to_prediction'])))
        evidence.append(dict(path=str(folder),mesh_sha256=hashlib.sha256((folder/'mesh.obj').read_bytes()).hexdigest()))
    scenes=[]
    for title,parts,frame in sources:
        meshes=[];color_arrays=[]
        for i,(name,m) in enumerate(parts.items()):
            m.apply_transform(frame)
            color=np.full(3,.63) if 'unresolved' in name.lower() else palette[i%len(palette)]
            color_arrays.append(np.tile(color,(len(m.vertices),1)));meshes.append(m)
        m=trimesh.util.concatenate(meshes);vertices=np.asarray(m.vertices);faces=np.asarray(m.faces)
        om=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
        scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(om))
        scenes.append((title,scene,faces,np.concatenate(color_arrays),np.asarray(m.face_normals)))
    gt=trimesh.util.concatenate(list(sources[0][1].values()));center=gt.bounds.mean(0);radius=np.linalg.norm(gt.extents)*1.6
    size=440;writer=imageio.get_writer(a.output/'parts_comparison.mp4',fps=12,codec='libx264',quality=8,macro_block_size=1)
    stills=[]
    for step in range(96):
        angle=2*np.pi*step/96;eye=center+radius*np.array([np.cos(angle)*.87,np.sin(angle)*.87,.5])
        look=center-eye;look/=np.linalg.norm(look);up=np.array([0.,0.,1.]);right=np.cross(look,up);right/=np.linalg.norm(right);down=np.cross(look,right)
        pose=np.eye(4);pose[:3,:3]=np.c_[right,down,look];pose[:3,3]=eye
        intr=np.array([[size*1.5,0,size/2],[0,size*1.5,size/2],[0,0,1]])
        rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(intr,np.linalg.inv(pose),size,size)
        sheet=Image.new('RGB',(size*len(scenes),size+80),'white');draw=ImageDraw.Draw(sheet)
        draw.text((8,6),'OFFLINE DIAGNOSTIC | Same cameras, one rigid alignment per asset, no scale fit',fill='black')
        draw.text((8,23),'Colors show editable groups, not verified identity. 2mm / 80% is a diagnostic setting.',fill='black')
        for col,(title,scene,faces,colors,normals) in enumerate(scenes):
            hit=scene.cast_rays(rays);valid=np.isfinite(hit['t_hit'].numpy());ids=hit['primitive_ids'].numpy()[valid]
            uv=hit['primitive_uvs'].numpy()[valid];weights=np.c_[1-uv.sum(1),uv]
            c=(colors[faces[ids]]*weights[:,:,None]).sum(1);shade=.55+.45*np.abs(normals[ids]@look)
            pixels=np.full((size,size,3),245,np.uint8);pixels[valid]=np.clip(c*shade[:,None]*255,0,255)
            sheet.paste(Image.fromarray(pixels),(col*size,80));draw.text((col*size+8,52),title,fill='black')
        writer.append_data(np.array(sheet))
        if step in (0,24,48,72):stills.append(sheet.copy())
    writer.close();contact=Image.new('RGB',(size*len(scenes),len(stills)*(size+80)),'white')
    for i,still in enumerate(stills):contact.paste(still,(0,i*(size+80)))
    contact.save(a.output/'parts_contact.jpg',quality=94)
    (a.output/'manifest.json').write_text(json.dumps(dict(evaluation_only=True,GT_online=False,metric_scale_preserved=True,inputs=evidence),indent=2))


if __name__=='__main__':main()
