"""Anonymous group evidence in geometry-centered cameras, without GT alignment."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
import numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
import trimesh
from evaluate_parts import obj_parts
from part_group_identity import resolve_obj_groups


def component_identity(partition,exported_names):
    audit_path=partition/'edit_audit.json'
    if audit_path.exists():
        audit=json.loads(audit_path.read_text())
        if audit['source_sha256']!=hashlib.sha256((partition/'scene.blend').read_bytes()).hexdigest():raise ValueError('Stale scene edit audit')
        return resolve_obj_groups(exported_names,[r['target'] for r in audit['results']])
    components=partition/'components.json'
    if components.exists():
        return resolve_obj_groups(exported_names,[r['name'] for r in json.loads(components.read_text())])
    return {n:n for n in exported_names}


def camera_directions():
    """Cover both sides without assuming the export's Z axis points upward."""
    return np.array([[.86*np.cos(angle),.86*np.sin(angle),height]
        for height in (.51,-.51) for angle in np.radians([35,125,215,305])])


def main():
    p=argparse.ArgumentParser();p.add_argument('--partition',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    parts=obj_parts(a.partition/'mesh.obj');exported_names=list(parts);names=exported_names
    identity_map=component_identity(a.partition,exported_names)
    names=[identity_map[n] for n in exported_names]
    mesh=trimesh.util.concatenate(list(parts.values()));groups=np.concatenate([np.full(len(m.faces),i) for i,m in enumerate(parts.values())])
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),o3d.utility.Vector3iVector(mesh.faces))))
    center=mesh.bounds.mean(0);radius=np.linalg.norm(mesh.extents)*1.55;size=360;renders=[]
    directions=camera_directions()
    cameras=[]
    for direction in directions:
        eye=center+radius*direction;look=center-eye;look/=np.linalg.norm(look);right=np.cross(look,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(look,right)
        pose=np.eye(4);pose[:3,:3]=np.c_[right,down,look];pose[:3,3]=eye;intr=np.array([[size*1.4,0,size/2],[0,size*1.4,size/2],[0,0,1]])
        cameras.append(dict(camera_to_mesh=pose.tolist(),intrinsics=intr.tolist(),resolution=[size,size]))
        hit=scene.cast_rays(o3d.t.geometry.RaycastingScene.create_rays_pinhole(intr,np.linalg.inv(pose),size,size));valid=np.isfinite(hit['t_hit'].numpy());ids=hit['primitive_ids'].numpy()[valid]
        labels=np.full(valid.shape,-1);labels[valid]=groups[ids];shade=np.zeros(valid.shape);shade[valid]=.55+.45*np.abs(mesh.face_normals[ids]@look);renders.append((labels,shade))
    rows=[]
    for i,name in enumerate(names):
        sheet=Image.new('RGB',(4*size,2*size+85),'white');detail=Image.new('RGB',sheet.size,'white')
        for im in [sheet,detail]:
            d=ImageDraw.Draw(im);d.text((8,6),name,fill='black');d.text((8,24),'Red = actual group, grey = remaining geometry. Independently framed turntable.',fill='black');d.text((8,42),'Compare shape/identity to supplied photos; no pixel alignment or metric judgment.',fill='black')
            d.text((8,60),'Rows view opposite hemispheres. Mesh axes are arbitrary: do not assume the upper row shows the object top.',fill='black')
        for j,(labels,shade) in enumerate(renders):
            pix=np.full((*labels.shape,3),248,np.uint8);valid=labels>=0;selected=labels==i;pix[valid]=(180*shade[valid,None]).astype(np.uint8);pix[selected]=(np.array([235,60,40])*shade[selected,None]).astype(np.uint8)
            im=Image.fromarray(pix);sheet.paste(im,((j%4)*size,85+(j//4)*size));yy,xx=np.where(selected)
            if len(xx):
                side=max(32,int(1.5*max(np.ptp(xx)+1,np.ptp(yy)+1)));cx=(xx.max()+xx.min())/2;cy=(yy.max()+yy.min())/2;box=(max(0,int(cx-side/2)),max(0,int(cy-side/2)),min(size,int(cx+side/2)+1),min(size,int(cy+side/2)+1));im=im.crop(box);im.thumbnail((size,size));im=im.resize((round(im.width*min(size/im.width,size/im.height)),round(im.height*min(size/im.width,size/im.height))))
            detail.paste(im,((j%4)*size+(size-im.width)//2,85+(j//4)*size+(size-im.height)//2))
        path=f'group_{i:02d}.jpg';local=f'group_{i:02d}_detail.jpg';sheet.save(a.output/path,quality=92);detail.save(a.output/local,quality=92)
        rows.append(dict(name=name,exported_obj_name=exported_names[i],description=name,review_image=path,detail_review_image=local))
    (a.output/'manifest.json').write_text(json.dumps(dict(evidence_layout='independent_geometry_turntable',evidence_version='opposite_hemispheres_v2',view_count=len(renders),
        camera_directions=[v.tolist() for v in directions],cameras=cameras,renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_mesh_sha256=hashlib.sha256((a.partition/'mesh.obj').read_bytes()).hexdigest(),export_to_scene_groups=identity_map,GT_read=False,parts=rows,
        scope='Same two-hemisphere render procedure for every method. Mesh orientation is arbitrary. Center/zoom use candidate geometry only; no reference alignment. Source photos supplied separately.'),indent=2))


if __name__=='__main__':main()
