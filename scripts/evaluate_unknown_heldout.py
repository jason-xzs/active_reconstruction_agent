"""Offline held-out photo evaluation of frozen pose-free benchmark exports.

Uses unselected fixture views only; no new generation or checkpoint selection.
Known poses/masks and frozen geometry alignment are evaluator-only inputs.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import trimesh
from evaluate_uncalibrated_benchmark import METHODS
from evaluate_input_appearance import masked_fit
from sensing.vision_geometry import transform


def appearance_mesh(case,method,material_exports):
    """Never substitute material-free geometry PLY for an authored asset."""
    if method not in ('viga','procedura'):
        path=case/method/METHODS[method]
        return trimesh.load(path,force='mesh',process=False),[path]
    path=case/method/'mesh.obj' if method=='viga' else material_exports/case.name/'mesh.obj'
    scene=trimesh.load(path,force='scene',process=False);meshes=[]
    for original in scene.geometry.values():
        mesh=original.copy();visual=mesh.visual
        if getattr(visual.material,'image',None) is not None:
            raise ValueError('Textured OBJ needs per-hit UV rendering; cannot silently replace it with a flat color')
        color=np.array(visual.material.kwargs.get('kd',visual.material.diffuse[:3]/255),float)
        # Blender's portable Kd is linear; Procedura's author-selected RGB is sRGB.
        if method=='viga':color=np.where(color<=.0031308,12.92*color,1.055*color**(1/2.4)-.055)
        rgba=np.r_[np.clip(color*255,0,255),255].astype(np.uint8)
        mesh.visual=trimesh.visual.ColorVisuals(mesh,vertex_colors=np.tile(rgba,(len(mesh.vertices),1)))
        meshes.append(mesh)
    return trimesh.util.concatenate(meshes),[path,path.with_suffix('.mtl')]


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--material-exports',type=Path,required=True)
    p.add_argument('--objects',nargs='+',choices=('drill','clamp','assembly11'),default=['drill','clamp','assembly11'])
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    import torch,lpips
    torch.set_num_threads(4);net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval()
    results=[]
    for name in a.objects:
        case=a.root/name;selection=json.loads((case/'source_selection.json').read_text());source=Path(selection['source'])
        records=[json.loads(q) for q in (source/'observations.jsonl').read_text().splitlines()]
        train=set(selection['selected_record_indices']);held=[i for i in range(len(records)) if i not in train]
        input_hashes={hashlib.sha256(Path(records[i]['rgb']).read_bytes()).hexdigest() for i in train}
        if not held:raise ValueError('No held-out photos')
        meshes={};audits={};hashes={}
        for method,file in METHODS.items():
            meshes[method],paths=appearance_mesh(case,method,a.material_exports)
            hashes[method]={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
            audits[method]=json.loads((case/'offline_evaluation'/(method+'.json')).read_text())
        for frame in ('raw','aligned'):
            scenes={};rows={m:[] for m in METHODS}
            for method,mesh in meshes.items():
                mesh=mesh.copy();mesh.apply_transform(audits[method]['T_evaluation_prediction_'+frame])
                vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces);colors=np.asarray(mesh.visual.vertex_colors[:,:3])/255
                om=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
                scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(om))
                scenes[method]=(scene,faces,colors)
            for index in held:
                record=records[index];photo_hash=hashlib.sha256(Path(record['rgb']).read_bytes()).hexdigest()
                if photo_hash in input_hashes:raise ValueError('Held-out photograph duplicates an input')
                photo=np.asarray(Image.open(record['rgb']).convert('RGB'))/255;mask=np.load(record['mask_npy']).astype(bool)
                photo=photo.copy();photo[~mask]=1.;h,w=mask.shape;fx,fy,cx,cy=record['intrinsics']
                pose=np.linalg.inv(transform(record['object_pos_xyz'],record['object_quat_wxyz']))@transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
                rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]),np.linalg.inv(pose),w,h)
                renders={};visible={};common=mask.copy()
                for method,(scene,faces,colors) in scenes.items():
                    hits=scene.cast_rays(rays);valid=np.isfinite(hits['t_hit'].numpy());ids=hits['primitive_ids'].numpy()[valid]
                    uv=hits['primitive_uvs'].numpy()[valid];weights=np.c_[1-uv.sum(1),uv]
                    render=np.ones(photo.shape);render[valid]=(colors[faces[ids]]*weights[:,:,None]).sum(1)
                    renders[method]=render;visible[method]=valid;common|=valid
                yy,xx=np.where(common);box=(max(0,xx.min()-16),max(0,yy.min()-16),min(w,xx.max()+17),min(h,yy.max()+17))
                def tensor(pixels):
                    crop=pixels[box[1]:box[3],box[0]:box[2]]
                    return torch.from_numpy(np.ascontiguousarray(crop.transpose(2,0,1))).float()[None]*2-1
                target=tensor(photo)
                for method,render in renders.items():
                    fit=masked_fit(photo,render,common)
                    with torch.no_grad():distance=float(net(target,tensor(render)).item())
                    rows[method].append(dict(record_index=index,photo_sha256=photo_hash,**fit,lpips_alex_v01=distance,
                        silhouette_iou=float((mask&visible[method]).sum()/max(1,(mask|visible[method]).sum())),
                        common_crop_xyxy=[int(x) for x in box]))
                if frame=='aligned':
                    panels=[('held-out photo',photo)]+[(m,renders[m]) for m in METHODS]
                    sheet=Image.new('RGB',(320*len(panels),352),'white');draw=ImageDraw.Draw(sheet)
                    for col,(title,pixels) in enumerate(panels):
                        crop=Image.fromarray(np.clip(pixels*255,0,255).astype(np.uint8)).crop(box);crop.thumbnail((320,320))
                        sheet.paste(crop,(col*320+(320-crop.width)//2,32+(320-crop.height)//2));draw.text((col*320+6,8),title,fill='black')
                    sheet.save(a.output/f'{name}_heldout_{index:02d}.jpg',quality=94)
            for method in METHODS:
                results.append(dict(object=name,method=method,frame=frame,mesh_sha256=hashes[method],views=rows[method],
                    mean={key:float(np.mean([r[key] for r in rows[method]])) for key in ('psnr_db','ssim','lpips_alex_v01','silhouette_iou')}))
                print(json.dumps({k:v for k,v in results[-1].items() if k!='views'}),flush=True)
            (a.output/'results_partial.json').write_text(json.dumps(results,indent=2))
    report=dict(results=results,API_calls=0,GT_evaluation_only=True,checkpoint_selection_allowed=False,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol='Unselected raw fixture photos only, checked against input image hashes. Original native camera canvas; common union of reference and all method silhouettes defines shared scoring support and LPIPS crop, without resizing. Reference background is white. VIGA portable OBJ retains authored materials with linear-to-sRGB conversion; Procedura SCAD color regions retain their exact authored metric positions, without reference fitting. TSDF/Codex use observed lit vertex colors. All representations are rendered without additional lighting. Raw camera gauge and frozen whole-object rigid-aligned frame reported separately. No scale or per-part fitting.',
        limitation='Fixed-record development objects, not unseen objects or active robot trials. Exported base-color fidelity combines geometry, pose, and color errors; it is not full PBR relighting fidelity or intrinsic albedo. Small held-out counts for drill/clamp. No checkpoint chosen using these scores.')
    (a.output/'results.json').write_text(json.dumps(report,indent=2))
    lines=['# 未参与重建的照片评估','',report['protocol'],'',report['limitation'],'',
        '| 对象 | 方法 | 留出视图 | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | 轮廓IoU ↑ |','|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        if r['frame']=='aligned':lines.append('| '+' | '.join([r['object'],r['method'],str(len(r['views']))]+[f'{r["mean"][k]:.3f}' for k in ('psnr_db','ssim','lpips_alex_v01','silhouette_iou')])+' |')
    (a.output/'TABLE.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
