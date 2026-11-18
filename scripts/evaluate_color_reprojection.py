"""Paired held-out appearance ablation with geometry/alignment held fixed."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import trimesh
from sensing.vision_geometry import transform
from evaluate_input_appearance import masked_fit


def main():
    p=argparse.ArgumentParser();p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--variants',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    import torch,lpips
    torch.set_num_threads(2);net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval();results=[]
    for name in ('drill','clamp','assembly11'):
        case=a.benchmark/name;selection=json.loads((case/'source_selection.json').read_text());source=Path(selection['source'])
        records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()];train=set(selection['selected_record_indices']);held=[i for i in range(len(records)) if i not in train]
        train_hashes={hashlib.sha256(Path(records[i]['rgb']).read_bytes()).hexdigest() for i in train}
        audit=json.loads((case/'offline_evaluation/estimated_tsdf.json').read_text());poses={f:np.array(audit['T_evaluation_prediction_'+f]) for f in ('raw','aligned')}
        paths=dict(tsdf_average=case/'estimated_tsdf/candidate.ply',native_selected=a.variants/(name+'_native_color')/'candidate.ply')
        meshes={k:trimesh.load(v,force='mesh',process=False) for k,v in paths.items()}
        x,y=meshes.values()
        if not np.array_equal(x.faces,y.faces) or not np.allclose(x.vertices,y.vertices,atol=1e-7,rtol=0):raise ValueError('This ablation requires unchanged geometry')
        for frame,pose in poses.items():
            scenes={};rows={k:[] for k in paths}
            for method,original in meshes.items():
                mesh=original.copy();mesh.apply_transform(pose)
                om=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),o3d.utility.Vector3iVector(mesh.faces));scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(om))
                scenes[method]=(scene,mesh.faces,np.asarray(mesh.visual.vertex_colors[:,:3])/255)
            for i in held:
                r=records[i];phash=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest()
                if phash in train_hashes:raise ValueError('Held-out photograph overlaps reconstruction input')
                photo=np.array(Image.open(r['rgb']).convert('RGB'))/255;m=np.load(r['mask_npy']).astype(bool);photo[~m]=1;h,w=m.shape;fx,fy,cx,cy=r['intrinsics'];camera=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
                rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]),np.linalg.inv(camera),w,h);renders={};support=m.copy()
                for method,(scene,faces,colors) in scenes.items():
                    hit=scene.cast_rays(rays);valid=np.isfinite(hit['t_hit'].numpy());ids=hit['primitive_ids'].numpy()[valid];uv=hit['primitive_uvs'].numpy()[valid];weights=np.c_[1-uv.sum(1),uv]
                    render=np.ones(photo.shape);render[valid]=(colors[faces[ids]]*weights[:,:,None]).sum(1);renders[method]=render;support|=valid
                yy,xx=np.where(support);box=(max(0,int(xx.min())-16),max(0,int(yy.min())-16),min(w,int(xx.max())+17),min(h,int(yy.max())+17))
                def tensor(pixels):return torch.from_numpy(np.ascontiguousarray(pixels[box[1]:box[3],box[0]:box[2]].transpose(2,0,1))).float()[None]*2-1
                for method,render in renders.items():
                    with torch.no_grad():distance=float(net(tensor(photo),tensor(render)).item())
                    rows[method].append(dict(view=i,photo_sha256=phash,**masked_fit(photo,render,support),lpips=distance,common_crop=list(box)))
                if frame=='aligned':
                    sheet=Image.new('RGB',(1152,416),'white');draw=ImageDraw.Draw(sheet)
                    for j,(title,pixels) in enumerate([('held-out photo',photo),*renders.items()]):
                        im=Image.fromarray(np.clip(pixels*255,0,255).astype('uint8')).crop(box);im.thumbnail((384,384));sheet.paste(im,(384*j+(384-im.width)//2,32+(384-im.height)//2));draw.text((384*j+8,8),title,fill='black')
                    sheet.save(a.output/f'{name}_view_{i:02d}.jpg',quality=94)
            for method,views in rows.items():
                results.append(dict(object=name,frame=frame,method=method,mesh_sha256=hashlib.sha256(paths[method].read_bytes()).hexdigest(),views=views,mean={k:float(np.mean([v[k] for v in views])) for k in ('psnr_db','ssim','lpips')}))
                print(json.dumps({k:v for k,v in results[-1].items() if k!='views'}),flush=True)
    (a.output/'results.json').write_text(json.dumps(dict(results=results,GT_evaluation_only=True,API_calls=0,geometry_fixed=True,alignment_refitted=False,
        scope='Single predeclared native-color variant against original TSDF average. Same geometry, frozen old rigid alignment and held-out raw photos. Does not establish geometry or active-control improvement.'),indent=2))


if __name__=='__main__':main()
