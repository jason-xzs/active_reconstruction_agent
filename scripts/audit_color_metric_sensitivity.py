"""Change only frozen mesh colors to check which evaluation quantities change.

Counterfactual grayscale is not a reconstruction improvement or a baseline.
Nothing is written back to the source mesh. Two development test photos/object.
"""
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    import torch,lpips
    torch.set_num_threads(4);net=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval();rows=[]
    for name in ('drill','clamp'):
        case=ROOT/f'experiments/uncalibrated_loop_v9/photo_count_diagnostic/evaluation/{name}_06'
        audit=json.loads((case/'offline_evaluation/estimated_tsdf.json').read_text())
        source=json.loads((case/'source_selection.json').read_text());capture=Path(source['source'])
        records=[json.loads(s) for s in (capture/'observations.jsonl').read_text().splitlines()]
        train=set(source['selected_record_indices']);held=[i for i in range(len(records)) if i not in train]
        train_hashes={hashlib.sha256(Path(records[i]['rgb']).read_bytes()).hexdigest() for i in train}
        original=case/'estimated_tsdf/candidate.ply';digest=hashlib.sha256(original.read_bytes()).hexdigest()
        mesh=trimesh.load(original,force='mesh',process=False)
        mesh.apply_transform(np.array(audit['T_evaluation_prediction_aligned']))
        faces=np.asarray(mesh.faces);colors=np.asarray(mesh.visual.vertex_colors[:,:3],float)/255
        grey=np.repeat((colors@np.array([.2126,.7152,.0722]))[:,None],3,axis=1)
        scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,np.float32)),o3d.core.Tensor(faces.astype(np.uint32)))
        for index in held:
            r=records[index];photo_hash=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest()
            if photo_hash in train_hashes:raise ValueError('Input photograph leaked into test')
            photo=np.asarray(Image.open(r['rgb']).convert('RGB'),float)/255;mask=np.load(r['mask_npy']).astype(bool);photo[~mask]=1
            h,w=mask.shape;fx,fy,cx,cy=r['intrinsics'];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
            pose=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
            hit=scene.cast_rays(scene.create_rays_pinhole(K,np.linalg.inv(pose),w,h));valid=np.isfinite(hit['t_hit'].numpy())
            ids=hit['primitive_ids'].numpy()[valid];uv=hit['primitive_uvs'].numpy()[valid];weights=np.c_[1-uv.sum(1),uv]
            support=mask|valid;yy,xx=np.where(support);box=(max(0,xx.min()-16),max(0,yy.min()-16),min(w,xx.max()+17),min(h,yy.max()+17))
            def tensor(im):return torch.from_numpy(np.ascontiguousarray(im[box[1]:box[3],box[0]:box[2]].transpose(2,0,1))).float()[None]*2-1
            panels=[('reference',photo)];measure={}
            for label,color in [('original',colors),('color_removed',grey)]:
                render=np.ones_like(photo);render[valid]=(color[faces[ids]]*weights[:,:,None]).sum(1)
                with torch.no_grad():score=float(net(tensor(photo),tensor(render)).item())
                measure[label]=dict(**masked_fit(photo,render,support),lpips=score)
                panels.append((label,render))
            row=dict(object=name,view=index,photo_sha256=photo_hash,geometry_identical=True,
                silhouette_iou_both=float((mask&valid).sum()/max(1,support.sum())),scores=measure)
            rows.append(row)
            sheet=Image.new('RGB',(960,350),'white');draw=ImageDraw.Draw(sheet)
            for j,(label,im) in enumerate(panels):
                crop=Image.fromarray(np.uint8(np.clip(im*255,0,255))).crop(box);crop.thumbnail((320,320));sheet.paste(crop,(j*320+(320-crop.width)//2,30+(320-crop.height)//2));draw.text((j*320+5,6),label,fill='black')
            sheet.save(a.output/f'{name}_{index}.png')
        if hashlib.sha256(original.read_bytes()).hexdigest()!=digest:raise RuntimeError('Source mesh was changed')
    result=dict(model_requests=0,rows=rows,scope='Counterfactual color-only metric sensitivity on frozen six-input assets. All geometry, cameras, rays, hit masks, crop and test photos are held fixed. Not a quality improvement or comparison of methods. Existing development test views; do not use them to select a new asset.')
    (a.output/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(rows))


if __name__=='__main__':main()
