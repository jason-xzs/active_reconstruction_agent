"""Evaluation-only visibility/contrast of reference part boundaries in saved RGB.

Never use these label images as generator inputs. Low contrast is a diagnostic,
not proof that part identity is impossible to infer from multi-view evidence.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import trimesh
from evaluate_parts import obj_parts
from geometry.model_ray_visibility import ModelRayVisibility


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--prediction',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    # Freeze the existing prediction before opening reference labels.
    frozen={'prediction':str(a.prediction),'sha256':hashlib.sha256(a.prediction.read_bytes()).hexdigest()}
    (a.output/'frozen_prediction.json').write_text(json.dumps(frozen,indent=2))
    parts=obj_parts(a.reference)
    frame=np.array(json.loads((a.inputs/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
    for mesh in parts.values():mesh.apply_transform(frame)
    mesh=trimesh.util.concatenate(list(parts.values()))
    ids=np.concatenate([np.full(len(m.faces),i) for i,m in enumerate(parts.values())])
    ray=ModelRayVisibility(mesh.vertices,mesh.faces,engine='embree')
    views=json.loads((a.inputs/'cameras.json').read_text())['views']
    selected=[views[i] for i in np.linspace(0,len(views)-1,6,dtype=int)]
    rows=[];panels=[]
    for view in selected:
        rgb=np.asarray(Image.open(a.inputs/view['image']).convert('RGB'))
        h,w=rgb.shape[:2];fx,fy,cx,cy=view['intrinsics']
        # Native image pixels, no crop enlargement or synthetic RGB input.
        yy,xx=np.mgrid[:h,:w];cam=np.c_[(xx.ravel()-cx)/fx,(yy.ravel()-cy)/fy,np.ones(h*w)]
        rot=np.array(view['camera_rotation_ros_to_object']);eye=np.array(view['camera_position_object'])
        directions=cam@rot.T;directions/=np.linalg.norm(directions,axis=1)[:,None]
        origins=np.broadcast_to((eye-ray.origin)*ray.scale,directions.shape).copy().astype(np.float32)
        hit=ray.surface.run(origins,directions.astype(np.float32),output=1)
        labels=np.full(h*w,-1,dtype=int);valid=hit['primID']>=0
        labels[valid]=ids[hit['primID'][valid]];labels=labels.reshape(h,w)
        depth=(hit['tfar']/ray.scale/cam[:,2] / np.linalg.norm(cam,axis=1)).reshape(h,w)
        edge=np.zeros((h,w),bool);colors=[];depths=[];pairs=[]
        for axis in (0,1):
            aa=(slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
            bb=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
            mask=(labels[aa]>=0)&(labels[bb]>=0)&(labels[aa]!=labels[bb])
            edge[aa]|=mask;edge[bb]|=mask
            colors.extend(np.abs(rgb[aa].astype(float)-rgb[bb]).mean(axis=2)[mask].tolist())
            depths.extend((np.abs(depth[aa]-depth[bb])[mask]*1000).tolist())
            pairs.extend(np.sort(np.c_[labels[aa][mask],labels[bb][mask]],axis=1).tolist())
        overlay=rgb.copy();overlay[edge]=[235,30,30]
        Image.fromarray(overlay).save(a.output/f"view_{view['id']}_evaluation_boundaries.jpg")
        panel=Image.fromarray(overlay);panel.thumbnail((400,380));panels.append((view['id'],panel))
        rows.append(dict(view_id=view['id'],boundary_pixel_pairs=len(colors),
            mean_absolute_RGB_difference_quantiles_8bit=np.percentile(colors,[10,25,50,75,90]).tolist() if colors else None,
            depth_jump_quantiles_mm=np.percentile(depths,[10,25,50,75,90]).tolist() if depths else None,
            visible_neighbor_pairs=sorted({tuple(v) for v in pairs}),
            visible_parts=sorted(int(v) for v in np.unique(labels) if v>=0)))
    sheet=Image.new('RGB',(1200,820),'white');draw=ImageDraw.Draw(sheet)
    for i,(idx,im) in enumerate(panels):
        x=i%3*400;y=i//3*410;sheet.paste(im,(x,y+25));draw.text((x+5,y+5),f'view {idx}: evaluation-only reference boundaries',fill='black')
    sheet.save(a.output/'boundary_evidence.jpg')
    (a.output/'summary.json').write_text(json.dumps(dict(rows=rows,reference_names=list(parts),API_calls=0,
        reference_used_only_after_prediction=True,
        scope='Pixel contrast along visible reference interfaces, not predicted boundaries or part correctness. Low contrast is not an impossibility proof. Red overlays must never be supplied to reconstruction or Agent policy.'),indent=2))


if __name__=='__main__':main()
