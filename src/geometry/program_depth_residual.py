"""Observed-camera depth residuals of authored geometry; no reference object."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from project_paths import WORKSPACE


def raycast_depth(vertices, faces, shape, intrinsics, reference_camera):
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'))
    import open3d as o3d
    scene=o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices,dtype=np.float32)),
                        o3d.core.Tensor(np.asarray(faces,dtype=np.uint32)))
    y,x=np.indices(shape);fx,fy,cx,cy=intrinsics;t=np.asarray(reference_camera)
    directions=np.stack(((x-cx)/fx,(y-cy)/fy,np.ones(shape)),axis=-1)@t[:3,:3].T
    origins=np.broadcast_to(t[:3,3],directions.shape)
    rays=np.concatenate((origins,directions),axis=-1).astype(np.float32)
    result=scene.cast_rays(o3d.core.Tensor(rays))
    return {k:v.numpy() for k,v in result.items()}


def residual_values(predicted, measured):
    valid=np.isfinite(measured)&(measured>.02)&(measured<4)
    hit=np.isfinite(predicted)&(predicted>0)
    overlap=valid&hit
    residual=np.full(measured.shape,np.nan)
    residual[overlap]=(predicted[overlap]-measured[overlap])*1000
    values=np.abs(residual[overlap])
    return residual,dict(measured_pixels=int(valid.sum()),matched_pixels=int(overlap.sum()),
        missing_fraction=float((valid&~hit).sum()/max(1,valid.sum())),
        median_absolute_depth_mm=float(np.median(values)) if len(values) else None,
        p90_absolute_depth_mm=float(np.quantile(values,.9)) if len(values) else None,
        scope='First visible authored surface versus sensor camera-Z at retained object pixels; errors include estimated camera-pose uncertainty.')


def make_packet(mesh,measurement,fit,output):
    import json
    output.mkdir(exist_ok=False)
    report=json.loads((measurement/'report.json').read_text());arrays=np.load(measurement/'processed_depths.npz')
    alignment=fit['before'];r=np.asarray(alignment['rotation']);t=np.asarray(alignment['translation'])
    vertices=(np.asarray(mesh.vertices)-fit['center_m'])@r.T+t
    rows=[]
    for index in fit['accepted_view_ids']:
        measured=arrays[f'arr_{index}'];cast=raycast_depth(vertices,mesh.faces,measured.shape,
            report['processed_intrinsics'][index],report['T_reference_camera'][index])
        residual,stats=residual_values(cast['t_hit'],measured)
        rgb=Image.open(measurement/f'input_{index:02d}.png').convert('RGB');h,w=measured.shape
        valid=measured>0;hit=np.isfinite(cast['t_hit']);shade=np.clip(np.abs(cast['primitive_normals']@np.array([.3,.4,.866]))*.65+.25,0,1)
        render=np.full((h,w,3),255,dtype=np.uint8);render[hit]=(shade[hit,None]*190).astype(np.uint8)
        error=np.full((h,w,3),245,dtype=np.uint8);error[valid&~hit]=[185,55,200]
        overlap=valid&hit;delta=np.nan_to_num(residual);magnitude=np.clip(np.abs(delta)/5,0,1)
        # Green near agreement; red is farther than measured, blue nearer.
        error[overlap]=np.stack((50+200*magnitude,200-150*magnitude,50+200*magnitude),axis=-1)[overlap].astype(np.uint8)
        error[overlap&(delta>0),2]=50;error[overlap&(delta<0),0]=50
        sheet=Image.new('RGB',(w*3,h+55),'white');draw=ImageDraw.Draw(sheet)
        for column,(title,panel) in enumerate(zip(['Observed RGB','Authored model at estimated camera','Depth difference: green <1 mm; red/blue up to 5 mm'],[rgb,Image.fromarray(render),Image.fromarray(error)])):
            sheet.paste(panel,(column*w,25));draw.text((column*w+5,7),title,fill='black')
        view_id=report.get('input_view_ids',list(range(len(report['T_reference_camera']))))[index]
        draw.text((5,h+32),f'View {view_id}. Purple: measured target surface has no generated hit. Camera alignment is estimated; inspect RGB before changing shape.',fill='black')
        name=f'view_{view_id}_residual.png';sheet.save(output/name)
        rows.append(dict(input_index=index,source_view_id=view_id,image=name,**stats))
    result=dict(views=rows,alignment='Source-depth rigid fit of CURRENT unscaled program geometry',
        GT_used=False,candidate_mesh_modified=False,
        limitations='This identifies disagreement, not its cause. Wrong camera alignment or masks can mimic a wrong profile. Missing hits do not reveal hidden manufacturing structure.')
    (output/'report.json').write_text(json.dumps(result,indent=2));return result
