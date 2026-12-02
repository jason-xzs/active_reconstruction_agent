"""Render through estimated acquisition poses and compare against sensor evidence."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from harness.inspection_evidence import image_discrepancy,priority_views,resample_scene_depth


def main():
    p=argparse.ArgumentParser();p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--output',type=Path,help='Optional separate review directory; preserve frozen asset diagnostics')
    a=p.parse_args();out=a.asset;review=a.output or out;review.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    report=json.loads((out/'report.json').read_text());mesh=o3d.io.read_triangle_mesh(str(out/'candidate.ply'))
    mesh.remove_degenerate_triangles();mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):raise ValueError('Empty reconstruction cannot be inspected')
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles);colors=np.asarray(mesh.vertex_colors)
    if colors.shape!=vertices.shape:colors=np.full(vertices.shape,.55)
    diagnostics=[];paths=[];detail_paths=[];zfile=np.load(out/'processed_depths.npz')
    records=None;source_path=None
    for candidate in [out/'source_inputs.json',out.parent/'inputs.json']:
        if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest()==report.get('input_manifest_sha256'):
            records=json.loads(candidate.read_text())['records'];source_path=str(candidate.resolve());break
    for i,(k,t) in enumerate(zip(report['processed_intrinsics'],report['T_reference_camera'])):
        source=np.array(Image.open(out/f'input_{i:02d}.png').convert('RGB'));h,w=source.shape[:2];fx,fy,cx,cy=k
        intrinsic=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
        rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(intrinsic,np.linalg.inv(t),w,h)
        hit=scene.cast_rays(rays);depth=hit['t_hit'].numpy();ids=hit['primitive_ids'].numpy();valid=np.isfinite(depth)
        render=np.full(source.shape,255,np.uint8);uv=hit['primitive_uvs'].numpy()[valid];weights=np.c_[1-uv.sum(1),uv]
        render[valid]=np.clip((colors[faces[ids[valid]]]*weights[:,:,None]).sum(1)*255,0,255).astype(np.uint8)
        measured=zfile[f'arr_{i}'];foreground=measured>0;overlap=foreground&valid
        scene_depth=resample_scene_depth(np.load(records[i]['depth_npy']),records[i]['intrinsics'],k,(h,w)) if records is not None else None
        diagnostics.append(dict(view_id=i,**image_discrepancy(source,render,measured,depth,scene_depth)))
        sheet=Image.new('RGB',(w*2,h+24),'white');sheet.paste(Image.fromarray(source),(0,24));sheet.paste(Image.fromarray(render),(w,24))
        ImageDraw.Draw(sheet).text((8,6),f'View {i}: acquired RGB | reconstruction at estimated pose',fill='black')
        path=review/f'review_{i:02d}.jpg';sheet.save(path,quality=88);paths.append(path.name)
        # Apply the SAME crop/scale to observation and render. Upsampling helps
        # inspection, but does not replace a higher-resolution acquired view.
        yy,xx=np.where(foreground|valid)
        if len(xx):
            pad=max(4,int(max(np.ptp(xx),np.ptp(yy))*.12))
            box=(max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),
                 min(w,int(xx.max())+pad+1),min(h,int(yy.max())+pad+1))
        else:box=(0,0,w,h)
        cw,ch=box[2]-box[0],box[3]-box[1];scale=min(480/cw,480/ch)
        resized=(max(1,round(cw*scale)),max(1,round(ch*scale)))
        detail=Image.new('RGB',(1008,528),'white')
        for col,pixels in enumerate((source,render)):
            crop=Image.fromarray(pixels).crop(box).resize(resized,Image.Resampling.NEAREST)
            detail.paste(crop,(col*504+(504-resized[0])//2,40+(480-resized[1])//2))
        ImageDraw.Draw(detail).text((8,6),f'View {i}: acquired RGB | estimated-pose render; SAME {cw}x{ch}px crop enlarged, no new detail',fill='black')
        detail_path=review/f'review_detail_{i:02d}.jpg';detail.save(detail_path,quality=92);detail_paths.append(detail_path.name)
    result=dict(vertices=len(vertices),triangles=len(faces),views=diagnostics,review_pairs=paths,detail_review_pairs=detail_paths,
        whole_mesh_extents_m=np.ptp(vertices,axis=0).tolist(),
        central_99_percent_vertex_extents_m=np.diff(np.quantile(vertices,[.005,.995],axis=0),axis=0)[0].tolist(),
        extent_diagnostic_scope='A large full-versus-central extent difference can reveal sparse distant geometry outside the photographed crop. Inspect raw masks and camera-Z layers. Percentiles do not identify background or authorize deleting real thin parts; reported size metrics still use the full mesh.',
        priority_view_ids=priority_views(diagnostics),
        review_instruction='Inspect the largest source/render discrepancies first. A full object render behind a nearer measured robot surface is expected occlusion, not evidence that the object should be deleted. Occlusion does not certify hidden geometry. Depth agreement and fused-view count do not establish colors or identity. No universal quality threshold is imposed here.',
        unmasked_scene_depth_source=source_path,
        GT_read=False,known_extrinsics_used=False,independent_asset_acceptance=None)
    (review/'inspection.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='views'}))


if __name__=='__main__':main()
