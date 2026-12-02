"""Unregistered program renders plus raw photographs; no estimated or true poses."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser();p.add_argument('--asset',type=Path,required=True);a=p.parse_args();out=a.asset
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    mesh=o3d.io.read_triangle_mesh(str(out/'candidate.ply'))
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles);colors=np.asarray(mesh.vertex_colors)
    if not len(faces) or not np.isfinite(vertices).all():raise ValueError('Invalid program mesh')
    if colors.shape!=vertices.shape:colors=np.full(vertices.shape,.55)
    mesh.compute_triangle_normals();normals=np.asarray(mesh.triangle_normals)
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    packet=json.loads((out/'component_review/manifest.json').read_text());size=360
    sheet=Image.new('RGB',(4*size,2*size+30),'white');ImageDraw.Draw(sheet).text((8,8),'Program output: eight unregistered views, opposite hemispheres',fill='black')
    for i,camera in enumerate(packet['cameras']):
        pose=np.array(camera['camera_to_mesh']);intr=np.array(camera['intrinsics'])
        hit=scene.cast_rays(o3d.t.geometry.RaycastingScene.create_rays_pinhole(intr,np.linalg.inv(pose),size,size))
        valid=np.isfinite(hit['t_hit'].numpy());ids=hit['primitive_ids'].numpy()[valid];uv=hit['primitive_uvs'].numpy()[valid]
        rgb=np.full((size,size,3),248,np.uint8);weights=np.c_[1-uv.sum(1),uv]
        shade=.6+.4*np.abs(normals[ids]@pose[:3,2])
        rgb[valid]=np.clip((colors[faces[ids]]*weights[:,:,None]).sum(1)*shade[:,None]*255,0,255).astype(np.uint8)
        sheet.paste(Image.fromarray(rgb),((i%4)*size,30+(i//4)*size))
    sheet.save(out/'program_overview.jpg',quality=92)
    records=json.loads((out/'source_inputs.json').read_text())['records'];gallery=Image.new('RGB',(4*size,((len(records)+3)//4)*(size+25)),'white')
    draw=ImageDraw.Draw(gallery)
    for i,r in enumerate(records):
        image=Image.open(r['rgb']).convert('RGB');image.thumbnail((size,size))
        x=(i%4)*size;y=(i//4)*(size+25);gallery.paste(image,(x,y+25));draw.text((x+8,y+7),f'Raw view {r["id"]}',fill='black')
    gallery.save(out/'source_gallery.jpg',quality=92)
    report=dict(vertices=len(vertices),triangles=len(faces),whole_mesh_extents_m=np.ptp(vertices,axis=0).tolist(),
        review_images=['program_overview.jpg','source_gallery.jpg'],mesh_sha256=hashlib.sha256((out/'candidate.ply').read_bytes()).hexdigest(),
        coordinate_source='Agent-chosen metric construction frame; camera extrinsics not available',
        pixel_alignment=False,GT_read=False,estimated_pose_used=False,
        instruction='Compare visible structure, proportions, material and part identities. These renders are NOT aligned to input pixels. Use inspect_view for full images and inspect_capture_depth for metric point measurements; no source-pixel fit score or true completeness is inferred.')
    (out/'inspection.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
