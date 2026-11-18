"""Replay measured surfaces through old/new camera aims; no GT or API access."""
from _bootstrap import ROOT
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from motion.wrist_camera import camera_focus, orbit_pose, matrix_from_wxyz


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    cloud = np.load(a.run/'vision/initial_visual_hull.npy')
    states = [json.loads(f.read_text()) for f in sorted((a.run/'vision/responses').glob('*_observe.json'))]
    states = [s for s in states if s.get('registration_valid') and s.get('held')]
    if not states:
        raise ValueError('No independently verified held state for replay')
    # Earliest held registration, before inspecting which aim gives a better result.
    state = states[0]; pose = np.array(state['estimated_object_pose'])
    world = cloud @ pose[:3,:3].T + pose[:3,3]
    record = next(r for r in state['records'] if r['camera']=='wrist_right')
    fx, fy, cx, cy = record['intrinsics']; width,height=Image.open(record['rgb']).size
    sheet = Image.new('RGB', (width*2,height+100), 'white'); draw=ImageDraw.Draw(sheet)
    rows=[]
    for col,(name,focus) in enumerate([
        ('Old: upper grasp surface',np.asarray(state['surface_center_xyz'])),
        ('New: measured object centre',camera_focus(state))]):
        # Same admissible orbit parameters in both projections. Path feasibility
        # remains a separate physical check, not inferred from this replay.
        _, q, eye = orbit_pose(focus,-25,0,.36)
        xyz=(world-eye)@matrix_from_wxyz(q)
        uv=xyz[:,:2]/np.maximum(xyz[:,2:3],1e-8)*[fx,fy]+[cx,cy]
        inside=(xyz[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        rows.append(dict(aim=name,focus_xyz=focus.tolist(),inside_fraction=float(inside.mean()),
                         y_range_pixels=[float(uv[:,1].min()),float(uv[:,1].max())]))
        draw.rectangle([col*width,70,(col+1)*width-1,70+height-1],fill='#eeeeee',outline='black')
        for u,v in uv[inside][::max(1,len(uv)//12000)]:
            draw.point((int(u)+col*width,int(v)+70),fill='#385f89')
        draw.text((col*width+12,12),name,fill='black')
        draw.text((col*width+12,33),f'Measured samples in frame: {inside.mean():.1%}',fill='black')
    sheet.save(a.output/'focus_projection.jpg',quality=94)
    report=dict(run=str(a.run.resolve()),step=state['step'],samples=len(cloud),rows=rows,
                API_calls=0,GT_read=False,physical_path_validated=False,
                limitation='Initial measured surface only; pinhole framing test, not visibility/occlusion or robot acceptance.')
    (a.output/'projection.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':main()
