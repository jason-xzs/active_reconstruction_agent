"""Compare generated material-bearing assets and all recorded RGB iterations."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from evaluation.visualization import load_reference,render_pair,common_axes


def colored_obj(path):
    scene=trimesh.load(path,force='scene',process=False);parts=[]
    for node in scene.graph.nodes_geometry:
        transform,name=scene.graph[node];mesh=scene.geometry[name].copy()
        if getattr(mesh.visual,'kind',None)=='texture' and mesh.visual.uv is not None:
            mesh.visual=mesh.visual.to_color()
        else:
            color=np.asarray(getattr(mesh.visual.material,'diffuse',[180,180,180,255]))
            mesh.visual=trimesh.visual.ColorVisuals(mesh=mesh,face_colors=np.tile(color,(len(mesh.faces),1)))
        mesh.apply_transform(transform);parts.append(mesh)
    return trimesh.util.concatenate(parts)


def turntable(gt, prediction, output):
    """Show all authored surfaces, including surfaces not observed by the agent."""
    fig=plt.figure(figsize=(12,5),dpi=120)
    axes=[]
    for i,(mesh,title) in enumerate(((gt,'Original asset'),(prediction,'Agent reconstruction'))):
        ax=fig.add_subplot(1,2,i+1,projection='3d');axes.append(ax)
        ax.add_collection3d(Poly3DCollection(mesh.vertices[mesh.faces],facecolors=mesh.visual.face_colors/255,
                                           edgecolors=(0,0,0,.05),linewidths=.1))
        common_axes(ax,(gt,prediction));ax.set_title(title);ax.set_axis_off()
    fig.suptitle('Geometry/material comparison — unobserved face colours remain unverified')
    fig.tight_layout()
    with imageio.get_writer(output,fps=12,codec='libx264') as writer:
        for angle in np.linspace(-60,300,72,endpoint=False):
            for ax in axes:ax.view_init(elev=25,azim=float(angle))
            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy())
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--reference',type=Path,required=True)
    args=parser.parse_args();run=args.run;reference=args.reference
    run_meta=json.loads((run/'metadata.json').read_text())
    model_label=run_meta.get('model','Model')+' + VIGA'
    meta=json.loads((reference/'metadata.json').read_text());asset=meta.get('asset') or {}
    scale=meta.get('object_scale',asset.get('scale'))
    if scale is None:raise ValueError('Reference metadata must declare object scale')
    gt=load_reference(meta['object'],scale,asset.get('reference_mesh'))
    reference_frame=reference/'evaluation/reference_frame.json'
    if reference_frame.exists():gt.apply_transform(json.loads(reference_frame.read_text())['reference_to_reconstruction'])
    render_pair(gt,colored_obj(run/'mesh.obj'),run/'asset_comparison.png','FINAL agent result; hidden sides unverified',prediction_colors=True)
    selected=json.loads((run/'metadata.json').read_text()).get('accepted_execution')
    rendered=[p for p in (run/'renders').iterdir() if p.name.isdigit() and (p/'mesh.obj').is_file()]
    if rendered:
        first=min(rendered,key=lambda p:int(p.name))
        first_label=f'FIRST rendered edit (execution {first.name})'
        first_label+='; also accepted final result' if selected==int(first.name) else '; see accepted final result separately'
        render_pair(gt,colored_obj(first/'mesh.obj'),run/'first_asset_comparison.png',first_label,prediction_colors=True)
        (run/'comparison_provenance.json').write_text(json.dumps(dict(first_rendered_execution=int(first.name),
            accepted_execution=selected,failed_initial_executions_preserved=True),indent=2))
    turntable(gt,colored_obj(run/'mesh.obj'),run/'asset_comparison.mp4')
    with imageio.get_writer(run/'iterations.mp4',fps=5,codec='libx264') as writer:
        for directory in sorted((run/'renders').iterdir(),key=lambda p:int(p.name)):
            frames=sorted(directory.glob('view_*.png'))
            if not frames:continue
            sheet=Image.new('RGB',(320*len(frames),688),'white');draw=ImageDraw.Draw(sheet)
            for i,path in enumerate(frames):
                x=320*i
                observed=Image.open(run/'inputs'/path.name).convert('RGB');observed.thumbnail((320,320))
                rendered=Image.open(path).convert('RGB');rendered.thumbnail((320,320))
                sheet.paste(observed,(x,24));sheet.paste(rendered,(x,368))
                draw.text((x+5,6),f'Observed RGB / view {i}',fill='black')
                draw.text((x+5,350),f'{model_label} / iteration {directory.name}',fill='black')
            for _ in range(15):writer.append_data(np.asarray(sheet))
            accepted=json.loads((run/'metadata.json').read_text()).get('accepted_execution')
            if accepted is None or int(directory.name)==accepted:
                sheet.save(run/'comparison.png')


if __name__=='__main__':main()
