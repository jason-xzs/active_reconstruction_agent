"""One deterministic measured build or Codex-authored Blender edit; no API/GT."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import trimesh
from reconstruction import load_observations


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--previous',type=Path);p.add_argument('--edit-code',type=Path)
    p.add_argument('--component-proposal',type=Path,help='Explicit Codex component seeds; local segmentation only')
    p.add_argument('--edit-stage',choices=('geometry','appearance','grouping'),default='geometry')
    p.add_argument('--voxel-m',type=float,default=.001)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    executed=[Path(__file__),ROOT/'scripts/blender_viga_render.py',ROOT/'scripts/blender_observed_texture.py',
              ROOT/'scripts/group_observed_components.py',ROOT/'scripts/blender_observed_groups.py']
    (out/'execution_source.json').write_text(json.dumps({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                                                       for f in executed},indent=2))
    if a.previous:
        from policy.viga_adapter import BLENDER,validate_scene_code
        from project_paths import WORKSPACE
        if a.component_proposal and a.edit_stage!='grouping':raise ValueError('Component proposal requires grouping stage')
        code='apply_observed_component_groups()\n' if a.component_proposal else a.edit_code.read_text()
        validate_scene_code(code)
        shutil.copytree(a.previous/'inputs',out/'inputs')
        retained=out/'inputs/prior_scene.blend';shutil.copy2(a.previous/'scene.blend',retained)
        cal=json.loads((out/'inputs/cameras.json').read_text())
        cal['retained_scene']={'filename':'prior_scene.blend','sha256':hashlib.sha256(retained.read_bytes()).hexdigest()}
        cal['previous_code_is_context']=True
        # A previous assignment is not valid after an arbitrary edit/export.
        cal.pop('observed_component_groups',None)
        if a.component_proposal:
            import sys
            partition=out/'component_partition'
            env=dict(os.environ);env['AGENT_OFFLINE_ONLY']='1'
            with (out/'component_partition.log').open('w') as log:
                subprocess.run([sys.executable,str(ROOT/'scripts/group_observed_components.py'),
                    '--inputs',str(a.previous/'inputs'),'--mesh',str(a.previous/'mesh.ply'),
                    '--output',str(partition),'--proposal',str(a.component_proposal),'--propagate-views'],
                    stdout=log,stderr=log,env=env,check=True,timeout=300)
            labels=out/'inputs/surface_labels.npz';shutil.copy2(partition/'surface_labels.npz',labels)
            report=json.loads((partition/'partition.json').read_text())
            with np.load(labels,allow_pickle=False) as data:indices=sorted(np.unique(data['labels']))
            cal['observed_component_groups']={'sha256':hashlib.sha256(labels.read_bytes()).hexdigest(),
                'names':{str(int(i)):r['name'] for i,r in zip(indices,report['parts'])}}
            cal['grouping_diagnostics']=True
        cal['edit_contract']={'stage':a.edit_stage,'preserve_geometry':a.edit_stage in ('appearance','grouping'),
                              'require_geometry_change':a.edit_stage=='geometry'}
        cal['measured_completion_observations']=cal.get('color_observations',[])
        # Texture is retained in the previous Blender scene, not re-baked over edits.
        # The portable exporter must preserve UV images attached to Emission;
        # Blender's ordinary OBJ exporter drops those texture links.
        cal.update(appearance_mode='authored',constant_color_fastpath=True,audit_render_mode='native_lit')
        cal.pop('measurement_mesh',None)
        (out/'inputs/cameras.json').write_text(json.dumps(cal,indent=2))
        (out/'model.py').write_text(code)
        env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','AUTH'))}
        env['AGENT_OFFLINE_ONLY']='1';env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
        with (out/'render.log').open('w') as log:
            subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4',
                '--python-exit-code','2','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',
                str(out/'model.py'),str(out/'renders'),str(out/'scene.blend'),str(out/'inputs/cameras.json')],
                stdout=log,stderr=log,env=env,check=True,timeout=600)
    else:
        from benchmark_frozen_reconstruction import tsdf
        from fit_rgb_part import export_measured_asset
        records=load_observations(a.source/'observations.jsonl')
        if any(r['camera'] not in ('top','wrist_right') for r in records):raise ValueError('Forbidden reconstruction camera')
        from sensing.depth_mask_repair import restore_supported_holes
        folder=out/'mask_repairs';folder.mkdir();repairs=[];cleaned=[]
        for i,record in enumerate(records):
            r=dict(record)
            if r.get('depth_npy') and r.get('mask_npy'):
                mask,repair=restore_supported_holes(np.load(r['mask_npy']),np.load(r['depth_npy']))
                repairs.append({'step':r['step'],'camera':r['camera'],**repair})
                if repair['added_pixels']:
                    path=folder/f'{i:04d}.npy';np.save(path,mask)
                    r.update(original_mask_npy=r['mask_npy'],mask_npy=str(path),
                             mask_cleanup='enclosed_depth_supported_foreground')
            cleaned.append(r)
        records=cleaned
        (out/'mask_repairs.json').write_text(json.dumps(repairs,indent=2))
        mesh,report=tsdf({'color_observations':records},out,'open3d_tsdf',a.voxel_m)
        mesh.export(out/'mesh.ply');(out/'fusion.json').write_text(json.dumps(report,indent=2))
        export_measured_asset(a.source,out,records=records)
        cal=json.loads((out/'inputs/cameras.json').read_text())
    mesh=trimesh.load(out/'mesh.ply',force='mesh',process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():raise ValueError('Invalid exported mesh')
    pairs=[];group_pairs=[]
    for view in cal['views']:
        photo=Image.open(out/'inputs'/view['image']).convert('RGB')
        render=Image.open(out/'renders'/f"view_{view['id']}.png").convert('RGB')
        mask=np.asarray(Image.open(out/'inputs'/view['mask']).convert('L'))>0
        y,x=np.where(mask)
        if len(x):
            box=(max(0,int(x.min())-12),max(0,int(y.min())-12),min(photo.width,int(x.max())+13),min(photo.height,int(y.max())+13))
            photo=photo.crop(box);render=render.crop(box)
        panel=Image.new('RGB',(640,344),'white');draw=ImageDraw.Draw(panel)
        for i,im in enumerate((photo,render)):
            scale=min(320/im.width,320/im.height)
            im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
            panel.paste(im,(i*320+(320-im.width)//2,24+(320-im.height)//2))
        draw.text((8,6),f"{view['id']} PHOTO | RENDER; {view['source_camera']} step {view['source_step']}",fill='black')
        filename=f"review_{view['id']}.jpg";panel.save(out/filename);pairs.append(filename)
        group_path=out/'renders/grouping'/f"view_{view['id']}.png"
        if group_path.exists():
            grouping=Image.open(group_path).convert('RGB')
            if len(x):grouping=grouping.crop(box)
            scale=min(320/grouping.width,320/grouping.height)
            grouping=grouping.resize((max(1,round(grouping.width*scale)),max(1,round(grouping.height*scale))),Image.Resampling.LANCZOS)
            panel.paste('white',(320,0,640,344));panel.paste(grouping,(320+(320-grouping.width)//2,24+(320-grouping.height)//2))
            draw.text((328,6),'COMPONENT IDS (diagnostic colors)',fill='black')
            filename=f"groups_{view['id']}.jpg";panel.save(out/filename);group_pairs.append(filename)
    report={'mesh_sha256':hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest(),
        'vertices':len(mesh.vertices),'faces':len(mesh.faces),'watertight':bool(mesh.is_watertight),
        'extents_m':mesh.extents.tolist(),'review_pairs':pairs,'reference_geometry_used':False,
        'full_asset_accepted':None,'acceptance_status':'not_assessed',
        'API_calls':0,'operation':'edit' if a.previous else 'measured_build',
        'scope':'Valid editable export and acquired-photo comparisons; missing surfaces and semantic parts require review.'}
    report['scene_objects']=json.loads((out/'checkpoint_state.json').read_text())['objects']
    if group_pairs:
        report['grouping_review_pairs']=group_pairs
        report['grouping_legend']=json.loads((out/'renders/grouping/legend.json').read_text())
    if (out/'observed_component_adoption.json').exists():
        report['component_adoption']=json.loads((out/'observed_component_adoption.json').read_text())
        report['component_partition']=json.loads((out/'component_partition/partition.json').read_text())
    (out/'harness_asset.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
