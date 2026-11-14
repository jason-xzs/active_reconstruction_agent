"""Post-run evaluation only. Ground truth never enters the robot/model loop."""
from _bootstrap import ROOT
import argparse
import json
import os
import subprocess
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity
import trimesh
from reconstruction import chamfer_and_fscore,load_observations,quat_to_matrix_wxyz
from runtime.recordings import rollout_stream


def observed_surface_coverage(gt,records,n=50000,tolerance=.002):
    """Offline GT-area visibility, including actual robot occlusion/depth.

    Unlike atlas texel ratio this is area-uniform on the original surface.
    Never sent back to motion policy or reconstruction selection.
    """
    records=[r for r in records if r.get('depth_npy')]
    if not records:
        return {'available':False,'observed_surface_fraction':None,'negative_z_observed_fraction':None,
            'reason':'No measured depth; no sensor-grounded visibility coverage reported for RGB-only input.'}
    points,faces=trimesh.sample.sample_surface(gt,n,seed=np.random.default_rng(7))
    normals=gt.face_normals[faces];seen=np.zeros(n,dtype=bool);per_view=[]
    for rec in records:
        depth=np.load(rec['depth_npy']);mask=np.load(rec['mask_npy']).astype(bool)
        ro=quat_to_matrix_wxyz(rec['object_quat_wxyz']);rc=quat_to_matrix_wxyz(rec['camera_quat_wxyz'])
        cp=np.asarray(rec['camera_pos_xyz']);op=np.asarray(rec['object_pos_xyz'])
        camera=(points@ro.T+op-cp)@rc
        fx,fy,cx,cy=rec['intrinsics'];z=camera[:,2]
        u=np.rint(fx*camera[:,0]/np.maximum(z,1e-9)+cx).astype(int)
        v=np.rint(fy*camera[:,1]/np.maximum(z,1e-9)+cy).astype(int)
        front=np.sum(normals*((cp-op)@ro-points),axis=1)>0
        valid=(z>0)&(u>=0)&(v>=0)&(u<depth.shape[1])&(v<depth.shape[0])&front
        indices=np.where(valid)[0];iu=u[indices];iv=v[indices]
        good=mask[iv,iu]&np.isfinite(depth[iv,iu])&(np.abs(depth[iv,iu]-z[indices])<=tolerance)
        visible=np.zeros(n,dtype=bool);visible[indices[good]]=True;seen|=visible
        back=normals[:,2]<-.5
        per_view.append({'camera':rec['camera'],'capture_index':rec['step'],
            'visible_fraction':float(visible.mean()),'negative_z_visible_fraction':float(visible[back].mean())})
    back=normals[:,2]<-.5
    return {'available':True,'protocol':'50K original-mesh samples, acquired mask, supplied estimated object poses and 2 mm measured depth agreement. Uses only views with measured depth; pose/segmentation error affects coverage. Offline only.',
        'observed_surface_fraction':float(seen.mean()),'negative_z_observed_fraction':float(seen[back].mean()),
        'back_subset_definition':'GT canonical outward normal Z < -0.5','per_view':per_view}


def evaluate(run):
    history = json.loads((run/'online_history.json').read_text())
    gt = trimesh.load(run/'gt_mesh.ply', force='mesh', process=False)
    records=load_observations(run/'observations.jsonl')
    rounds = []
    for cycle in history:
        print(f"[evaluate] round {cycle['round']}",flush=True)
        folder = run/cycle['model_dir']
        mesh = trimesh.load(folder/'mesh.ply', force='mesh', process=False)
        row = {**cycle, 'faces':len(mesh.faces), **chamfer_and_fscore(mesh,gt)}
        geometry=mesh.copy();geometry.merge_vertices(merge_tex=True,merge_norm=True)
        row.update(watertight_after_seam_merge=bool(geometry.is_watertight))
        row['observed_gt_surface_coverage']=observed_surface_coverage(gt,records[:cycle['observed_images']])
        meta=json.loads((folder/'metadata.json').read_text())
        rendered=folder/'renders'
        if 'accepted_execution' in meta:rendered=rendered/str(meta['accepted_execution'])
        elif meta.get('framework')!='Measured_RGBD_backend_with_agent_actions':
            raise ValueError('Missing accepted render execution for an unrecognized model backend')
        calibration=json.loads((folder/'inputs/cameras.json').read_text())
        appearance=[]
        for view in calibration['views']:
            name=view['image']
            reference=np.asarray(Image.open(folder/'inputs'/name).convert('RGB'))/255.
            prediction=np.asarray(Image.open(rendered/name).convert('RGB'))/255.
            # White background must not dominate reconstruction quality.
            mask_path=folder/'inputs'/view.get('mask',name.replace('view_','mask_'))
            if not mask_path.exists():continue
            mask=np.asarray(Image.open(mask_path).convert('L'))>127
            if not mask.any():continue
            residual=(reference-prediction)[mask]
            mse=float(np.mean(residual**2))
            _,ssim=structural_similarity(reference,prediction,channel_axis=2,data_range=1.,full=True)
            appearance.append({'view':view['id'],'masked_rgb_rmse_255':float(np.sqrt(mse)*255),
                'masked_psnr_db':float(-10*np.log10(max(mse,1e-12))),
                'masked_ssim':float(ssim[mask].mean()),'mask_pixels':int(mask.sum())})
        row['input_view_appearance_fit']=appearance
        row['texture']=json.loads((folder/'texture_report.json').read_text())
        rounds.append(row)
    camera_path=run/'camera_audit.jsonl'
    camera=[json.loads(line) for line in camera_path.read_text().splitlines() if line.strip()] if camera_path.exists() else []
    actions=json.loads((run/'actions.json').read_text()) if (run/'actions.json').exists() else []
    report={'protocol':{'geometry':'10,000 area-uniform surface samples per mesh; symmetric mean unsquared nearest-sample distance in metres; fixed canonical frame; no ICP or rescaling',
         'appearance':'Observed-input-view fit only, not held-out generalization. Masked PSNR and SSIM include geometry/alignment errors. Texture is observed lit RGB, not intrinsic albedo.',
         'ground_truth':'Offline evaluator only. See observation provenance: legacy archives have simulator-assisted calibration; sensor-only runs use estimated poses and RGB masks.'},
        'rounds':rounds,'camera':{'samples':len(camera)},
        'causal_actions':[a for a in actions if a.get('tool') in ('observe_object','reorient_and_observe','capture_verified_view')],
        'physics_paused_during_model_calls':True}
    if camera:
        report['camera'].update(max_mount_translation_error_mm=max(r['mount_translation_error_m'] for r in camera)*1000,
            max_optical_axis_error_deg=max(r['optical_axis_error_deg'] for r in camera),
            min_standoff_mm=min(r['standoff_m'] for r in camera)*1000)
    (run/'online_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    sheets=[]
    for row in rounds:
        source=Image.open(run/row['model_dir']/'comparison.png').convert('RGB')
        source.thumbnail((1536,720))
        canvas=Image.new('RGB',(1536,800),'white');canvas.paste(source,((1536-source.width)//2,55))
        ImageDraw.Draw(canvas).text((15,12),f"Online round {row['round']} | step {row['simulation_step']} | available images {row['observed_images']} | Chamfer {row['chamfer_mean_m']*1000:.3f} mm | F@5mm {row['fscore_at_5mm']:.3f}",fill='black')
        sheets.append(canvas)
    with imageio.get_writer(run/'model_progress.mp4',fps=6,codec='libx264') as writer:
        for sheet in sheets:
            for _ in range(18):writer.append_data(np.asarray(sheet))
    if sheets:sheets[-1].save(run/'model_comparison.png')
    # The lower panel always shows the latest *completed* checkpoint. A model
    # never appears before its causal acquisition step; offline camera renders
    # visualize it but are not additional evidence used by the agent.
    if any(not (run/r['model_dir']/'model_panel/back.png').exists() for r in rounds):
        env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
        library=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        if library and Path(library).is_dir():env['LD_LIBRARY_PATH']=library+os.pathsep+env.get('LD_LIBRARY_PATH','')
        with (run/'model_panel_render.log').open('w') as log:
            subprocess.run([os.environ.get('BLENDER_BIN','/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'),
                '--background','--factory-startup','--threads','4','--python-exit-code','2',
                '--python',str(ROOT/'scripts/blender_model_panels.py'),'--','--run',str(run)],
                env=env,stdout=log,stderr=log,check=True)
    import matplotlib
    try:font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),17)
    except OSError:font=ImageFont.load_default()
    panels=[]
    for row in rounds:
        panel=Image.new('RGB',(1440,400),(244,245,247));draw=ImageDraw.Draw(panel);draw.font=font
        for i,name in enumerate(('front','side','back')):
            rgba=Image.open(run/row['model_dir']/'model_panel'/f'{name}.png').convert('RGBA')
            panel.paste(rgba,(i*480,30),rgba)
            draw.text((i*480+20,10),name.upper()+' | reconstructed mesh only',fill='black')
        panels.append(panel)
    safety_file=run/'safety.jsonl'
    safety={int(r['step']):r for r in (json.loads(line) for line in safety_file.read_text().splitlines() if line.strip())} if safety_file.exists() else {}
    def compose(frame, completed, step, pause=None):
        canvas=Image.new('RGB',(1440,1040),'white');draw=ImageDraw.Draw(canvas);draw.font=font
        robot=frame.copy() if isinstance(frame,Image.Image) else Image.open(frame).convert('RGB')
        robot.thumbnail((1440,540))
        canvas.paste(robot,((1440-robot.width)//2,35))
        draw.text((20,12),f'ROBOT + FIXED WRIST CAMERA | simulation step {step}',fill='black')
        state=safety.get(step,{})
        if 'holding_tilt_deg' in state:
            status='Sequential arm repositioning' if state.get('holding_motion_active') else f'Left holding tilt {state["holding_tilt_deg"]:.0f} deg'
            gap=state.get('dual_arm_clearance',{}).get('inter_arm_clearance_m')
            if gap is not None:status+=f' | measured arm-envelope clearance {gap*1000:.0f} mm'
            draw.text((20,535),status,fill='black')
        if completed:
            row=rounds[completed-1];canvas.paste(panels[completed-1],(0,620))
            draw.text((20,590),f'CURRENT MESH | round {row["round"]} | acquired images {row["observed_images"]} | CD {row["chamfer_mean_m"]*1000:.3f} mm | F@2 {row["fscore_at_2mm"]:.3f} | F@5 {row["fscore_at_5mm"]:.3f}',fill='black')
        else:draw.text((20,650),'NO MODEL YET - waiting for the first observed-image reconstruction',fill='black')
        if pause:draw.text((20,565),pause,fill=(150,40,0))
        draw.text((20,1020),'Unseen surfaces may contain model priors; these independent views do not imply robot observation.',fill='black')
        return np.asarray(canvas)
    fps,frames=rollout_stream(run)
    if frames is not None:
        meta=json.loads((run/'metadata.json').read_text())
        cycle_index=0
        with imageio.get_writer(run/'closed_loop.tmp.mp4',fps=fps,codec='libx264') as writer:
            for step,frame in frames:
                while cycle_index<len(rounds) and rounds[cycle_index]['simulation_step']<=step:
                    row=rounds[cycle_index]
                    model_frame=compose(frame,cycle_index+1,step,f'PHYSICS PAUSED | model call {row["elapsed_s"]:.1f}s compressed to 2s | next motion follows this feedback')
                    for _ in range(int(2*fps)):writer.append_data(model_frame)
                    cycle_index+=1
                writer.append_data(compose(frame,cycle_index,step))
            ending='STOPPED: '+str(meta.get('failure_reason'))+' | retained model is partial' if meta.get('failure_reason') else 'Capture ended | model completeness: '+str(meta.get('model_complete',False))
            end_frame=compose(frame,cycle_index,step,ending)
            for _ in range(int(2*fps)):writer.append_data(end_frame)
        (run/'closed_loop.tmp.mp4').replace(run/'closed_loop.mp4')
        Image.fromarray(end_frame).save(run/'closed_loop_preview.png')
    print(json.dumps({'rounds':len(rounds),'final_chamfer_mm':rounds[-1]['chamfer_mean_m']*1000,'camera':report['camera']}))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    evaluate(parser.parse_args().run.resolve())
