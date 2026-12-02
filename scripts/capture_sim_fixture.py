"""Isaac RGB-D fixture capture for backend tests, independent of grasp success.

A single calibrated virtual camera follows a fixed orbit. The object frame is
the initial measured foreground centre and remains fixed with the table. This
is a static calibration diagnostic, not a reachable robot or active-policy run.
"""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--views',type=int,default=8)
p.add_argument('--width',type=int,default=512);p.add_argument('--height',type=int,default=512)
p.add_argument('--elevations-deg',type=float,nargs='+',help='Multiple above-table rings; --views azimuths per ring. Default preserves the legacy orbit.')
p.add_argument('--radius-m',type=float,default=.30)
p.add_argument('--render-device',default='cuda:0')
a=p.parse_args();out=a.output.resolve()
from sensing.fixture_views import orbit_offsets
orbit=orbit_offsets(a.views,a.elevations_deg,a.radius_m)
if not 128<=a.width<=2048 or not 128<=a.height<=2048:p.error('Resolution must be in 128..2048')
if not a.render_device.startswith('cuda:') or not a.render_device[5:].isdigit():p.error('Render device must be cuda:<GPU index>')
if out.exists():raise ValueError('Use a new output directory')
sys.argv=['simulation.py','--robot-policy','candidate','--grasp-policy-input','legacy-geometry',
    '--no-api','--headless','--enable_cameras','--sensor-mode','rgbd',
    '--asset',str(a.asset.resolve()),'--output-dir',str(out),'--camera-width',str(a.width),'--camera-height',str(a.height),'--top-camera-focal-mm','24',
    '--device',a.render_device,'--kit_args',f'--/renderer/activeGpu={int(a.render_device[5:])} --/renderer/multiGpu/enabled=false']
import simulation as base
import numpy as np,torch
from PIL import Image
from sensing.vision_geometry import pose_fields,transform,unproject
from sensing.single_rgbd import foreground
from sensing.perception_client import refresh_rendered_cameras
from evaluation.simulation_evaluation import SimulationEvaluation

def main():
    started=time.monotonic();cfg=base.SceneCfg(num_envs=1,env_spacing=2.,replicate_physics=True)
    cfg.left_robot=None;cfg.right_robot=None;cfg.wrist_camera=None;cfg.left_wrist_camera=None;cfg.camera_housing=None
    cfg.object.spawn.usd_dir=str(out/'simulator_cache');cfg.object.spawn.force_usd_conversion=True
    sim=base.sim_utils.SimulationContext(base.sim_utils.SimulationCfg(use_fabric=False,dt=1/120,render_interval=8,device='cpu'))
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_fabric(False)
    scene=base.InteractiveScene(cfg)
    # Isaac Sim 5.1 can deadlock in reset/play when an imported material is
    # compiled by the asynchronous renderer. Set this per process, without
    # modifying the shared Kit user settings or another running simulation.
    import carb
    settings=carb.settings.get_settings()
    previous={key:settings.get(key) for key in ('/app/asyncRendering','/app/asyncRenderingLowLatency')}
    for key in previous:settings.set(key,False)
    (out/'renderer_initialization.json').write_text(json.dumps(dict(
        previous_settings=previous,requested_async_rendering=False,
        reason='Isaac Sim 5.1 material/reset synchronization workaround',
        source='https://forums.developer.nvidia.com/t/isaacsim-5-1-hangs-with-external-mdl-material-loading-plus-full-experience-file/349513'),indent=2))
    print('Fixture scene created; resetting physics with synchronous rendering.',flush=True)
    sim.reset();scene.reset();camera=scene['top_camera'];step=0
    print('Fixture physics reset completed.',flush=True)
    evaluation=SimulationEvaluation(scene['object'],out,'teddy',1.,base.custom_asset['reference_mesh'])
    def advance(n):
        nonlocal step
        for _ in range(n):scene.write_data_to_sim();sim.step();scene.update(1/120);step+=1
    advance(180)
    def capture(eye,focus,origin=None):
        camera.set_world_poses_from_view(torch.tensor([eye],dtype=torch.float32),torch.tensor([focus],dtype=torch.float32))
        advance(8);refresh_rendered_cameras(sim,[camera])
        rgb=base.rgb_np(camera.data.output['rgb'][0]);depth=base.depth_np(camera.data.output['distance_to_image_plane'][0])
        k=camera.data.intrinsic_matrices[0].cpu().numpy()
        r=dict(step=step,camera='fixture',sensor_mode='rgbd',phase='pregrasp',timestamp_s=step/120,
            camera_pos_xyz=camera.data.pos_w[0].cpu().numpy().tolist(),camera_quat_wxyz=camera.data.quat_w_ros[0].cpu().numpy().tolist(),
            intrinsics=[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])])
        # The initial workspace search only bootstraps a measured center.
        # Later cameras must follow that center: the standard scene places
        # some assets near x=0.2 m, where the bootstrap x<0.23 m box cuts them.
        mask=foreground(r,rgb,depth,center=origin[:3,3] if origin is not None else None)
        if origin is not None:r.update(**pose_fields(origin),object_pose_source='calibrated_static_workspace_frame',static_scene_assumed=True,
            registration_valid=True,tracking_valid=True,target_visible=bool(mask.sum()>120),mask_source='Measured-center depth foreground; supplied equally to all masked baselines',
            foreground_center_source='First acquired depth foreground bounding-box center; not target CAD pose')
        return r,rgb,depth,mask
    r,rgb,d,m=capture([.28,-.28,1.1],[0,0,.83]);pts=unproject(r,d,m)
    if len(pts)<120:raise ValueError('No measured fixture foreground')
    frame=np.eye(4);frame[:3,3]=np.quantile(pts,[.01,.99],axis=0).mean(0);focus=frame[:3,3]
    evaluation.initialize(frame)
    for name in ('rgb','depth','masks'):(out/name).mkdir(exist_ok=True)
    records=[]
    (out/'camera_plan.json').write_text(json.dumps(dict(poses=orbit,GT_read=False,
        scope='Predeclared virtual sensor orbit about measured foreground center; no robot reachability claim.'),indent=2))
    for i,view in enumerate(orbit):
        eye=focus+np.asarray(view['offset_m'])
        r,rgb,d,m=capture(eye.tolist(),focus.tolist(),frame)
        r['fixture_view']=view
        for key,folder,suffix,array in [('rgb','rgb','.png',rgb),('depth_npy','depth','.npy',d),('mask_npy','masks','.npy',m)]:
            path=out/folder/(str(i)+suffix)
            if suffix=='.png':Image.fromarray(array).save(path)
            else:np.save(path,array)
            r[key]=str(path)
        records.append(r);evaluation.record(step)
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (out/'metadata.json').write_text(json.dumps(dict(episode_status='completed',object=base.custom_asset['name'],object_scale=1.,asset=base.custom_asset,
        method='single_virtual_camera_static_fixture',sensor_mode='rgbd',API_calls=0,robot_executed=False,grasp_success=None,
        camera_count=1,full_asset_accepted=False,GT_for_generation=False,wall_seconds=time.monotonic()-started,
        image_size=[a.width,a.height],view_count=len(orbit),elevations_deg=a.elevations_deg,
        scope='Backend diagnostic. Calibrated fixed workspace frame, depth-derived masks; no robot reachability or active-policy claim.'),indent=2))
    print(json.dumps(dict(records=len(records),output=str(out),API_calls=0)),flush=True)

try:main()
finally:base.simulation_app.close(wait_for_replicator=False,skip_cleanup=True)
