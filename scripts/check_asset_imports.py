"""Import the deduplicated asset pool in Isaac and test finite settling on a plane.

No robot, model call, reconstruction result or graspability claim is involved.
"""
import argparse,json,math,sys
from pathlib import Path
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--inventory',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--only',help='Audit a single source identity')
parser.add_argument('--ccd',action='store_true',help='Enable continuous collision detection in scene and rigid bodies')
parser.add_argument('--collider',choices=('convex_decomposition','convex_hull'),default='convex_decomposition')
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args();app=AppLauncher(args).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject,RigidObjectCfg
from isaaclab.sim import SimulationContext
from pxr import PhysxSchema,UsdPhysics,Usd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from runtime.asset_config import load_asset


def main():
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    inventory=json.loads(args.inventory.read_text());results=[];objects=[]
    sim=SimulationContext(sim_utils.SimulationCfg(dt=1/120,device=args.device,
        physx=sim_utils.PhysxCfg(enable_ccd=args.ccd)))
    ground=sim_utils.GroundPlaneCfg();ground.func('/World/Ground',ground)
    for i,row in enumerate(inventory['objects']):
        if args.only and row['identity']!=args.only:continue
        result=dict(identity=row['identity'],asset_json=row['asset_json'],status='pending')
        results.append(result)
        try:
            data=load_asset(row['asset_json']);x=(i%6)*.65;y=(i//6)*.65
            z=-row['bounds_m'][0][2]+.015
            spawn=sim_utils.UrdfFileCfg(asset_path=data['urdf'],scale=(data['scale'],)*3,
                usd_dir=str(out/'usd'/row['identity']),force_usd_conversion=True,
                fix_base=False,merge_fixed_joints=True,joint_drive=None,collider_type=args.collider,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=data['mass_kg']),
                collision_props=sim_utils.CollisionPropertiesCfg())
            obj=RigidObject(RigidObjectCfg(prim_path=f'/World/Asset_{i}',spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(pos=(x,y,z))))
            if args.ccd:
                for prim in Usd.PrimRange(sim.stage.GetPrimAtPath(f'/World/Asset_{i}')):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)
            objects.append((obj,result,(x,y)))
            result['status']='imported'
        except Exception as exc:result.update(status='import_failed',error=str(exc)[:1500])
        (out/'progress.json').write_text(json.dumps(results,indent=2))
    sim.reset()
    tail={r['identity']:[] for _,r,_ in objects}
    for step in range(720):
        sim.step(render=False)
        for obj,row,_ in objects:
            obj.update(1/120)
            if step>=600:tail[row['identity']].append(obj.data.root_state_w[0].detach().cpu().tolist())
    for obj,row,xy in objects:
        samples=torch.tensor(tail[row['identity']]);state=samples[-1]
        finite=bool(torch.isfinite(samples).all());max_linear=float(torch.linalg.vector_norm(samples[:,7:10],dim=1).max())
        max_angular=float(torch.linalg.vector_norm(samples[:,10:13],dim=1).max())
        displacement=math.hypot(float(state[0])-xy[0],float(state[1])-xy[1])
        stayed_near_plane=bool(-.05<float(state[2])<.5 and displacement<.25)
        passed=finite and stayed_near_plane and max_linear<.02 and max_angular<.2
        row.update(status='passed' if passed else 'settling_failed',finite=finite,
            final_root_state=state.tolist(),max_last_second_linear_m_s=max_linear,
            max_last_second_angular_rad_s=max_angular,xy_displacement_m=displacement)
    report=dict(objects=results,passed=sum(r['status']=='passed' for r in results),total=len(results),
        simulation_seconds=6,ccd_requested=args.ccd,ccd_supported=not args.device.startswith('cuda'),
        collider_type=args.collider,
        diagnostic_thresholds=dict(linear_m_s=.02,angular_rad_s=.2,xy_displacement_m=.25),
        scope='URDF import and six-second isolated gravity settling; not graspability, contacts with a gripper, part articulation or reconstruction acceptance.',
        model_calls=0)
    (out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='objects'}))


try:main()
finally:app.close(wait_for_replicator=False,skip_cleanup=True)
