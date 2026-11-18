"""Open an exported visual USD inside Isaac Sim; does not execute robots or certify physics."""
from pathlib import Path
import argparse,json
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--usd',type=Path,required=True);p.add_argument('--report',type=Path,required=True);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
launcher=AppLauncher(a);app=launcher.app
try:
    import omni.usd
    from pxr import UsdGeom
    if not omni.usd.get_context().open_stage(str(a.usd.resolve())):raise RuntimeError('USD stage open failed')
    for _ in range(5):app.update()
    stage=omni.usd.get_context().get_stage();meshes=[x for x in stage.Traverse() if x.IsA(UsdGeom.Mesh)]
    report={'usd_opened_in_isaac_sim':True,'mesh_prims':len(meshes),'meters_per_unit':UsdGeom.GetStageMetersPerUnit(stage),'up_axis':str(UsdGeom.GetStageUpAxis(stage)),'physics_simulated':False,'robot_grasped':False,'formal_benchmark':False}
    if not meshes:raise RuntimeError('No mesh prims')
    a.report.write_text(json.dumps(report,indent=2));print(report)
finally:app.close()
