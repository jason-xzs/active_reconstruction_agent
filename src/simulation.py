"""Two-Franka tabletop active capture demo for Isaac Sim 5.1 / Isaac Lab 2.3.

The default path uses a URDF rigid body and gripper contact. Object-oracle and
attachment flags are rejected. A
Code as Policies LMP generates continuous grasp/view programs while local
IK, speed limits and workspace checks remain deterministic and safety bounded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from runtime.camera_roles import DEFAULT_GRASP_CAMERAS, DEFAULT_RECONSTRUCTION_CAMERAS, perception_purpose, camera_usage

parser = argparse.ArgumentParser(description="Two Franka active reconstruction demo")
parser.add_argument('--reconstruction-cameras',nargs='+',choices=('top','wrist_left','wrist_right'),
    default=DEFAULT_RECONSTRUCTION_CAMERAS,help='Images allowed into reconstruction. Other cameras remain manipulation-only; historical three-camera reconstruction requires explicit opt-in.')
parser.add_argument('--grasp-cameras',nargs='+',choices=('top','wrist_left','wrist_right'),
    default=DEFAULT_GRASP_CAMERAS,
    help='Images allowed to grasp localization and grasp policies before contact. Held reconstruction may use --reconstruction-cameras. Use --grasp-cameras top with --sensor-mode top_rgbd for a strict top-only grasp ablation.')
parser.add_argument("--sensor-mode", choices=("top_rgbd", "rgb", "rgbd"), default="rgb", help="rgb: no depth; top_rgbd: top depth; rgbd: synchronized depth on all three cameras; no object oracle")
parser.add_argument('--left-camera-focal-mm',type=float,default=10.,help='Wide holding-wrist lens; retain useful object pixels at short standoff')
parser.add_argument('--right-camera-focal-mm',type=float,default=24.)
parser.add_argument('--top-camera-focal-mm',type=float,default=36.)
parser.add_argument('--camera-width',type=int,default=640,help='RGB/depth capture width; intrinsics are read from the actual sensor')
parser.add_argument('--camera-height',type=int,default=480,help='Capture height; 1280x960 improves small-object image detail at the same field of view')
parser.add_argument('--antialiasing',choices=('Off','FXAA','TAA','DLAA','DLSS'),default='DLSS',help='Explicit renderer sampling; DLAA avoids DLSS low-resolution upscaling')
parser.add_argument("--object", choices=("cube", "doll", "teddy"), default="cube")
parser.add_argument("--asset",type=Path,help="Registered custom asset.json; replaces --object and supplies metric placement/scale")
parser.add_argument('--initial-offset-xy',type=float,nargs=2,default=(0.,0.),help='Evaluation condition only; not supplied as an observed object pose')
parser.add_argument('--initial-yaw-deg',type=float,default=0.)
parser.add_argument("--task",choices=("full","grasp"),default="full",help="Stop after a verified grasp, or continue active observation/reconstruction")
parser.add_argument("--object-scale", type=float,
                    help="Uniform scale; defaults to cube=0.7 (59.5 mm), doll=0.5 (65 mm head).")
parser.add_argument("--output-root", type=str, default=str(ROOT / "outputs"))
parser.add_argument("--output-dir", type=str, help="Exact output directory; no timestamp or nested run directory")
parser.add_argument("--capture-step", type=int, default=3)
parser.add_argument("--capture-camera", choices=("both", "top", "wrist"), default="both",
                    help="Legacy offline baseline label; current online/batch reconstruction uses both saved streams.")
parser.add_argument("--explore-views", type=int, default=8)
parser.add_argument('--view-policy',choices=('agent','uniform','angular_nbv','rotation_diversity'),default='agent')
parser.add_argument('--acquisition-space',choices=('free','rotation-grid'),default='free')
parser.add_argument('--acquisition-fixture',type=Path,help='Declared acquisition-only initialization; not a full grasp trial')
parser.add_argument("--view-hold-steps", type=int, default=130)
parser.add_argument("--reorient-object", action="store_true",
                    help="Removed legacy oracle option; rejected. Use agent reorient_and_observe.")
parser.add_argument("--oracle-attachment", action="store_true",
                    help="Removed legacy oracle option; rejected.")
grasp_mode = parser.add_mutually_exclusive_group()
grasp_mode.add_argument("--pure-contact", action="store_true", default=True,
                        help="Use parallel-jaw contact dynamics (default).")
grasp_mode.add_argument("--grasp-joint-assist", dest="pure_contact", action="store_false",
                        help="Removed legacy fixed-joint option; rejected.")
parser.add_argument("--hold-tool-orientation", action="store_true",
                    help="Use pose IK to preserve the home gripper orientation during approach and lift.")
parser.add_argument("--cartesian-gain", type=float, default=0.02,
                    help="Per-step fraction of the remaining Cartesian target (lower is slower).")
parser.add_argument("--max-joint-step", type=float, default=0.006,
                    help="Per-step arm joint target clamp in radians.")
parser.add_argument("--video-step", type=int, default=4,
                    help="Save every Nth simulation frame into the full rollout video.")
parser.add_argument("--sensor-step", type=int, default=4,
                    help="Render/update RGB-D cameras every N physics steps to keep motion safe and reproducible.")
parser.add_argument("--robot-policy", choices=("codex-harness", "code-as-policies", "candidate", "direct-agent"), default="codex-harness")
parser.add_argument('--grasp-policy-input',choices=('uncalibrated','rgb-proprio','legacy-geometry'),default='uncalibrated')
parser.add_argument("--reconstruction-mode", choices=("online", "batch", "capture"), default="online")
parser.add_argument("--max-view-steps",type=int,default=1800)
parser.add_argument("--capture-only", action="store_true", help="Save robot observations; Blender reconstruction runs separately.")
parser.add_argument("--no-api", action="store_true")
parser.add_argument("--max-steps", type=int, help="Optional hard stop; otherwise includes all retry phases")
parser.add_argument("--max-grasp-attempts", type=int, choices=range(1, 4), default=3)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
from runtime.sensor_contract import validate_sensor_contract
try:validate_sensor_contract(args_cli.robot_policy,args_cli.grasp_policy_input,args_cli.task,args_cli.view_policy,args_cli.acquisition_space)
except ValueError as exc:parser.error(str(exc))
from runtime.asset_config import load_asset
custom_asset=load_asset(args_cli.asset) if args_cli.asset else None
if custom_asset:
    if args_cli.object_scale is not None:parser.error('Put the custom asset scale in asset.json; do not also pass --object-scale')
    args_cli.object=custom_asset['name'];args_cli.object_scale=custom_asset['scale']
if args_cli.object_scale is None:
    args_cli.object_scale = {"cube":.7,"doll":.5,"teddy":1.0}[args_cli.object]
if not custom_asset and not 0.1 <= args_cli.object_scale <= 2.0:
    parser.error("--object-scale must be between 0.1 and 2.0")
if min(args_cli.explore_views, args_cli.view_hold_steps, args_cli.capture_step, args_cli.sensor_step, args_cli.video_step) < 1:
    parser.error("View counts and step intervals must be positive")
if min(args_cli.left_camera_focal_mm,args_cli.right_camera_focal_mm,args_cli.top_camera_focal_mm)<=0:parser.error('Focal lengths must be positive')
if not all(math.isfinite(v) and abs(v)<=.06 for v in args_cli.initial_offset_xy):parser.error('Initial XY offsets must be within +/-60 mm')
if not math.isfinite(args_cli.initial_yaw_deg) or abs(args_cli.initial_yaw_deg)>180:parser.error('Initial yaw must be within +/-180 degrees')
if not (64<=args_cli.camera_width<=4096 and 64<=args_cli.camera_height<=4096):parser.error('Camera dimensions must be between 64 and 4096 pixels')
if args_cli.max_steps is not None and args_cli.max_steps < 1:
    parser.error("--max-steps must be positive")
if args_cli.capture_only or args_cli.no_api or args_cli.task=='grasp':args_cli.reconstruction_mode="capture"
if args_cli.robot_policy=='codex-harness':
    if args_cli.no_api:parser.error('Codex harness requires its real CLI connection')
    if args_cli.grasp_policy_input=='legacy-geometry' and args_cli.sensor_mode!='rgbd':
        parser.error('Legacy measured-geometry harness requires RGB-D')
    if tuple(args_cli.grasp_cameras)!=('top','wrist_left') or tuple(args_cli.reconstruction_cameras)!=('top','wrist_right'):
        parser.error('Codex harness uses the fixed dual-camera purpose contract')
    args_cli.reconstruction_mode='capture'  # Modeling is selected through Codex tools, not automatic online calls.
if args_cli.oracle_attachment or not args_cli.pure_contact or args_cli.reorient_object:
    parser.error('Object oracle/attachment flags are disabled in the sensor-only pipeline')
if 'top' not in args_cli.grasp_cameras:
    parser.error('--grasp-cameras must include top because the measured localization contract requires a top reference')
if args_cli.sensor_mode == 'rgb' and len(args_cli.grasp_cameras) < 2:
    parser.error('A single grasp camera needs measured depth; use --sensor-mode top_rgbd or rgbd for --grasp-cameras top')
if args_cli.robot_policy == 'direct-agent' and args_cli.no_api:
    parser.error('direct-agent requires the enabled model API')
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import imageio.v2 as imageio
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, Articulation, RigidObject, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

from policy.agent_gateway import AstraAgent, AgentAPIError
from policy.code_policy import CodePolicyAgent
from runtime.request_budget import BudgetExceeded
from sensing.perception_client import PerceptionClient
from sensing.vision_geometry import transform
from evaluation.simulation_evaluation import SimulationEvaluation
from reconstruction import save_report
from motion.grasping import (GraspAttempts, GRASP_PHASES, RECOVERY_PHASES,
    advance_after_lift, insert_preclosure_recovery, fingers_open_in_phase)
from policy.online_reconstruction import OnlineReconstructor
from motion.wrist_camera import MOUNT_POSITION, camera_from_hand, orbit_pose, pointing_error_degrees, matrix_from_wxyz, camera_focus
from motion.isaac_camera import RigidWristCamera
from motion.franka_camera_ik import FrankaCameraIK
from motion.dual_arm_safety import DualArmSafety
from motion.holding_motion import plan_reorientation
from policy.visual_context import robot_observation_images
from motion.observer_motion import plan_camera,registered_camera_model
from runtime.camera_roles import allowed_cameras, camera_contract
ASSET_DIR = ROOT / "assets"


def make_output() -> Path:
    out = (Path(args_cli.output_dir) if args_cli.output_dir else Path(args_cli.output_root) / args_cli.object).resolve()
    if (out / "metadata.json").exists():
        raise RuntimeError("Output already contains an experiment; use the launcher with --replace or a new --name")
    for sub in ("frames/top", "frames/wrist", "frames/rollout",
                "depth/top", "depth/wrist", "mask/top", "mask/wrist"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return out


OUT = make_output()
ACTIVE_HARNESS = None
# Conversion writes temporary USD layers; concurrent episodes must never use
# the same output tree, even when they share a read-only source URDF/mesh.
OBJECT_USD_DIR = OUT / 'simulator_cache' / 'object'

# Object geometry is expressed in canonical object coordinates. The local OBJ/URDF
# assets avoid an unavailable Nucleus mount and carry distinct visual materials.
if custom_asset:
    OBJECT_Z=custom_asset['position_m'][2]
    object_shape=sim_utils.UrdfFileCfg(asset_path=custom_asset['urdf'],scale=(args_cli.object_scale,)*3,
        # URDF text may stay identical while its OBJ/MTL dependencies change.
        # Reconvert the small registered fixture instead of reusing stale USD.
        usd_dir=str(OBJECT_USD_DIR),force_usd_conversion=True,fix_base=False,merge_fixed_joints=True,
        joint_drive=None,collider_type='convex_decomposition',activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),mass_props=sim_utils.MassPropertiesCfg(mass=custom_asset['mass_kg']),
        collision_props=sim_utils.CollisionPropertiesCfg())
elif args_cli.object == "cube":
    OBJ_SIZE = 0.085 * args_cli.object_scale
    OBJECT_Z = 0.75 + OBJ_SIZE / 2.0 + 0.008
    object_shape = sim_utils.UrdfFileCfg(
        asset_path=str(ASSET_DIR / "textured_cube.urdf"),
        scale=(args_cli.object_scale,) * 3,
        usd_dir=str(OBJECT_USD_DIR),
        fix_base=False,
        merge_fixed_joints=True,
        joint_drive=None,
        collider_type="convex_hull",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.15),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    )
elif args_cli.object == "teddy":
    teddy_info=json.loads((ASSET_DIR/'scanned_teddy/normalization.json').read_text())
    OBJECT_Z=.75+teddy_info['extents_m'][2]*args_cli.object_scale/2+.008
    object_shape=sim_utils.UrdfFileCfg(asset_path=str(ASSET_DIR/'scanned_teddy/teddy.urdf'),
        scale=(args_cli.object_scale,)*3,usd_dir=str(OBJECT_USD_DIR),fix_base=False,
        merge_fixed_joints=True,joint_drive=None,collider_type="convex_decomposition",activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),mass_props=sim_utils.MassPropertiesCfg(mass=.08),
        collision_props=sim_utils.CollisionPropertiesCfg())
else:
    # The generated doll's shoes extend about 0.10 m below its root.  Place
    # the root high enough that the lowest collision geometry is above the
    # 0.75 m tabletop instead of starting interpenetrating with it.
    OBJECT_Z = 0.75 + 0.10 * args_cli.object_scale + 0.02
    object_shape = sim_utils.UrdfFileCfg(
        asset_path=str(ASSET_DIR / "toy_doll.urdf"),
        scale=(args_cli.object_scale,) * 3,
        usd_dir=str(OBJECT_USD_DIR),
        fix_base=False,
        merge_fixed_joints=True,
        joint_drive=None,
        collider_type="convex_decomposition",
        replace_cylinders_with_capsules=True,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.18),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    )

left_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/FrankaLeft")
left_cfg.init_state.pos = (-0.58, 0.0, 0.75)
left_cfg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
right_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/FrankaRight")
right_cfg.init_state.pos = (0.58, 0.0, 0.75)
right_cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.8, 1.25, 0.10),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.28, 0.20, 0.12)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.70)),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2200.0, color=(0.85, 0.85, 0.85)),
    )
    left_robot = left_cfg
    right_robot = right_cfg
    camera_housing = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FrankaRight/panda_hand/CameraHousing",
        spawn=sim_utils.CuboidCfg(size=(.035,.032,.025),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.08,.12,.16))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(.055,0.,-.015)))
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=object_shape,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(np.asarray(custom_asset['position_m'] if custom_asset else [0.,0.,OBJECT_Z])+
                      np.r_[args_cli.initial_offset_xy,0.]),
            rot=(float(np.cos(np.radians(args_cli.initial_yaw_deg)/2)),0.,0.,float(np.sin(np.radians(args_cli.initial_yaw_deg)/2)))),
    )
    top_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/TopCamera",
        update_period=0.0,
        update_latest_camera_pose=True,
        height=args_cli.camera_height,
        width=args_cli.camera_width,
        data_types=["rgb", "distance_to_image_plane"] if args_cli.sensor_mode in ("top_rgbd","rgbd") else ["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=args_cli.top_camera_focal_mm, horizontal_aperture=20.955, clipping_range=(0.01, 4.0)),
    )
    wrist_camera = CameraCfg(
        class_type=RigidWristCamera,
        prim_path="{ENV_REGEX_NS}/FrankaRight/panda_hand/WristCamera",
        offset=CameraCfg.OffsetCfg(pos=tuple(MOUNT_POSITION),rot=(1.0,0.0,0.0,0.0),convention="ros"),
        update_period=0.0,
        update_latest_camera_pose=True,
        height=args_cli.camera_height,
        width=args_cli.camera_width,
        data_types=["rgb", "distance_to_image_plane"] if args_cli.sensor_mode=="rgbd" else ["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=args_cli.right_camera_focal_mm, horizontal_aperture=20.955, clipping_range=(0.01, 4.0)),
    )

    left_wrist_camera = CameraCfg(
        class_type=RigidWristCamera,
        prim_path="{ENV_REGEX_NS}/FrankaLeft/panda_hand/WristCamera",
        offset=CameraCfg.OffsetCfg(pos=tuple(MOUNT_POSITION),rot=(1.,0.,0.,0.),convention="ros"),
        update_period=0.,update_latest_camera_pose=True,height=args_cli.camera_height,width=args_cli.camera_width,data_types=["rgb", "distance_to_image_plane"] if args_cli.sensor_mode=="rgbd" else ["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=args_cli.left_camera_focal_mm,horizontal_aperture=20.955,clipping_range=(.01,4.)))


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rgb_np(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    if arr.shape[-1] >= 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return arr


def depth_np(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    return np.squeeze(arr).astype(np.float32)


def write_combined(step: int, top: np.ndarray | None = None, wrist: np.ndarray | None = None, subdir: str = "combined") -> None:
    if top is None:
        top = imageio.imread(OUT / f"frames/top/{step:06d}.png")
    if wrist is None:
        wrist = imageio.imread(OUT / f"frames/wrist/{step:06d}.png")
    imageio.imwrite(OUT / f"frames/{subdir}/{step:06d}.png", np.concatenate([top, wrist], axis=1))


def save_rollout_frame(step: int, top_camera: Any, wrist_camera: Any, left_camera: Any = None) -> None:
    """Save both cameras during every phase, including approach/close/lift."""
    top = rgb_np(top_camera.data.output["rgb"][0])
    wrist = rgb_np(wrist_camera.data.output["rgb"][0])
    if left_camera is not None:
        top=np.concatenate([top,rgb_np(left_camera.data.output["rgb"][0])],axis=1)
    write_combined(step, top=top, wrist=wrist, subdir="rollout")


def save_agent_images(top_camera: Any, wrist_camera: Any, step: int, left_camera: Any = None,
                      camera_names: tuple[str, ...] | list[str] | None = None) -> list[Path]:
    directory = OUT / "agent_images"
    directory.mkdir(exist_ok=True)
    paths = []
    all_cameras = [("top", top_camera), *([("wrist_left", left_camera)] if left_camera is not None else []), ("wrist_right", wrist_camera)]
    allowed = set(camera_names) if camera_names is not None else {name for name, _ in all_cameras}
    for name, camera in all_cameras:
        if name not in allowed:
            continue
        path = directory / f"{step:06d}_{name}.png"
        imageio.imwrite(path, rgb_np(camera.data.output["rgb"][0]))
        paths.append(path)
    return paths


def interpolate(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * a + alpha * b


def main() -> int:
    global ACTIVE_HARNESS
    out = OUT
    (out/'capabilities.json').write_text(json.dumps({'holding_yaw_supported':True,'holding_yaw_range_deg':[-100,100]}))
    use_cap = args_cli.robot_policy == "code-as-policies" and not args_cli.no_api
    use_direct = args_cli.robot_policy == "direct-agent" and not args_cli.no_api
    use_harness = args_cli.robot_policy == 'codex-harness'
    online=OnlineReconstructor(out) if args_cli.reconstruction_mode=="online" else None
    reconstruction_feedback=None
    use_unknown_cap=use_cap and args_cli.grasp_policy_input in ('uncalibrated','rgb-proprio')
    if use_harness or use_unknown_cap:
        from harness.codex_agent import CodexHarnessAgent
        if use_unknown_cap:
            from harness.cap_agent import UncalibratedCaPAgent
        controller=UncalibratedCaPAgent if use_unknown_cap else CodexHarnessAgent
        agent=controller(out,{'robot':'dual_Franka_Panda','units':{'position':'m','joint':'rad'},
            'grasp_cameras':list(args_cli.grasp_cameras),'reconstruction_cameras':list(args_cli.reconstruction_cameras),
            'sensor_mode':'rgbd','camera_resolution':[args_cli.camera_width,args_cli.camera_height],
            'table_height_m':.75,'minimum_hand_height_m':.867,'max_joint_step_rad':args_cli.max_joint_step,
            'gripper_max_opening_m':.08,'physical_view_budget':args_cli.explore_views,
            'motion_execution':'IK, collision checks, calibrated camera mounts, measured grasp and registration checks',
            'robot_configuration_not_object_geometry':True})
        ACTIVE_HARNESS=agent
    else:agent = CodePolicyAgent(out) if use_cap else AstraAgent(enabled=not args_cli.no_api, audit_path=out / "agent_api.jsonl")
    sensor_step = max(1, int(args_cli.sensor_step))
    sim_cfg = sim_utils.SimulationCfg(
        render=sim_utils.RenderCfg(antialiasing_mode=args_cli.antialiasing),
        use_fabric=False,
        dt=1.0 / 120.0,
        render_interval=sensor_step,
        # One scene: CPU PhysX keeps USD, rendering and sensor poses in sync.
        # Isaac Sim 5.1 GPU physics mandates Fabric, whose child-camera cache
        # cannot be used as an independently verified rigid mount here.
        device='cpu',
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8, restitution=0.0),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    from isaacsim.core.simulation_manager import SimulationManager
    SimulationManager.enable_fabric(False)
    sim.set_camera_view(eye=[2.3, -2.3, 1.9], target=[0.0, 0.0, 0.85])
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True))
    sim.reset()
    scene.reset()
    sim_dt = sim.get_physics_dt()

    left = scene["left_robot"]
    right = scene["right_robot"]
    evaluation=SimulationEvaluation(scene["object"],out,args_cli.object,args_cli.object_scale,custom_asset["reference_mesh"] if custom_asset else None)
    top_camera = scene["top_camera"]
    wrist_camera = scene["wrist_camera"]
    left_camera=scene["left_wrist_camera"]
    if (use_harness or use_unknown_cap) and args_cli.grasp_policy_input in ('uncalibrated','rgb-proprio'):
        # Branch before either perception worker is constructed. Robot RGB
        # control never depends on target localization or object registration.
        # Optional raw camera-Z queries use no camera-to-world transform.
        from harness.memory import TaskMemory
        from runtime.rgb_episode import run_rgb_episode
        agent.memory=TaskMemory(agent.directory/'memory',{
            'robot':'dual_Franka_Panda','units':{'position':'m','joint':'rad'},
            'grasp_cameras':['top','wrist_left'],
            'sensor_input':'RGB, robot proprioception and optional agent-selected camera-Z depth' if args_cli.grasp_policy_input=='uncalibrated' else 'RGB and robot proprioception',
            'table_height_m':.75,'gripper_max_opening_m':.08,
            'control':'agent-selected arm poses and gripper commands; robot-only IK and collision guards',
            'no_camera_calibration':True,'no_object_localization':True})
        code=run_rgb_episode(sim,scene,agent,args_cli,out,evaluation)
        import threading
        threading.Timer(10.,lambda:os._exit(code)).start()
        simulation_app.close(wait_for_replicator=False,skip_cleanup=True)
        return code
    vision=PerceptionClient(out,args_cli.sensor_mode,{"cube":"the small six-colour textured cube","teddy":"the small beige stuffed teddy bear","doll":"the toy doll"}.get(args_cli.object,args_cli.object),camera_names=args_cli.reconstruction_cameras) if not args_cli.no_api else None
    # Separate maps, masks, identities and pose estimates. Filtering exported
    # images alone cannot remove left-wrist geometry from a shared tracker.
    grasp_vision=PerceptionClient(out/'manipulation',args_cli.sensor_mode,
        {"cube":"the small six-colour textured cube","teddy":"the small beige stuffed teddy bear","doll":"the toy doll"}.get(args_cli.object,args_cli.object),camera_names=args_cli.grasp_cameras) if not args_cli.no_api else None

    left_entity = SceneEntityCfg("left_robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
    right_entity = SceneEntityCfg("right_robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
    left_entity.resolve(scene)
    right_entity.resolve(scene)
    left_finger_ids, _ = left.find_joints(["panda_finger_joint.*"])
    right_finger_ids, _ = right.find_joints(["panda_finger_joint.*"])
    left_ee = left_entity.body_ids[0]
    right_ee = right_entity.body_ids[0]
    # Isaac Lab's reference controller uses body_id - 1 for a fixed-base
    # articulation because PhysX omits the root body from its Jacobian array.
    # Keep that convention here; no ad-hoc sign inversion is applied.
    left_jac = left_ee - 1 if left.is_fixed_base else left_ee
    right_jac = right_ee - 1 if right.is_fixed_base else right_ee
    # Pose IK constrains orientation; position-only IK does not.
    ik_cfg = DifferentialIKControllerCfg(command_type="pose",
                                        use_relative_mode=False, ik_method="dls")
    left_ik = DifferentialIKController(ik_cfg, 1, sim.device)
    right_ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose",use_relative_mode=False,ik_method="dls"),1,sim.device)

    left.update(sim_dt); right.update(sim_dt)
    # Explicitly write the configured Franka home state before commanding any
    # Cartesian motion. This removes reset-order dependent jumps.
    zero_left = torch.zeros_like(left.data.default_joint_vel)
    zero_right = torch.zeros_like(right.data.default_joint_vel)
    left.write_joint_state_to_sim(left.data.default_joint_pos.clone(), zero_left)
    right.write_joint_state_to_sim(right.data.default_joint_pos.clone(), zero_right)
    left.set_joint_position_target(left.data.default_joint_pos.clone())
    right.set_joint_position_target(right.data.default_joint_pos.clone())
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim_dt)
    left.update(sim_dt); right.update(sim_dt)
    left_quat_home = left.data.body_quat_w[0, left_ee].clone()
    right_quat_home = right.data.body_quat_w[0, right_ee].clone()
    perceived_object_center = np.full(3,np.nan)
    grasp_object_center = np.full(3,np.nan)
    records: list[dict[str, Any]] = []
    reference_records = []
    view_evidence_reference = []
    from sensing.measured_depth import RegisteredDepthKeyframes
    depth_keyframes=RegisteredDepthKeyframes() if args_cli.sensor_mode in ('rgbd','top_rgbd') else None
    action_records: list[dict[str, Any]] = []
    safety_records: list[dict[str, Any]] = []
    frame_count = 0
    grasp_commanded = False
    grasp_selected = False
    perception_locked = False
    perception_valid = False
    grasp_success = False
    attempts = GraspAttempts(max_attempts=args_cli.max_grasp_attempts,stable_steps_required=3)
    abort_reason = None
    lost_hold_steps = 0
    held_registration_recoveries = 0
    preclosure_view_recoveries = 0
    recovery_left_joints = None
    capture_index = 0
    left_target = left.data.body_pos_w[0, left_ee].detach().cpu().numpy()
    right_target = right.data.body_pos_w[0, right_ee].detach().cpu().numpy()
    # Persistent low-rate joint command buffers.  Recomputing a target as
    # ``q_actual + dq`` every cycle makes the high-PD actuator chase a moving
    # target and can reduce the measured motion to a crawl.  Advancing this
    # buffer by a bounded IK step gives a smooth trajectory while allowing the
    # actuator to track it.
    left_joint_command = left.data.joint_pos[:, left_entity.joint_ids].clone()
    right_joint_command = right.data.joint_pos[:, right_entity.joint_ids].clone()
    left_quat_np = left_quat_home.detach().cpu().numpy()
    right_quat_np = right_quat_home.detach().cpu().numpy()

    # Motion schedule. It leaves a long home settle and uses conservative
    # Cartesian/joint limits; every returned agent pose is clipped locally.
    # Each view can require a holding transition followed by a camera move,
    # with up to three explicitly checked replans. The old global phase used
    # only one movement budget per view and could expire mid-exploration while
    # all individual motions were still within their documented limits.
    exploration_step_budget=args_cli.explore_views*args_cli.max_view_steps*2*3
    strict_top_grasp = tuple(args_cli.grasp_cameras) == ('top',)
    # A top RGB-D sensor already supplies a metric stationary reference.  The
    # old bootstrap/parking/inspect stages were designed for a moving wrist;
    # keeping them here made a strict top-only grasp depend on an unseen wrist
    # view and falsely fail before contact.  The held phase still switches to
    # the declared reconstruction streams, so this is a grasp ablation rather
    # than a top-only reconstruction claim.
    # Keep a pre-contact right-wrist parking move for the later held capture,
    # but do not expose that wrist image to the top-only grasp decision.
    precontact_schedule = [("home", 120), ("park_observer",1800)] if args_cli.sensor_mode in ('rgbd','top_rgbd') else [("home", 120), ("bootstrap",1800), ("park_observer",1800)]
    grasp_schedule = [(name, length) for name, length in GRASP_PHASES if not (strict_top_grasp and name == 'inspect_grasp')]
    phases = precontact_schedule + grasp_schedule + ([] if args_cli.task=='grasp' else [("explore", exploration_step_budget)]) + [("finish", 120)]
    max_schedule = sum(n for _, n in phases) + (args_cli.max_grasp_attempts - 1) * sum(n for _, n in RECOVERY_PHASES + GRASP_PHASES)
    total_steps = args_cli.max_steps or (max_schedule + args_cli.max_grasp_attempts*2000)
    phase_start = 0
    phase_idx = 0
    phase_name, phase_len = phases[phase_idx]
    active_view = -1
    active_camera_position = np.array([0.52, 0.0, 1.17], dtype=np.float64)
    active_object_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    active_grasp_yaw=0.0
    left_grasp_quat=left_quat_np.copy()
    active_grasp_offset_z = 0.11
    active_grasp_offset_xy = np.zeros(2)
    recovery_target = left_target.copy()
    last_estimate_step = -999
    focus_offset_hand=None
    detail_focus_offset_hand=None
    view_started=0
    view_captured=True
    view_stable_steps=0
    view_waypoints=[]
    waypoint_index=0
    right_goal_quat=right_quat_np.copy()
    camera_safety_records=[]
    from motion.capture_readiness import CaptureReadiness, TrackingCadence, RegistrationMotionGate
    capture_readiness=CaptureReadiness()
    tracking_cadence=TrackingCadence(min_steps=int(os.getenv('RGB_TRACKING_MIN_STEPS','8')),
        max_steps=int(os.getenv('RGB_TRACKING_MAX_STEPS','16')),motion_pixels=float(os.getenv('RGB_TRACKING_MOTION_PIXELS','16')))
    camera_ik=FrankaCameraIK()
    camera_joint_goal=None
    solved_waypoint=None
    camera_route=[];camera_route_index=0
    camera_motion_feedback=None
    camera_motion_failures=0
    roots=[(r.data.root_pos_w[0].detach().cpu().numpy(),r.data.root_quat_w[0].detach().cpu().numpy()) for r in (left,right)]
    dual_safety=DualArmSafety(*roots)
    holding_tilt=0.0
    holding_yaw=0.0
    reference_hold_rotation=None
    holding_plan=[];holding_index=0;holding_stable=0;holding_stage_started=0
    holding_motion_active=False
    registration_gate=RegistrationMotionGate();return_path_checked=False
    verified_holding_angles=(0.,0.)
    holding_joint_goal=None
    clearance_report=None
    visual_state=None;last_valid_visual_state=None;bootstrap_chosen=False;bootstrap_stable=0;bootstrap_attempts=0;bootstrap_feedback=None;parking_chosen=False;parking_stable=0
    grasp_pose_retries=0
    bootstrap_motion_failures=0
    parking_failures=0;parking_feedback=None
    last_hold_check_step=-999
    lift_registration_lost_at=None
    lift_frozen_target=None
    estimated_lift=0.
    top_camera.set_world_poses_from_view(torch.tensor([[0.,-.02,2.20]],device=sim.device),torch.tensor([[0.,0.,.90]],device=sim.device))

    def joint_array(robot,entity):
        return robot.data.joint_pos[0,entity.joint_ids].detach().cpu().numpy().copy()

    def make_view_waypoints(focus):
        nonlocal view_waypoints,waypoint_index,solved_waypoint,camera_route,camera_route_index
        # Plan a collision-checked joint route to the requested view. Enforcing
        # arbitrary optical orbit arcs can drive the elbow into the other arm.
        view_waypoints=[(float(chosen['azimuth_deg']),float(chosen['elevation_deg']),float(chosen['distance_m']))]
        waypoint_index=0;solved_waypoint=None
        camera_route=[];camera_route_index=0

    def retry_camera_view(reason):
        nonlocal camera_motion_feedback,camera_motion_failures,view_captured,active_view,abort_reason
        camera_motion_failures+=1
        camera_motion_feedback={'reason':reason,'failed_request':{k:chosen[k] for k in ('azimuth_deg','elevation_deg','distance_m','tilt_deg') if k in chosen},
            'suggestion':'Choose a different reachable and collision-free view. If the back is occluded use left reorientation; if reorientation was rejected reduce tilt. No repeated failed request.'}
        if 'registration' in reason:
            failures=[r for r in action_records if r.get('tool')=='registration_motion_feedback'
                      and r.get('step',-1)>=view_started and r.get('registration_valid') is False]
            if failures:
                camera_motion_feedback['measurement_diagnostic']=failures[-1].get('measurement_diagnostic',{})
                if camera_motion_feedback['measurement_diagnostic'].get('reason')=='surface_pose_underconstrained':
                    camera_motion_feedback['suggestion']=(
                        'The visible depth surfaces could not constrain all six pose degrees of freedom along this path. '
                        'Collision-free IK does not certify visual tracking. Choose an intermediate overlapping view '
                        'near the last verified camera direction, preserving multiple differently oriented surfaces '
                        'or identifiable RGB markings. A larger standoff can preserve that overlap. '
                        'Acquire the bridge view before attempting the far side; do not repeat a similar close path.')
        if reason.startswith('holding_path_rejected') and reference_hold_rotation is not None and camera_motion_failures<3:
            alternatives=[]
            for tilt,yaw in [(0.,-90.),(0.,90.),(0.,-60.),(0.,60.),(-25.,-60.),(-25.,60.)]:
                try:
                    route,_,_=plan_reorientation(camera_ik,dual_safety,joint_array(left,left_entity),joint_array(right,right_entity),
                        reference_hold_rotation,holding_tilt,tilt,focus,focus_offset_hand,holding_yaw,yaw)
                    alternatives.append({'holding_tilt_deg':tilt,'holding_yaw_deg':yaw,
                        'min_predicted_clearance_m':min(s['safety']['inter_arm_clearance_m'] for s in route)})
                except ValueError:continue
            camera_motion_feedback['reachable_holding_orientations']=alternatives
            camera_motion_feedback['suggestion']='These orientation transitions passed IK and full path clearance from CURRENT measured joints; they are a kinematic tool result, not a next-view policy. Choose one that exposes the missing region, then choose a camera direction; camera reachability still needs checking.'
        action_records.append({'step':frame_count,'tool':'camera_execution_feedback',**camera_motion_feedback})
        (out/'actions.json').write_text(json.dumps(action_records,indent=2))
        print('[view] rejected '+reason+'; requesting a different pose from the configured policy',flush=True)
        if camera_motion_failures>=3:
            abort_reason='camera_replans_exhausted';return False
        view_captured=True;active_view-=1
        return True

    def hand_pose():
        return transform(left.data.body_pos_w[0,left_ee].detach().cpu().numpy(),left.data.body_quat_w[0,left_ee].detach().cpu().numpy())

    if use_harness:
        def harness_state():
            accepted=sum(r.get('tool')=='capture_verified_view' for r in action_records)
            cameras={}
            for name,cam in (('top',top_camera),('wrist_left',left_camera),('wrist_right',wrist_camera)):
                k=cam.data.intrinsic_matrices[0].detach().cpu().numpy()
                cameras[name]={'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                    'T_world_camera':transform(cam.data.pos_w[0].detach().cpu().numpy(),cam.data.quat_w_ros[0].detach().cpu().numpy()).tolist()}
            return {'physics_step':frame_count,'timestamp_s':frame_count*sim_dt,
                'left_joints_rad':joint_array(left,left_entity).tolist(),'right_joints_rad':joint_array(right,right_entity).tolist(),
                'left_hand_pose_world':hand_pose().tolist(),
                'right_hand_pose_world':transform(right.data.body_pos_w[0,right_ee].detach().cpu().numpy(),right.data.body_quat_w[0,right_ee].detach().cpu().numpy()).tolist(),
                'gripper_opening_m':float(left.data.joint_pos[0,left_finger_ids].sum()),
                'camera_calibration':cameras,'grasp_verified':grasp_success,
                'registration_valid':bool((visual_state or {}).get('registration_valid')),
                'accepted_held_views':accepted,'remaining_views':max(0,args_cli.explore_views-accepted),
                'recent_actions':[{k:r[k] for k in ('step','tool','reason','outcome','status') if k in r} for r in action_records[-4:]],
                'motion_feedback':camera_motion_feedback}
        agent.state_provider=harness_state

    def perceive(phase,ground=False,initialize=False,*,allow_grounding=True,purpose=None):
        purpose=purpose or perception_purpose(phase,phase_name)
        if purpose not in ('manipulation','reconstruction'):
            raise ValueError('Unknown perception purpose')
        from sensing.perception_client import refresh_rendered_cameras
        refresh_rendered_cameras(sim,(top_camera,left_camera,wrist_camera))
        evaluation.record(frame_count)  # Write-only evaluation at this exact sensor step.
        frames=[]
        grippers=[]
        for name,robot,ee,ids in [('left',left,left_ee,left_finger_ids),('right',right,right_ee,right_finger_ids)]:
            state={'arm':name,'hand_pose_world':transform(robot.data.body_pos_w[0,ee].detach().cpu().numpy(),
                robot.data.body_quat_w[0,ee].detach().cpu().numpy()).tolist(),
                'finger_positions_m':robot.data.joint_pos[0,ids].detach().cpu().numpy().astype(float).tolist()}
            # Keep synchronized FK for all visual arm links.  The previous
            # stream contained only hand/finger poses, so top-camera masks
            # could retain a forearm silhouette even though the gripper ray
            # test passed.  This is measured simulator state, not target CAD
            # or a semantic mask, and lets the offline visibility filter use
            # the same calibrated capture state for every camera.
            body_names=list(getattr(robot,'body_names',[]))
            link_poses={}
            for link_index in range(8):
                link_name=f'panda_link{link_index}'
                if link_name not in body_names:
                    link_poses={};break
                body_index=body_names.index(link_name)
                link_poses[link_name]=transform(robot.data.body_pos_w[0,body_index].detach().cpu().numpy(),
                    robot.data.body_quat_w[0,body_index].detach().cpu().numpy()).tolist()
            if len(link_poses)==8:
                state['arm_link_poses_world']=link_poses
            grippers.append(state)
        all_frames=[]
        for name,cam in (("top",top_camera),("wrist_left",left_camera),("wrist_right",wrist_camera)):
            k=cam.data.intrinsic_matrices[0].detach().cpu().numpy()
            all_frames.append({'camera':name,'rgb':rgb_np(cam.data.output['rgb'][0]),
                'robot_grippers':grippers,'robot_state_step':int(frame_count),
                'depth':depth_np(cam.data.output['distance_to_image_plane'][0]) if args_cli.sensor_mode=='rgbd' or (name=='top' and args_cli.sensor_mode=='top_rgbd') else None,
                'camera_pos_xyz':cam.data.pos_w[0].detach().cpu().numpy().tolist(),
                'camera_quat_wxyz':cam.data.quat_w_ros[0].detach().cpu().numpy().tolist(),
                'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])]})
        # Route by purpose, not just time: a reconstruction reference can be
        # captured before contact without becoming grasp-policy evidence.
        allowed = set(args_cli.grasp_cameras if purpose=='manipulation' else args_cli.reconstruction_cameras)
        frames = [frame for frame in all_frames if frame['camera'] in allowed]
        if not any(frame['camera']=='top' for frame in frames):
            raise RuntimeError(f'Camera contract removed top from {phase}; top is required for localization')
        hp=hand_pose()
        client=grasp_vision if purpose=='manipulation' else vision
        result=client.observe(frames,hp,frame_count,phase,float(left.data.joint_pos[0,left_finger_ids].sum()),
            ground,initialize,allow_grounding=allow_grounding)
        result['perception_context']=purpose
        from runtime.observation_roles import assign_camera_roles
        # A depth-only coarse localization packet is a valid bootstrap
        # intermediate state and intentionally contains no camera records.
        # Do not index ``records`` until the perception worker has produced
        # the synchronized, mask-bearing observation packet.  The old
        # unconditional access turned this normal state into a pre-grasp
        # ``KeyError`` and stopped every three-camera run before grasping.
        if result.get('records') is not None:
            result['records']=assign_camera_roles(result['records'],args_cli.reconstruction_cameras)
            for record in result['records']:
                record['perception_context']=purpose
                record['camera_role']=camera_usage(args_cli.grasp_cameras,args_cli.reconstruction_cameras)[record['camera']]
                record['reconstruction_eligible']=purpose=='reconstruction' and record['camera'] in args_cli.reconstruction_cameras
        if phase=='held' and phase_name=='explore' and active_view>=0 and not view_captured:
            before=registration_gate.mode
            registration_gate.observe(frame_count,result.get('registration_valid',False),
                [joint_array(left,left_entity),joint_array(right,right_entity)])
            if before!=registration_gate.mode:
                action_records.append({'step':frame_count,'tool':'registration_motion_feedback','from':before,
                    'to':registration_gate.mode,'registration_valid':result.get('registration_valid',False),
                    'reason':registration_gate.reason,'API_grounding_requested':bool(ground),
                    'measurement_diagnostic':{k:v for k,v in (result.get('measured_depth_registration') or {}).items()
                        if k in ('reason','scaled_singular_values','overlap','holdout_plane_rmse_m','holdout_distance_p90_m')}})
                (out/'actions.json').write_text(json.dumps(action_records,indent=2))
        observer=next((frame for frame in frames if frame['camera']=='wrist_right'),frames[0])
        tracking_cadence.captured(frame_count,result.get('estimated_object_pose'),hp if phase=='held' else None,
            observer['camera_pos_xyz'],quat_to_matrix(observer['camera_quat_wxyz']),
            observer['intrinsics'],observer['rgb'].shape[:2])
        return result

    def write_observations():
        all_records=reference_records+records
        (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in all_records))
        # Keep the complete sensor audit, but publish an unambiguous stream
        # for every reconstruction backend.  The left wrist may be essential
        # for localization and grasp execution; it is never silently fused.
        from runtime.observation_roles import reconstruction_records
        (out/'reconstruction_observations.jsonl').write_text(
            ''.join(json.dumps(r)+'\n' for r in reconstruction_records(all_records)))

    def perceive_checkpoint(phase,initialize=False):
        # Bootstrap still grounds identity independently. For established RGB-D
        # tracking, first verify current measurements without an API request.
        if args_cli.sensor_mode=='rgbd' and visual_state and visual_state.get('initialized'):
            from sensing.measured_depth import reusable_depth_checkpoint
            result=perceive(phase,initialize=initialize,allow_grounding=False)
            reuse=reusable_depth_checkpoint(result)
            with (out/'vision/checkpoint_grounding.jsonl').open('a') as stream:
                stream.write(json.dumps({'step':frame_count,'phase':phase,'reused_registered_temporal_identity':reuse,
                    'grounding_required':not reuse})+'\n')
            if reuse:return result
        return perceive(phase,ground=True,initialize=initialize)

    def check_grasp_view(result):
        from motion.observer_motion import grasp_path_landmark_visibility
        points=np.asarray(result.get('registration_landmarks_object_m',[])).reshape(-1,3)
        pose=np.asarray(result['estimated_object_pose']);world=points@pose[:3,:3].T+pose[:3,3]
        record=dict(next((r for r in result['records'] if r['camera']=='wrist_right'),
                         next(r for r in result['records'] if r['camera']=='top')),
            image_shape=[args_cli.camera_height,args_cli.camera_width])
        goal=np.eye(4);goal[:3,:3]=quat_to_matrix(left_grasp_quat)
        goal[:3,3]=grasp_object_center+np.r_[active_grasp_offset_xy,active_grasp_offset_z]
        report=grasp_path_landmark_visibility(world,record,hand_pose(),goal,safety=dual_safety,
            left_joints=joint_array(left,left_entity),right_joints=joint_array(right,right_entity))
        with (out/'vision/grasp_view_preview.jsonl').open('a') as stream:
            stream.write(json.dumps({'step':frame_count,**report})+'\n')
        return report

    while simulation_app.is_running() and frame_count < total_steps:
        if frame_count-phase_start>=phase_len and phase_name in ('approach','descend'):
            measured_hand=left.data.body_pos_w[0,left_ee].detach().cpu().numpy()
            measured_quat=left.data.body_quat_w[0,left_ee].detach().cpu().numpy()
            pos_error=float(np.linalg.norm(measured_hand-left_target))
            angle_error=float(2*np.arccos(np.clip(abs(np.dot(measured_quat,left_grasp_quat)),0,1)))
            if (pos_error>.025 or angle_error>.12) and phase_len<800:
                phase_len+=80
                print(f'[grasp-pose] waiting for {phase_name}: position={pos_error:.3f} angle={np.degrees(angle_error):.1f}',flush=True)
        if frame_count - phase_start >= phase_len:
            if phase_name in ('park_observer','inspect_grasp','recover_registration','recover_preclosure') and parking_stable < 24:
                abort_reason='observer_parking_not_reached';break
            if phase_name in ('approach','descend') and (pos_error>.025 or angle_error>.20):
                # A thin or low YCB object can leave the nominal closure pose
                # just outside the differential-IK/table-clearance basin even
                # though the lateral grasp is valid.  Raise the next bounded
                # descent target in 4 cm increments and let the same measured
                # controller settle again.  This is a local execution
                # recovery, not a silent grasp success: the eventual contact
                # and lift checks still decide the attempt.
                if grasp_pose_retries < 2 and phase_name == 'descend':
                    grasp_pose_retries += 1
                    active_grasp_offset_z += .04
                    action_records.append({'step':frame_count,
                        'tool':'grasp_pose_height_recovery',
                        'retry':grasp_pose_retries,
                        'new_offset_z':active_grasp_offset_z,
                        'position_error_m':pos_error,
                        'angle_error_deg':float(np.degrees(angle_error)),
                        'reason':'Nominal closure pose not reached; retry at a higher safe hand height before declaring grasp failure.',
                        'GT_read':False})
                    phase_start=frame_count;phase_len=360
                    continue
                abort_reason='grasp_pose_not_reached';break
            if phase_name == "lift":
                outcome = attempts.finish(frame_count, estimated_lift)
                action_records.append({"step": frame_count, "tool": "verify_grasp", "outcome": outcome,
                                       "attempt": attempts.history[-1]})
                print(f"[grasp] attempt={len(attempts.history)} outcome={outcome}", flush=True)
                if outcome=='proceed':
                    # Track the visually localized surface centre using the hand
                    # frame measured at closure, not the simulator object root.
                    view_captured=True
                    view_started=frame_count
                if strict_top_grasp and outcome == 'retry':
                    # The retry schedule must preserve the same camera
                    # contract; do not reinsert the wrist-only inspect stage.
                    phases[phase_idx + 1:phase_idx + 1] = RECOVERY_PHASES + grasp_schedule
                    retry_allowed = True
                else:
                    retry_allowed = advance_after_lift(phases, phase_idx, outcome)
                if not retry_allowed:
                    abort_reason = "grasp_attempts_exhausted"
                    break
            phase_idx += 1
            if phase_idx >= len(phases):
                break
            phase_start = frame_count
            phase_name, phase_len = phases[phase_idx]
            if phase_name == 'inspect_grasp':
                parking_chosen=False;parking_stable=0;parking_failures=0
                try:visual_state=perceive_checkpoint('pregrasp')
                except Exception as exc:abort_reason='closure_inspection_'+type(exc).__name__;break
                parking_feedback={'reason':'Choose the closure observation before descending. The hand may occlude central target landmarks; seek a view retaining identifiable corners, holes, texture patches or asymmetric regions from the clean references.',
                    'feature_inliers':visual_state['feature_inliers'],'visibility':visual_state['visibility_check']}
                # A visible silhouette alone cannot certify that the planned
                # descent retains independently registered landmarks.
                if visual_state.get('registration_valid') is True:
                    preview=check_grasp_view(visual_state)
                    if preview['accepted']:
                        parking_stable=24;phase_len=0;continue
                    parking_feedback.update(planned_grasp_visibility=preview,
                        reason='Current registration is valid, but planned descent/finger closure loses its RGB landmarks. Choose a side retaining them at contact height, not just approach height.')
            if phase_name == "recover_open":
                grasp_commanded = grasp_selected = False
                if vision:vision.call({"op":"unlock"})
                grasp_success = False
                recovery_target = left.data.body_pos_w[0, left_ee].detach().cpu().numpy().copy()
            if phase_name == "retreat":
                # Move away from the object before taking a fresh unobstructed image.
                recovery_target = np.array([-0.28, -0.20, 1.15])
            if phase_name == "observe":
                perception_locked = False
                perception_valid = False
                last_estimate_step = -999
            if phase_name == 'lift':
                # Closing may move an unknown object. Re-observe before lifting
                # instead of assuming the pregrasp object/hand transform held.
                pre_lift_state = visual_state
                try:visual_state=perceive_checkpoint('held')
                except Exception as exc:abort_reason='postclosure_perception_'+type(exc).__name__;break
                if strict_top_grasp and not visual_state.get('tracking_valid',False):
                    # The fixed top view can be fully covered at the instant
                    # of closure.  Permit the already measured hand/object
                    # relation to start the bounded lift, then require a
                    # fresh held RGB-D registration once the object clears the
                    # fingers.  This is an explicit occlusion recovery, not a
                    # grasp success or simulator-pose fallback.
                    action_records.append({'step':frame_count,'tool':'top_postclosure_occlusion',
                        'tracking_valid':False,'registration_valid':visual_state.get('registration_valid'),
                        'fallback':'last_top_rgbd_reference','GT_read':False})
                    visual_state = pre_lift_state
                elif not visual_state['tracking_valid']:
                    abort_reason='postclosure_pose_unverified';break
                vision.call({'op':'lock','hand_pose':hand_pose().tolist()})
                lift_registration_lost_at=None;lift_frozen_target=None
            if phase_name == "approach":
                # Lock the target after the unobstructed top-camera view.  As
                # the hand enters the image, saturated mesh faces and
                # self-occlusion can produce a less reliable centroid than
                # the initial observation.
                if not perception_valid:
                    abort_reason = "sensor_localization_failed"
                    break
                perception_locked = True
            if phase_name == "approach":
                if not reference_records:
                    abort_reason='multiview_initialization_missing';break
                # A fresh grasp-only packet; observer parking must not become
                # an indirect right-wrist input through a shared pose/mask.
                try:
                    grasp_state=perceive('pregrasp',ground=True,
                        initialize=True,purpose='manipulation')
                except Exception as exc:
                    abort_reason='grasp_observation_'+type(exc).__name__;break
                if not grasp_state.get('tracking_valid'):
                    abort_reason='grasp_observation_unverified';break
                perceived_object_center=np.asarray(grasp_state['surface_center_xyz'])
                if online is not None and not online.history:
                    from runtime.observation_roles import reconstruction_records
                    try:reconstruction_feedback=online.update(reconstruction_records(reference_records),frame_count,args_cli.object)
                    except Exception as exc:
                        abort_reason='online_model_failed_'+type(exc).__name__;break
                grasp_observation = {"phase": "grasp", "object": args_cli.object,
                    "attempt": len(attempts.history) + 1, "previous_attempts": attempts.history,
                    "measured_localization": {"center_xyz": perceived_object_center.tolist(),
                        "source": "calibrated_measured_RGBD_surface" if args_cli.sensor_mode=='rgbd' else "calibrated_RGB_geometry"},
                    "measured_visible_geometry": grasp_state.get('estimated_geometry'),
                    "image_order": "current "+", ".join(args_cli.grasp_cameras)+", followed by references from these same cameras",
                    "gripper_opening_m": 0.08, "table_height_m":.75, "minimum_hand_height_m":.867,
                    "yaw_definition":"0 closes along world Y; 90 closes along world X; approach remains vertical down",
                    "grasp_offset_definition": "Hand origin above visible surface; finger contact centre is 0.105 m below hand."}
                grasp_observation.update(grasp_cameras=list(args_cli.grasp_cameras),
                    left_hand_pose_world=hand_pose().tolist(),
                    left_joints=joint_array(left,left_entity).tolist(),
                    right_joints=joint_array(right,right_entity).tolist())
                from motion.grasp_workspace import grasp_workspace
                grasp_observation['grasp_workspace']=grasp_workspace(grasp_observation)
                # Strict top-only grasp input: reconstruction-only wrist
                # references captured after the decision are never sent back
                # to the grasp Agent as hidden extra cameras.
                grasp_reference_records=[r for r in reference_records
                    if r.get('camera') in set(args_cli.grasp_cameras)]
                images = robot_observation_images(save_agent_images(top_camera, wrist_camera, frame_count,left_camera,
                    camera_names=args_cli.grasp_cameras),grasp_reference_records)
                with (out/'grasp_policy_inputs.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step':frame_count,'policy':args_cli.robot_policy,
                        'cameras':list(args_cli.grasp_cameras),'images':[str(p) for p in images],
                        'observation':grasp_observation,'perception_context':'manipulation'})+'\n')
                try:
                    if use_direct:
                        # Direct planner mode deliberately receives no locally
                        # generated grasp catalog.  It proposes a Cartesian
                        # approach/contact action from the synchronized camera
                        # packet; this adapter only converts it to the legacy
                        # phase variables used by the deterministic executor.
                        direct_observation=dict(grasp_observation,
                            camera_roles=camera_usage(args_cli.grasp_cameras,args_cli.reconstruction_cameras),
                            camera_records=[{k:v for k,v in rec.items() if k not in ('rgb','depth_npy','mask_npy')}
                                            for rec in grasp_state.get('records',[])],
                            left_hand_pose_world=hand_pose().tolist(),
                            right_hand_pose_world=transform(right.data.body_pos_w[0,right_ee].detach().cpu().numpy(),
                                right.data.body_quat_w[0,right_ee].detach().cpu().numpy()).tolist(),
                            goal='Return one direct Cartesian grasp action. Do not choose or name a local candidate.')
                        direct=agent.choose_direct_grasp(direct_observation,images)
                        from scipy.spatial.transform import Rotation
                        contact=np.asarray(direct['contact_position_world'],dtype=float)
                        approach=np.asarray(direct['approach_position_world'],dtype=float)
                        quat=np.asarray(direct['hand_quaternion_wxyz'],dtype=float)
                        matrix=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
                        yaw=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
                        # A parallel-jaw top-down grasp is invariant under a
                        # 180-degree yaw flip.  Canonicalise that equivalent
                        # representation before the legacy phase executor
                        # constructs its bounded vertical grasp orientation.
                        yaw=((yaw + 90.0) % 180.0) - 90.0
                        chosen_grasp=dict(candidate_id='direct_grasp',tool='grasp_object',arm='left',
                            grasp_offset_xy=(contact[:2]-perceived_object_center[:2]).tolist(),
                            # ``grasp_offset_z`` is the hand origin at
                            # closure.  The direct schema includes a higher
                            # approach pose; using it here would leave the
                            # fingers above the object and make a valid direct
                            # action fail contact verification.
                            grasp_offset_z=float(contact[2]-perceived_object_center[2]),yaw_deg=yaw,
                            policy_source='direct_agent_cartesian',direct_action=direct)
                        action_records.append({'step':frame_count,'tool':'direct_agent_grasp_action',
                            'contact_position_world':contact.tolist(),'approach_position_world':approach.tolist(),
                            'hand_quaternion_wxyz':quat.tolist(),'GT_read':False})
                    else:
                        chosen_grasp = (agent.act(grasp_observation, images) if use_cap or use_harness else
                            agent.choose_action(grasp_observation, attempts.candidates(), image_paths=images))
                except (AgentAPIError,BudgetExceeded) as exc:
                    abort_reason='api_budget_stopped' if isinstance(exc,BudgetExceeded) else ('policy_validation_exhausted' if type(exc).__name__=='PolicyValidationError' else getattr(exc,'stop_reason','api_decision_failed'));break
                attempts.begin(chosen_grasp,observation=grasp_observation)
                # A language model can return a geometrically plausible
                # contact height that is below the calibrated safe hand
                # height for this scene.  Passing it straight to the
                # differential IK controller makes the arm chase a pose
                # through the table and reports a misleading grasp failure.
                # Keep the model's lateral/orientation decision, but enforce
                # the already declared safety contract before execution.
                requested_grasp_offset_z = float(chosen_grasp["grasp_offset_z"])
                minimum_hand_height = float(grasp_observation["minimum_hand_height_m"])
                minimum_offset_z = minimum_hand_height - float(perceived_object_center[2])
                active_grasp_offset_z = max(requested_grasp_offset_z, minimum_offset_z)
                if active_grasp_offset_z != requested_grasp_offset_z:
                    chosen_grasp = dict(chosen_grasp,
                        grasp_offset_z=active_grasp_offset_z,
                        safety_adjustment={
                            "type": "minimum_hand_height_clamp",
                            "requested_offset_z": requested_grasp_offset_z,
                            "executed_offset_z": active_grasp_offset_z,
                            "minimum_hand_height_m": minimum_hand_height,
                            "object_center_z_m": float(perceived_object_center[2]),
                            "GT_read": False,
                        })
                    action_records.append({"step": frame_count,
                        "tool": "grasp_height_safety_clamp",
                        "requested_offset_z": requested_grasp_offset_z,
                        "executed_offset_z": active_grasp_offset_z,
                        "minimum_hand_height_m": minimum_hand_height,
                        "GT_read": False})
                active_grasp_yaw=float(chosen_grasp.get('yaw_deg',0))
                from scipy.spatial.transform import Rotation
                rq=Rotation.from_euler('z',active_grasp_yaw,degrees=True)*Rotation.from_euler('x',180,degrees=True)
                q=rq.as_quat();left_grasp_quat=q[[3,0,1,2]]
                active_grasp_offset_xy = np.asarray(chosen_grasp["grasp_offset_xy"])
                grasp_object_center = perceived_object_center.copy()
                grasp_selected = True
                # Keep the fingers open while the selected grasp target is
                # visually refined.  The actual close is issued halfway
                # through this dwell, after the open gripper is centered.
                grasp_commanded = False
                action_records.append({"step": frame_count, **chosen_grasp,
                                       "status": "physx_contact_attempt",
                                       "agent_calls": agent.calls})

        phase_alpha = min(1.0, max(0.0, (frame_count - phase_start) / max(phase_len - 1, 1)))
        left_now = left.data.body_pos_w[0, left_ee].detach().cpu().numpy()
        right_now = right.data.body_pos_w[0, right_ee].detach().cpu().numpy()

        if phase_name == "home":
            left_target = left_now
            right_target = right_now
        elif phase_name == "bootstrap":
            if not perception_valid:
                abort_reason='RGB_target_localization_failed';break
            if not bootstrap_chosen:
                observation={'phase':'bootstrap','object':args_cli.object,'camera_mount':'rigid',
                    'focus_xyz':perceived_object_center.tolist(),'right_hand_xyz':right_now.tolist(),
                    'left_reorientation_available':False,'previous_views':[r for r in action_records if r.get('phase')=='bootstrap'],
                    'initialization_feedback':bootstrap_feedback,
                    'goal':'Object remains on table. Acquire an oblique RGB view to initialize metric multiview geometry BEFORE grasp. Focus height in RGB mode is a coarse TABLE prior, not measured object pose. Use observe_object only; do not move left arm.'}
                try:chosen=agent.act(observation,save_agent_images(top_camera,wrist_camera,frame_count,left_camera,
                    camera_names=args_cli.reconstruction_cameras))
                except (AgentAPIError,BudgetExceeded) as exc:
                    abort_reason='api_budget_stopped' if isinstance(exc,BudgetExceeded) else ('policy_validation_exhausted' if type(exc).__name__=='PolicyValidationError' else getattr(exc,'stop_reason','api_decision_failed'));break
                try:
                    _,_,eye=orbit_pose(perceived_object_center,chosen['azimuth_deg'],chosen['elevation_deg'],chosen['distance_m'])
                    solution,camera_route,check=plan_camera(camera_ik,dual_safety,joint_array(left,left_entity),joint_array(right,right_entity),eye,perceived_object_center,None)
                except ValueError as exc:
                    bootstrap_motion_failures+=1
                    bootstrap_feedback={'reason':str(exc),'failed_request':chosen,'suggestion':'Change azimuth/elevation or distance to a reachable overlapping view; no physical move was executed.'}
                    action_records.append({'step':frame_count,'tool':'bootstrap_motion_rejected','feedback':bootstrap_feedback})
                    if bootstrap_motion_failures>=3:abort_reason='bootstrap_replans_exhausted';break
                    continue
                camera_route_index=0
                camera_joint_goal=torch.tensor(camera_route[0],device=sim.device,dtype=torch.float32).reshape(1,7)
                bootstrap_hand=solution['hand_position'];bootstrap_chosen=True;bootstrap_attempts+=1
                right_goal_quat=solution['hand_quaternion']
                action_records.append({'step':frame_count,'phase':'bootstrap',**chosen,'path_safety':check})
            left_target=left_now;right_target=bootstrap_hand
            if camera_route_index<len(camera_route)-1 and np.max(np.abs(joint_array(right,right_entity)-camera_route[camera_route_index]))<.012:
                camera_route_index+=1
                camera_joint_goal=torch.tensor(camera_route[camera_route_index],device=sim.device,dtype=torch.float32).reshape(1,7)
            if camera_route_index==len(camera_route)-1 and np.linalg.norm(right_now-bootstrap_hand)<.012:bootstrap_stable+=1
            else:bootstrap_stable=0
            if bootstrap_stable>=24:
                try:visual_state=perceive('pregrasp',ground=True,initialize=True)
                except ValueError as exc:
                    # A second view can still be geometrically valid while
                    # failing the current RGB bootstrap (for example too few
                    # reliable stereo points).  Treat that as an
                    # initialization observation failure and request one more
                    # bounded, overlapping view.  Previously this escaped as
                    # a generic ValueError and stopped before grasping, so a
                    # recoverable perception failure was misreported as a
                    # policy/IK failure.
                    bootstrap_feedback={
                        'initialized': False,
                        'tracking_valid': False,
                        'needs_additional_view': True,
                        'reason': str(exc),
                        'bootstrap_attempts': bootstrap_attempts,
                        'suggestion': 'Choose a new overlapping azimuth/elevation with visible object texture or silhouette; do not repeat the last view.',
                    }
                    action_records.append({'step':frame_count,
                        'tool':'request_initialization_view',
                        'feedback':bootstrap_feedback,
                        'recoverable':bootstrap_attempts < 6})
                    if bootstrap_attempts>=6:
                        abort_reason='visual_initialization_insufficient_views'
                        break
                    bootstrap_chosen=False;bootstrap_stable=0;phase_len+=1800
                    continue
                except Exception as exc:
                    abort_reason='visual_initialization_'+type(exc).__name__;break
                if visual_state.get('needs_additional_view'):
                    bootstrap_feedback=visual_state
                    if bootstrap_attempts>=6:abort_reason='visual_initialization_insufficient_views';break
                    bootstrap_chosen=False;bootstrap_stable=0;phase_len+=1800
                    action_records.append({'step':frame_count,'tool':'request_initialization_view','feedback':visual_state})
                    print('[vision] RGB initialization needs another agent-selected view',flush=True)
                    continue
                if not visual_state['tracking_valid']:abort_reason='visual_initialization_unverified';break
                perceived_object_center=np.array(visual_state['surface_center_xyz']);perception_valid=True
                if visual_state.get('initialized') or visual_state.get('tracking_valid'):
                    last_valid_visual_state = visual_state
                if strict_top_grasp:
                    # The measured top RGB-D packet is the complete stationary
                    # pre-contact reference when no moving grasp camera is
                    # exposed.  Publish it before entering approach.
                    reference_records = list(visual_state.get('records', []))
                    (out/'pregrasp.json').write_text(json.dumps(reference_records,indent=2))
                    write_observations()
                    evaluation.initialize(np.array(visual_state['estimated_object_pose']))
                if not strict_top_grasp:
                    reference_records=visual_state['records']
                capture_index=1
                (out/'pregrasp.json').write_text(json.dumps(reference_records,indent=2));write_observations()
                evaluation.initialize(np.array(visual_state['estimated_object_pose']))
                phase_len=frame_count-phase_start
        elif phase_name in ('park_observer','inspect_grasp','recover_registration','recover_preclosure'):
            # Keep a separate calibrated view through closure; a blind parked
            # wrist loses the only unobstructed evidence of object slippage.
            watch_focus=camera_focus(visual_state, fallback=perceived_object_center)
            if phase_name=='recover_registration':
                # A propagated focus can aim the camera, but cannot certify a
                # held pose or contribute reconstruction measurements.
                watch_focus=camera_focus(visual_state)
            if not parking_chosen:
                from motion.view_evidence import history as acquired_view_history
                observation={'phase':phase_name,'object':args_cli.object,'camera_mount':'rigid',
                    'focus_xyz':watch_focus.tolist(),'right_hand_xyz':right_now.tolist(),
                    'visible_target_surface_xyz':perceived_object_center.tolist(),
                    'motion_feedback':parking_feedback,
                    'previous_views':[{k:r[k] for k in ('phase','step','azimuth_deg','elevation_deg','distance_m') if k in r}
                        for r in action_records if r.get('phase') in ('bootstrap','park_observer','inspect_grasp')],
                    'acquired_object_relative_views':acquired_view_history([r for r in reference_records if r['camera']=='wrist_right']),
                    'estimated_object_pose':visual_state['estimated_object_pose'],
                    'goal':'Choose a distant observation parking view that keeps the target visible before closure and through the short lift. Focus is the MIDPOINT of the expected lift corridor, 8 cm above the currently measured surface, not an object pose. Choose a reachable azimuth toward distinctive target regions actually visible in RGB, often within +/-30 to 60 degrees, elevation 15-25 degrees and 0.38-0.42 m standoff. This is a second clean calibration view: change direction by at least 25 degrees from the bootstrap, not just radial distance; keep clear of the approaching left hand. Use observe_object only. The camera must still see the actual tabletop object below this focus.'}
                if phase_name=='inspect_grasp':
                    observation['goal']='Left fingers are open at the safe APPROACH height above the target; keep the left arm stationary. The hand will descend vertically next and may occlude the central target region. Move the right camera to see identifiable target surfaces BEFORE closing. Prefer a low oblique view retaining distinctive corners, holes, texture or asymmetric protrusions (use clean reference RGB to determine azimuth), often around +/-50 to 80 degrees, rather than repeating the blocked +X view. Aim at focus_xyz (lift midpoint); actual target is 8 cm below it. Use 0.35-0.42 m standoff. Independent feature registration must succeed; no object pose is provided.'
                elif phase_name=='recover_registration':
                    observation.update(phase='inspect_grasp',physical_phase='recover_registration',
                        focus_is_unverified_motion_prior=True,
                        registration_failure=visual_state.get('measured_depth_registration'),
                        goal='The left arm and CLOSED fingers are frozen after loss of held-object registration. Choose only a right-camera observation exposing overlapping edges or a second nonparallel face. Use current photos, not an assumed successful grasp. focus_xyz is an unverified aiming prior, not a pose certificate. Do not open, move or reorient the left arm. A fresh independently registered hold is required before lift can resume.')
                elif phase_name=='recover_preclosure':
                    observation.update(phase='inspect_grasp',physical_phase='recover_preclosure',
                        registration_failure=visual_state.get('measured_depth_registration'),
                        goal='The left arm is frozen at the actual contact height with OPEN fingers; no closure has occurred. The earlier approach-height camera check did not stay valid during descent. Move only the right camera, preserving overlap with the measured reference while exposing another nonparallel target face around the open fingers. Fresh independent registration and the closure visibility check must pass before closing. Do not issue another grasp or move the left arm.')
                try:watch=agent.act(observation,robot_observation_images(save_agent_images(top_camera,wrist_camera,frame_count,left_camera,
                    camera_names=args_cli.reconstruction_cameras),reference_records,phase=phase_name,
                    allowed_cameras=args_cli.reconstruction_cameras))
                except (AgentAPIError,BudgetExceeded) as exc:
                    abort_reason='api_budget_stopped' if isinstance(exc,BudgetExceeded) else ('policy_validation_exhausted' if type(exc).__name__=='PolicyValidationError' else getattr(exc,'stop_reason','api_decision_failed'));break
                try:
                    _,_,eye=orbit_pose(watch_focus,watch['azimuth_deg'],watch['elevation_deg'],watch['distance_m'])
                    solution,camera_route,check=plan_camera(camera_ik,dual_safety,joint_array(left,left_entity),joint_array(right,right_entity),eye,watch_focus,None)
                except ValueError as exc:
                    parking_failures+=1;parking_feedback={'reason':str(exc),'failed_request':watch}
                    if parking_failures>=3:abort_reason='observer_watch_parking_rejected';break
                    continue
                parked=solution['joints'];camera_route_index=0
                right_target=solution['hand_position'];right_goal_quat=solution['hand_quaternion']
                camera_joint_goal=torch.tensor(camera_route[0],device=sim.device,dtype=torch.float32).reshape(1,7)
                parking_chosen=True
                action_records.append({'step':frame_count,'phase':phase_name,**watch,'path_safety':check})
            left_target=left_now if phase_name in ('park_observer','recover_registration','recover_preclosure') else grasp_object_center+np.r_[active_grasp_offset_xy,.19]
            if camera_route_index<len(camera_route)-1 and np.max(np.abs(joint_array(right,right_entity)-camera_route[camera_route_index]))<.012:
                camera_route_index+=1
                camera_joint_goal=torch.tensor(camera_route[camera_route_index],device=sim.device,dtype=torch.float32).reshape(1,7)
            error=np.max(np.abs(joint_array(right,right_entity)-parked))
            parking_stable=parking_stable+1 if camera_route_index==len(camera_route)-1 and error<.018 else 0
            if parking_stable>=24:
                try:visual_state=perceive_checkpoint('held' if phase_name=='recover_registration' else 'pregrasp',initialize=phase_name=='park_observer')
                except Exception as exc:abort_reason='observer_watch_perception_'+type(exc).__name__;break
                if phase_name=='recover_registration':
                    registered=visual_state.get('registration_valid') is True
                    held=visual_state.get('held') is True
                    action_records.append({'step':frame_count,'tool':'held_registration_recovery_check',
                        'registration_valid':registered,'held':held,'agent_selected_view':watch,'GT_read':False})
                    if not (registered and held):
                        abort_reason='held_registration_recovery_unverified';break
                    phase_len=frame_count-phase_start
                    continue
                watch_record=next((r for r in visual_state['records'] if r['camera']=='wrist_right'),
                                  next(r for r in visual_state['records'] if r['camera']=='top'))
                preview=check_grasp_view(visual_state) if phase_name in ('inspect_grasp','recover_preclosure') and visual_state.get('registration_valid') is True else None
                top_parking_occluded = bool(strict_top_grasp and phase_name=='park_observer'
                    and not visual_state.get('tracking_valid',False))
                if top_parking_occluded:
                    # The right wrist has moved for the later held capture, so
                    # its image is deliberately not part of the top-only
                    # pre-contact grasp contract.  Preserve the last valid
                    # top depth reference while accepting this physical park.
                    action_records.append({'step':frame_count,'tool':'top_parking_occlusion',
                        'tracking_valid':False,'fallback':'last_top_rgbd_reference','GT_read':False})
                    visual_state = last_valid_visual_state or visual_state
                    parking_stable=24
                if (not top_parking_occluded and
                    (not visual_state['tracking_valid'] or not watch_record['target_visible'] or (phase_name in ('inspect_grasp','recover_preclosure') and (visual_state.get('registration_valid') is not True or not preview['accepted'])))):
                    parking_failures+=1;parking_chosen=False;parking_stable=0
                    parking_feedback={'reason':'The target/initial landmarks are not sufficiently visible for registration from this view. Choose a different side that exposes identifiable target regions in the clean reference; use observed corners, holes, texture or asymmetry rather than an assumed anatomical part.', 'feature_inliers':visual_state['feature_inliers'], 'failed_request':watch}
                    registration=visual_state.get('measured_depth_registration') or {}
                    parking_feedback.update(registration_failure=registration,
                        visible_map_support=visual_state.get('visibility_check'),
                        target_visible_in_current_camera=watch_record['target_visible'])
                    if registration.get('accepted') is False:
                        parking_feedback['reason']=(
                            'The target can be visible while its pose remains unverified. Measured depth rejected this view: '
                            +str(registration.get('reason'))+'. Retain overlap with the last registered reference; '
                            'choose a smaller angular bridge exposing another nonparallel face, rather than another large viewpoint jump. '
                            'A single visible plane cannot determine all six pose coordinates. Zero feature_inliers here is not proof the target is invisible.')
                    if preview and not preview['accepted']:parking_feedback.update(planned_grasp_visibility=preview,reason='Planned descent/closure occludes currently registered landmarks. Change view for contact height while retaining overlap with current clean references.')
                    failure_kind=('observer_watch_target_invisible' if not watch_record['target_visible'] else
                        'observer_watch_pose_unverified' if not visual_state['tracking_valid'] or visual_state.get('registration_valid') is not True else
                        'observer_watch_closure_occluded')
                    action_records.append({'step':frame_count,'tool':'observer_watch_failure',
                        'reason':failure_kind,'registration_reason':registration.get('reason'),
                        'target_visible':watch_record['target_visible'],'attempt':parking_failures})
                    if parking_failures>=3:abort_reason=failure_kind;break
                    phase_len+=1800;continue
                if phase_name in ('park_observer','recover_preclosure'):
                    # Observer parking is a reconstruction operation. Its
                    # reference stays in that map, separate from grasp inputs.
                    if not top_parking_occluded:
                        reference_records.extend(visual_state['records'])
                    (out/'pregrasp.json').write_text(json.dumps(reference_records,indent=2));write_observations()
                else:
                    action_records.append({'step':frame_count,'tool':'closure_pose_registered','feature_inliers':visual_state['feature_inliers'],'method':visual_state['learned_tracking_method']})
                phase_len=frame_count-phase_start
        elif phase_name in ("recover_open", "retreat", "observe"):
            left_target = recovery_target
        elif phase_name == "approach":
            left_target = perceived_object_center + np.r_[active_grasp_offset_xy, 0.19]
        elif phase_name == "descend":
            left_target = perceived_object_center + np.r_[active_grasp_offset_xy, active_grasp_offset_z]
        elif phase_name == "close":
            if grasp_selected and not grasp_commanded:
                # Follow the latest RGB-D center during the open-gripper
                # settling window so small contact-induced object motion does
                # not turn the close command into a lateral shove.
                grasp_object_center = perceived_object_center.copy()
            if grasp_selected and not grasp_commanded and phase_alpha >= 0.45:
                prior_preclosure_state = visual_state
                try:visual_state=perceive_checkpoint('pregrasp')
                except Exception as exc:abort_reason='preclosure_perception_'+type(exc).__name__;break
                if insert_preclosure_recovery(phases,phase_idx,phase_len,visual_state,
                        preclosure_view_recoveries,enabled=not strict_top_grasp,
                        grasp_commanded=grasp_commanded):
                    # An approach-height prediction is not an actual contact-
                    # height observation. Keep the hand/open fingers frozen
                    # and give the Agent one bounded camera-recovery phase.
                    # Never close or mark the pose valid on a cached prior.
                    preclosure_view_recoveries+=1
                    phase_name,phase_len=phases[phase_idx];phase_start=frame_count
                    recovery_left_joints=left.data.joint_pos[:,left_entity.joint_ids].clone()
                    parking_chosen=False;parking_stable=0;parking_failures=0
                    parking_feedback={'reason':'Registration was lost after descent, before closing. Recover a measured observation at the actual contact height.',
                        'registration_failure':visual_state.get('measured_depth_registration')}
                    action_records.append({'step':frame_count,'tool':'request_agent_preclosure_recovery',
                        'left_joints_frozen':recovery_left_joints[0].detach().cpu().numpy().tolist(),
                        'fingers_remain_open':True,'maximum_recoveries':1,'GT_read':False})
                    continue
                if strict_top_grasp and not visual_state.get('tracking_valid',False):
                    # The descending left fingers can cover the target in the
                    # fixed top view.  Keep the last independently measured
                    # table pose for the bounded close command and record the
                    # occlusion; post-contact held verification still uses the
                    # declared top/right reconstruction streams.
                    action_records.append({'step':frame_count,'tool':'top_preclosure_occlusion',
                        'tracking_valid':False,'registration_valid':visual_state.get('registration_valid'),
                        'fallback':'last_top_rgbd_reference','GT_read':False})
                    visual_state = prior_preclosure_state
                elif not visual_state['tracking_valid']:
                    abort_reason='preclosure_pose_unverified';break
                if not strict_top_grasp and visual_state.get('registration_valid') is not True:
                    abort_reason='preclosure_registration_missing';break
                grasp_commanded = True
                hand_r=quat_to_matrix(left.data.body_quat_w[0,left_ee].detach().cpu().numpy())
                hand_p=left.data.body_pos_w[0,left_ee].detach().cpu().numpy()
                focus_offset_hand=hand_r.T@(camera_focus(visual_state)-hand_p)
                vision.call({"op":"lock","hand_pose":hand_pose().tolist()})
                action_records.append({"step": frame_count, "tool": "close_gripper", "arm": "left",
                                       "status": "physx_contact_attempt",
                                       "agent_calls": agent.calls})
            left_target = grasp_object_center + np.r_[active_grasp_offset_xy, active_grasp_offset_z]
        elif phase_name == "lift":
            if lift_registration_lost_at is not None and frame_count-lift_registration_lost_at>=192:
                if (use_harness or use_cap) and held_registration_recoveries<1:
                    held_registration_recoveries+=1
                    phases[phase_idx:phase_idx+1]=[('recover_registration',1200),('lift',260)]
                    phase_name,phase_len=phases[phase_idx];phase_start=frame_count
                    recovery_left_joints=left.data.joint_pos[:,left_entity.joint_ids].clone()
                    parking_chosen=False;parking_stable=0;parking_failures=0
                    parking_feedback={'reason':'Held pose could not be independently registered while the left arm was frozen.',
                        'depth_registration':visual_state.get('measured_depth_registration'),
                        'previous_observer':[{k:r[k] for k in ('azimuth_deg','elevation_deg','distance_m') if k in r}
                            for r in action_records if r.get('phase') in ('park_observer','inspect_grasp')]}
                    action_records.append({'step':frame_count,'tool':'request_agent_registration_recovery',
                        'left_joints_frozen':recovery_left_joints[0].detach().cpu().numpy().tolist(),
                        'fingers_remain_closed':True,'maximum_recoveries':1})
                    continue
                abort_reason='lift_registration_recovery_exhausted';break
            if visual_state.get('registration_valid') is not True:
                # A strict top-only grasp is allowed to begin its short lift
                # from a valid top RGB-D tracking packet.  The right wrist
                # reference is already captured after the grasp decision, but
                # the fingers can temporarily hide all independent features
                # at the table height.  Move only until the object clears the
                # hand; the spaced hold checks below still require an
                # independent registered observation before claiming success.
                if (strict_top_grasp and visual_state.get('tracking_valid')
                        and float(visual_state.get('lift_m', 0.0)) < .055
                        and any(r.get('camera') == 'wrist_right' for r in reference_records)):
                    if lift_registration_lost_at is None:
                        action_records.append({'step':frame_count,
                            'tool':'top_only_lift_bootstrap',
                            'reason':'Top RGB-D tracking is valid; held RGB registration is temporarily occluded at closure.',
                            'independent_hold_registration_required':True,
                            'GT_read':False})
                    lift_registration_lost_at=None;lift_frozen_target=None
                    left_target = grasp_object_center + np.r_[active_grasp_offset_xy, 0.25]
                elif lift_registration_lost_at is None:
                    lift_registration_lost_at=frame_count
                    lift_frozen_target=left.data.body_pos_w[0,left_ee].detach().cpu().numpy().copy()
                    action_records.append({'step':frame_count,'tool':'pause_lift',
                        'reason':'independent_RGB_registration_lost','grasp_outcome':'unverified'})
                    left_target=lift_frozen_target.copy()
                    phase_len+=1  # Recovery does not consume the verified lift interval.
                else:
                    left_target=lift_frozen_target.copy()
                    phase_len+=1
            else:
                if lift_registration_lost_at is not None:
                    action_records.append({'step':frame_count,'tool':'resume_lift',
                        'reason':'independent_RGB_registration_recovered'})
                lift_registration_lost_at=None;lift_frozen_target=None
                left_target = grasp_object_center + np.r_[active_grasp_offset_xy, 0.25]
        elif phase_name == "explore":
            left_r=quat_to_matrix(left.data.body_quat_w[0,left_ee].detach().cpu().numpy())
            if reference_hold_rotation is None:reference_hold_rotation=left_r.copy()
            if view_captured:detail_focus_offset_hand=None
            focus=left_now+left_r@(focus_offset_hand if detail_focus_offset_hand is None else detail_focus_offset_hand)
            if view_captured:
                next_id=active_view+1
                # Existing RGB can already constrain a material/shape edit.
                # Do not spend another pose decision and capture merely
                # because one bounded model update used its iteration budget.
                from policy.online_generation import next_evidence_action
                edit_count=sum(r.get('tool')=='edit_without_capture' and r.get('view_id')==active_view for r in action_records)
                dispatch=next_evidence_action(reconstruction_feedback,edit_count)
                if active_view>=0 and online is not None and dispatch in ('edit','stop'):
                    if dispatch=='stop':abort_reason='same_evidence_edit_budget_exhausted_or_review_failed';break
                    action_records.append({'step':frame_count,'tool':'edit_without_capture','view_id':active_view,
                        'reason':'Verifier requests an edit supported by existing observations; no camera action or extra photograph.'})
                    from runtime.observation_roles import reconstruction_records
                    try:reconstruction_feedback=online.update(reconstruction_records(reference_records+records),frame_count,args_cli.object)
                    except Exception as exc:
                        abort_reason='same_evidence_model_failed_'+type(exc).__name__;break
                    continue
                from policy.geometry_feedback import modeling_finished
                if next_id>=args_cli.explore_views or (active_view>=0 and modeling_finished(reconstruction_feedback)):
                    if use_harness and args_cli.view_policy=='agent' and not agent.finished:
                        try:agent.finalize(save_agent_images(top_camera,wrist_camera,frame_count,left_camera,camera_names=args_cli.reconstruction_cameras))
                        except (AgentAPIError,BudgetExceeded) as exc:
                            abort_reason='codex_final_review_'+type(exc).__name__;break
                    phase_len=frame_count-phase_start
                    continue
                if visual_state.get('registration_valid') is not True or visual_state.get('step')!=frame_count:
                    # Do not spend an API decision or score geometry at an
                    # unregistered or stale pose. Fresh local verification
                    # also binds current surface landmarks before first turn.
                    try:visual_state=perceive('held',allow_grounding=False)
                    except Exception as exc:abort_reason='view_planning_perception_'+type(exc).__name__;break
                    if visual_state.get('registration_valid') is not True:
                        abort_reason='view_planning_registration_missing';break
                from motion.reachable_views import reachable_views
                reuse_available=bool(use_cap and agent.reusable_code and agent.program_reuses<12 and camera_motion_feedback is None)
                if not args_cli.no_api and not reuse_available and args_cli.view_policy=='agent':
                    from runtime.request_budget import check_available
                    try:check_available(out,model=agent.config.model)
                    except BudgetExceeded:abort_reason='api_budget_stopped';break
                if args_cli.view_policy!='agent' or use_cap:
                    # Both classical selectors and CaP receive a causal partial
                    # surface. They never read the reference mesh/part labels.
                    import subprocess
                    with (out/'acquisition_surface.log').open('a') as surface_log:
                        surface_result=subprocess.run([
                            '/share/personal/xiangzishang/omnisugar/envs/viga/bin/python',
                            str(ROOT/'scripts/update_acquisition_surface.py'),'--run',str(out)],
                            stdout=surface_log,stderr=surface_log,timeout=600)
                    if surface_result.returncode:
                        abort_reason='acquisition_surface_update_failed';break
                from motion.view_evidence import history as acquired_view_history
                planning_state={'phase':'explore','step':frame_count,'left_joints':joint_array(left,left_entity).tolist(),
                    'right_joints':joint_array(right,right_entity).tolist(),'holding_tilt_deg':holding_tilt,'holding_yaw_deg':holding_yaw,
                    'focus_xyz':focus.tolist(),'focus_offset_hand':focus_offset_hand.tolist(),
                    'reference_hold_rotation':reference_hold_rotation.tolist()}
                view_options=reachable_views(out,state=planning_state,visual=visual_state)
                actual_views=acquired_view_history([r for r in reference_records+records if r['camera']=='wrist_right'])
                with (out/'view_planning.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step':frame_count,'view_id':next_id,'planning':view_options})+'\n')
                view_observation={"phase":"explore","view_id":next_id,"view_budget":args_cli.explore_views,
                    "object":args_cli.object,"camera_mount":"rigid","focus_xyz":focus.tolist(),
                    "right_hand_xyz":right_now.tolist(),
                    "left_hand_xyz":left_now.tolist(),"left_hand_quaternion_wxyz":left.data.body_quat_w[0,left_ee].detach().cpu().numpy().tolist(),
                    "holding_tilt_deg":holding_tilt,
                    "holding_yaw_deg":holding_yaw,"holding_yaw_supported":True,
                    "estimated_object_pose":visual_state['estimated_object_pose'],
                    "acquired_object_relative_views":actual_views,
                    "model_guided_reachable_views":view_options,
                    "left_reorientation_available":True,
                    "camera_position_world":wrist_camera.data.pos_w[0].detach().cpu().numpy().astype(float).tolist(),
                    "right_camera_focal_pixels":float(wrist_camera.data.intrinsic_matrices[0,0,0]),
                    "previous_views":[r for r in action_records if r.get('tool') in ('observe_object','reorient_and_observe')],
                    "reconstruction_feedback":reconstruction_feedback,
                    "motion_feedback":camera_motion_feedback,
                    "image_order":"current "+", ".join(args_cli.reconstruction_cameras)+", followed by references from these same cameras",
                    "goal":"Resolve missing geometry including the back. Turn the left contact-held object when the observer cannot see its back; keep both arms collision-free."}
                images=robot_observation_images(save_agent_images(top_camera,wrist_camera,frame_count,left_camera,
                    camera_names=args_cli.reconstruction_cameras),reference_records,
                    allowed_cameras=args_cli.reconstruction_cameras)
                if args_cli.view_policy!='agent':
                    from policy.acquisition_baselines import select_view
                    try:chosen=select_view(view_observation,args_cli.view_policy)
                    except AgentAPIError as exc:
                        abort_reason=getattr(exc,'stop_reason','baseline_selection_failed');break
                elif use_cap or use_direct or use_harness:
                    if use_harness:
                        # Physics is paused during this Codex turn. Re-query the
                        # same measured state after the agent reviews new geometry.
                        agent.view_planner=lambda target, s=planning_state, v=visual_state: reachable_views(
                            out,state=dict(s,repair_target_region=target),visual=v)
                    try:chosen=agent.act(view_observation,images)
                    except (AgentAPIError,BudgetExceeded) as exc:
                        abort_reason='api_budget_stopped' if isinstance(exc,BudgetExceeded) else ('policy_validation_exhausted' if type(exc).__name__=='PolicyValidationError' else getattr(exc,'stop_reason','api_decision_failed'));break
                else:
                    # Explicit no-API debug mode only; never reported as Astra.
                    chosen={'tool':'observe_object','azimuth_deg':-45+90*next_id/max(1,args_cli.explore_views-1),
                            'elevation_deg':30.,'distance_m':.30,'policy_source':'local_debug'}
                if use_harness and chosen['tool']=='finish_episode':
                    action_records.append({'step':frame_count,**chosen})
                    phase_len=frame_count-phase_start;continue
                active_view=next_id;view_started=frame_count;view_captured=False;view_stable_steps=0
                # Freeze the evidence before this physical action. Periodic
                # depth keyframes collected during it belong to the new batch,
                # even when formal capture shares their sensor timestamp.
                view_evidence_reference=list(reference_records+records)
                if chosen.get('detail_target'):
                    pose=np.asarray(visual_state['estimated_object_pose'])
                    focus=pose[:3,:3]@np.asarray(chosen['detail_target']['point_object_m'])+pose[:3,3]
                    detail_focus_offset_hand=left_r.T@(focus-left_now)
                registration_gate.begin(frame_count,visual_state.get('registration_valid',False),
                    [joint_array(left,left_entity),joint_array(right,right_entity)])
                return_path_checked=False
                make_view_waypoints(focus)
                action_records.append({'step':frame_count,'view_id':active_view,**chosen,'agent_calls':agent.calls,
                                       'trigger_model_round':online.round-1 if online else None})
                (out/'actions.json').write_text(json.dumps(action_records,indent=2))
                if chosen['tool']=='reorient_and_observe':
                    try:
                        k=wrist_camera.data.intrinsic_matrices[0].detach().cpu().numpy()
                        camera_model={'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                            'image_shape':tuple(wrist_camera.data.output['rgb'].shape[1:3])}
                        camera_model=registered_camera_model(camera_model,visual_state,
                            camera_ik.link_transforms(joint_array(left,left_entity),*dual_safety.roots[0])['panda_hand'],frame_count)
                        holding_plan,holding_final_position,holding_final_quat=plan_reorientation(camera_ik,dual_safety,
                            joint_array(left,left_entity),joint_array(right,right_entity),reference_hold_rotation,
                            holding_tilt,chosen['tilt_deg'],focus,focus_offset_hand,holding_yaw,chosen.get('holding_yaw_deg',holding_yaw),camera=camera_model)
                    except ValueError as exc:
                        if retry_camera_view('holding_path_rejected: '+str(exc)):continue
                        break
                    # Require a fresh feature registration before starting a turn.
                    try:visual_state=perceive('held',allow_grounding=False)
                    except Exception as exc:abort_reason='turn_registration_'+type(exc).__name__;break
                    registration_gate.begin(frame_count,visual_state.get('registration_valid',False),
                        [joint_array(left,left_entity),joint_array(right,right_entity)])
                    if registration_gate.mode=='failed':
                        if retry_camera_view('holding_registration_missing_acquire_overlap'):continue
                        break
                    verified_holding_angles=(holding_tilt,holding_yaw);return_path_checked=False
                    holding_index=0;holding_stable=0;holding_motion_active=True;holding_stage_started=frame_count
                    action_records.append({'step':frame_count,'tool':'holding_path_validated','stages':len(holding_plan),
                        'min_clearance_m':min(s['safety']['inter_arm_clearance_m'] for s in holding_plan),
                        'collision_model':str(dual_safety.source),'margin_m':dual_safety.margin})
            if holding_motion_active:
                stage=holding_plan[holding_index]
                current=np.array([joint_array(left,left_entity),joint_array(right,right_entity)])
                if registration_gate.expired(frame_count) or registration_gate.mode=='failed':
                    abort_reason='holding_registration_recovery_exhausted';break
                if registration_gate.mode=='returning' and not return_path_checked:
                    check=dual_safety.path(*current,*registration_gate.last_good,focus_offset_hand)
                    action_records.append({'step':frame_count,'tool':'registration_return_path','safety':check})
                    if not check['safe']:abort_reason='registration_return_path_unsafe';break
                    return_path_checked=True
                goal=registration_gate.goal([stage['left'],stage['right']])
                holding_joint_goal=torch.tensor(goal[0],device=sim.device,dtype=torch.float32).reshape(1,7)
                camera_joint_goal=torch.tensor(goal[1],device=sim.device,dtype=torch.float32).reshape(1,7)
                target_hand=right_now.copy()
                error=float(np.max(np.abs(current-goal)))
                holding_stable=holding_stable+1 if error<.018 else 0
                if registration_gate.mode=='returning' and holding_stable>=24:
                    registration_gate.returned(frame_count);holding_stable=0
                if registration_gate.mode=='recovered':
                    holding_motion_active=False;holding_tilt,holding_yaw=verified_holding_angles
                    if retry_camera_view('holding_registration_returned_acquire_overlapping_view'):continue
                    break
                if holding_stable>=24 and registration_gate.mode=='moving':
                    try:visual_state=perceive('held',allow_grounding=False)
                    except Exception as exc:abort_reason='turn_checkpoint_'+type(exc).__name__;break
                if holding_stable>=24 and registration_gate.mode=='moving':
                    registration_gate.checkpoint(current);return_path_checked=False
                    verified_holding_angles=(stage.get('holding_tilt_deg',holding_tilt),stage.get('holding_yaw_deg',holding_yaw))
                    action_records.append({'step':frame_count,'tool':'holding_waypoint_verified',
                        'waypoint_index':holding_index,'waypoint_count':len(holding_plan),
                        'stage_elapsed_steps':frame_count-holding_stage_started,
                        'registration_valid':True})
                    with (out/'holding_waypoints.jsonl').open('a') as stream:
                        stream.write(json.dumps(action_records[-1])+'\n')
                    holding_stage_started=frame_count
                    print(f'[holding] stage={stage["stage"]} {holding_index+1}/{len(holding_plan)} reached',flush=True)
                    holding_index+=1;holding_stable=0
                    if holding_index==len(holding_plan):
                        holding_motion_active=False;holding_tilt=chosen['tilt_deg'];holding_yaw=chosen.get('holding_yaw_deg',holding_yaw)
                        left_target=holding_final_position;left_grasp_quat=holding_final_quat
                        make_view_waypoints(focus);view_started=frame_count
                        action_records.append({'step':frame_count,'tool':'reorientation_finished','tilt_deg':holding_tilt,
                            'holding_yaw_deg':holding_yaw,
                            'left_hand_xyz':left_now.tolist(),'focus_xyz':focus.tolist(),'physical_contact_only':True})
                        (out/'actions.json').write_text(json.dumps(action_records,indent=2))
            else:
                current=np.array([joint_array(left,left_entity),joint_array(right,right_entity)])
                if registration_gate.expired(frame_count) or registration_gate.mode=='failed':
                    abort_reason='observer_registration_recovery_exhausted';break
                if registration_gate.mode=='returning' and not return_path_checked:
                    check=dual_safety.path(*current,*registration_gate.last_good,focus_offset_hand)
                    action_records.append({'step':frame_count,'tool':'observer_registration_return_path','safety':check})
                    if not check['safe']:abort_reason='observer_registration_return_unsafe';break
                    return_path_checked=True
                if registration_gate.mode=='recovered':
                    # Returning restores a registered pose, not the failed
                    # outgoing path. Retrying that same path caused a verified
                    # cube grasp to cycle out/back until registration expired.
                    # Give Codex the measured failure and request a new view,
                    # just as the holding-turn recovery branch does above.
                    if retry_camera_view('observer_registration_returned_acquire_overlapping_view'):continue
                    break
                if registration_gate.mode!='moving':
                    goal=registration_gate.goal(current)
                    holding_joint_goal=torch.tensor(goal[0],device=sim.device,dtype=torch.float32).reshape(1,7)
                    camera_joint_goal=torch.tensor(goal[1],device=sim.device,dtype=torch.float32).reshape(1,7)
                    if registration_gate.return_settled(current):
                        registration_gate.returned(frame_count)
                else:
                    try:
                        target_hand,right_goal_quat,goal_eye=orbit_pose(focus,*view_waypoints[waypoint_index])
                    except ValueError as exc:
                        if retry_camera_view('optical_workspace_request_rejected: '+str(exc)):continue
                        break
                    if solved_waypoint!=waypoint_index:
                        try:
                            # Turning ends between periodic camera ticks. The
                            # candidate was checked with registered landmarks;
                            # silently reverting to virtual probes here rejects
                            # that same path at its actual execution boundary.
                            if visual_state.get('step')!=frame_count:
                                visual_state=perceive('held',allow_grounding=False)
                            if visual_state.get('registration_valid') is not True:
                                # perceive() updates RegistrationMotionGate;
                                # its paused/recovery branch owns the next step.
                                continue
                            k=wrist_camera.data.intrinsic_matrices[0].detach().cpu().numpy()
                            camera_model={'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
                                'image_shape':tuple(wrist_camera.data.output['rgb'].shape[1:3])}
                            camera_model=registered_camera_model(camera_model,visual_state,
                                camera_ik.link_transforms(joint_array(left,left_entity),*dual_safety.roots[0])['panda_hand'],frame_count)
                            solution,camera_route,path_report=plan_camera(camera_ik,dual_safety,
                                joint_array(left,left_entity),joint_array(right,right_entity),goal_eye,focus,
                                focus_offset_hand if detail_focus_offset_hand is None else detail_focus_offset_hand,camera=camera_model)
                            camera_route_index=0
                        except ValueError as exc:
                            if retry_camera_view(str(exc)):continue
                            break
                        camera_joint_goal=torch.tensor(camera_route[0],device=sim.device,dtype=torch.float32).reshape(1,7)
                        solved_hand=solution['hand_position'];solved_quat=solution['hand_quaternion']
                        solved_waypoint=waypoint_index
                        action_records.append({'step':frame_count,'tool':'solve_camera_ik','view_id':active_view,
                            'waypoint':waypoint_index,'free_optical_roll':True,'path_safety':path_report,
                            **{k:solution[k] for k in ('position_error_m','axis_error_deg','max_joint_change_rad')}})
                    if camera_route_index<len(camera_route)-1 and np.max(np.abs(joint_array(right,right_entity)-camera_route[camera_route_index]))<.012:
                        if visual_state.get('registration_valid') is True:registration_gate.checkpoint(current)
                        camera_route_index+=1
                    # A registration pause temporarily replaces this command
                    # with measured frozen joints. On a verified resume, restore
                    # the current checked waypoint even if its index did not
                    # advance; otherwise the observer remains frozen forever.
                    camera_joint_goal=torch.tensor(camera_route[camera_route_index],device=sim.device,dtype=torch.float32).reshape(1,7)
                    target_hand=solved_hand;right_goal_quat=solved_quat
                    right_target=target_hand
            from motion.holding_motion import observation_motion_expired
            if observation_motion_expired(frame_count,view_started,holding_stage_started,
                                          holding_motion_active,args_cli.max_view_steps):
                if holding_motion_active:
                    abort_reason='holding_motion_timeout';break
                if retry_camera_view('camera_pose_not_reached'):continue
                break
        elif phase_name == "finish":
            pass  # Keep the object held; do not drop it from the capture height.

        # Differential IK in each robot root frame.
        def apply_ik(robot: Articulation, entity: SceneEntityCfg, jac_idx: int, controller: DifferentialIKController, target_pos: np.ndarray, target_quat: np.ndarray):
            nonlocal left_joint_command, right_joint_command
            robot.update(sim_dt)
            root_pos = robot.data.root_pos_w
            root_quat = robot.data.root_quat_w
            target_quat_t = torch.tensor(target_quat, device=sim.device, dtype=torch.float32).reshape(1, 4)
            jac = robot.root_physx_view.get_jacobians()[:, jac_idx, :, entity.joint_ids]
            # PhysX Jacobians are in world axes; the IK error below is in root
            # axes. The right Franka is yawed 180 degrees, so rotate both blocks.
            root_rotation = torch.tensor(quat_to_matrix(root_quat[0].detach().cpu().numpy()),
                                         device=sim.device, dtype=jac.dtype)
            jac = jac.clone()
            jac[:, :3, :] = root_rotation.T @ jac[:, :3, :]
            jac[:, 3:, :] = root_rotation.T @ jac[:, 3:, :]
            ee_pose_w = robot.data.body_pose_w[:, entity.body_ids[0]]
            ee_pos_b, ee_quat_b = subtract_frame_transforms(root_pos, root_quat, ee_pose_w[:, :3], ee_pose_w[:, 3:7])
            target_pos_safe = np.asarray(target_pos, dtype=np.float64).copy()
            target_pos_t = torch.tensor(target_pos_safe, device=sim.device, dtype=torch.float32).reshape(1, 3)
            cmd_pos, cmd_quat = subtract_frame_transforms(root_pos, root_quat, target_pos_t, target_quat_t)
            controller.set_command(torch.cat((cmd_pos, cmd_quat), dim=-1))
            joint_pos = robot.data.joint_pos[:, entity.joint_ids]
            desired = controller.compute(ee_pos_b, ee_quat_b, jac, joint_pos)
            # Safety gate: finite, bounded joint targets and a small per-step
            # delta prevent abrupt motions.  Keep the command persistent so
            # the high-PD actuator can track the slow trajectory.
            desired = torch.nan_to_num(desired, nan=0.0, posinf=0.0, neginf=0.0)
            # Scale the whole IK step instead of clamping each joint
            # independently.  Per-joint clipping can destroy the Jacobian
            # direction (e.g. the two joints that produce vertical motion can
            # saturate equally and cancel), leaving the hand hovering above the
            # object even though the Cartesian target is below it.
            previous_command = left_joint_command if robot is left else right_joint_command
            # Slew the absolute IK target. Integrating the error from measured
            # joints accumulates windup while the gripper is in contact.
            delta = desired - previous_command
            scale = torch.clamp(args_cli.max_joint_step / torch.amax(torch.abs(delta), dim=1, keepdim=True), max=1.0)
            step_delta = delta * scale
            if robot is left:
                left_joint_command = left_joint_command + step_delta
                desired = left_joint_command
            else:
                right_joint_command = right_joint_command + step_delta
                desired = right_joint_command
            limits = robot.data.soft_joint_pos_limits[:, entity.joint_ids]
            desired = torch.minimum(torch.maximum(desired, limits[..., 0]), limits[..., 1])
            if robot is left:
                left_joint_command = desired
            else:
                right_joint_command = desired
            robot.set_joint_position_target(desired, joint_ids=entity.joint_ids)
            return robot.data.body_pos_w[0, entity.body_ids[0]].detach().cpu().numpy()

        # Enforce the selected grasp/observation orientation through pose IK.
        if holding_motion_active and registration_gate.mode=='paused':
            # Cancel the previous slew target immediately; merely changing the
            # next waypoint can leave a stale command driving the blind turn.
            holding_joint_goal=torch.tensor(registration_gate.frozen[0],device=sim.device,dtype=torch.float32).reshape(1,7)
            camera_joint_goal=torch.tensor(registration_gate.frozen[1],device=sim.device,dtype=torch.float32).reshape(1,7)
            left_joint_command=holding_joint_goal.clone();right_joint_command=camera_joint_goal.clone()
        left_quat_cmd = left_quat_np if phase_name=="home" else left_grasp_quat
        right_quat_cmd = right_goal_quat
        if phase_name in ('recover_registration','recover_preclosure'):
            left_joint_command=recovery_left_joints.clone()
            left.set_joint_position_target(left_joint_command,joint_ids=left_entity.joint_ids)
            left_actual=left_now
        elif phase_name in ('explore','finish') and holding_joint_goal is not None:
            delta=holding_joint_goal-left_joint_command
            scale=torch.clamp(args_cli.max_joint_step/torch.clamp(torch.amax(torch.abs(delta),dim=1,keepdim=True),min=1e-8),max=1.)
            left_joint_command=left_joint_command+delta*scale
            left.set_joint_position_target(left_joint_command,joint_ids=left_entity.joint_ids)
            left_actual=left_now
        else:left_actual = apply_ik(left, left_entity, left_jac, left_ik, left_target, left_quat_cmd)
        if phase_name in ('explore','bootstrap','park_observer','inspect_grasp','recover_registration','recover_preclosure') and camera_joint_goal is not None:
            delta=camera_joint_goal-right_joint_command
            scale=torch.clamp(args_cli.max_joint_step/torch.amax(torch.abs(delta),dim=1,keepdim=True),max=1.)
            right_joint_command=right_joint_command+delta*scale
            right.set_joint_position_target(right_joint_command,joint_ids=right_entity.joint_ids)
            right_actual=right.data.body_pos_w[0,right_ee].detach().cpu().numpy()
        else:
            right_actual = apply_ik(right, right_entity, right_jac, right_ik, right_target, right_quat_cmd)
        # Fingers: open until grasp, close while holding, open on release.
        fingers_open = fingers_open_in_phase(phase_name, grasp_commanded)
        left_finger = torch.tensor([[0.04 if fingers_open else 0.0, 0.04 if fingers_open else 0.0]], device=sim.device)
        right_finger = torch.tensor([[0.04, 0.04]], device=sim.device)
        left.set_joint_position_target(left_finger, joint_ids=left_finger_ids)
        right.set_joint_position_target(right_finger, joint_ids=right_finger_ids)

        # Physically fixed top camera with a wide table-centered view.
        top_camera.set_world_poses_from_view(
            torch.tensor([[0.0, -0.02, 2.20]], device=sim.device),
            torch.tensor([[0.0, 0.0, 0.90]], device=sim.device),
        )
        # Wrist camera is a USD child of panda_hand with a fixed ROS transform.
        # Its pose is never set independently of the physical articulation.

        # Check both measured and next commanded full-arm configurations before
        # every physics step. Path sampling already checked future waypoints.
        focus_guard=focus_offset_hand if phase_name in ('explore','finish') else None
        clearance_report=dual_safety.check(joint_array(left,left_entity),joint_array(right,right_entity),focus_guard)
        command_clearance=dual_safety.check(left_joint_command[0].detach().cpu().numpy(),right_joint_command[0].detach().cpu().numpy(),focus_guard)
        if min(clearance_report['inter_arm_clearance_m'],command_clearance['inter_arm_clearance_m'])<.015:
            abort_reason='dual_arm_clearance_violation';break
        if min(clearance_report['self_clearance_m'],command_clearance['self_clearance_m'])<0:
            abort_reason='robot_self_clearance_violation';break
        if phase_name in ('explore','finish') and min(clearance_report['table_clearance_m'],command_clearance['table_clearance_m'])<.003:
            abort_reason='table_clearance_violation';break
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)
        # Camera pose/output buffers are sensor-owned; update explicitly after
        # changing the view so the saved extrinsics match the rendered frame.
        frame_count += 1
        cameras_updated = (frame_count % sensor_step == 0)
        if cameras_updated:
            top_camera.update(sim_dt*sensor_step);wrist_camera.update(sim_dt*sensor_step);left_camera.update(sim_dt*sensor_step)
        if cameras_updated and vision is not None:
            if phase_name=='home' and frame_count>=80 and not perception_valid:
                try:
                    grasp_state=perceive('pregrasp',ground=True,
                        initialize=args_cli.sensor_mode!='rgb',purpose='manipulation')
                    if grasp_state.get('records'):
                        reference_records.extend(grasp_state['records'])
                    visual_state=perceive('pregrasp',ground=True,
                        initialize=args_cli.sensor_mode!='rgb',purpose='reconstruction')
                except Exception as exc:
                    import traceback
                    (out/'perception_failure.txt').write_text(traceback.format_exc())
                    abort_reason='RGB_grounding_'+type(exc).__name__;break
                perceived_object_center=np.array(visual_state['surface_center_xyz']);perception_valid=True
                if visual_state.get('initialized'):
                    reference_records.extend(visual_state.get('records', []))
                    (out/'pregrasp.json').write_text(json.dumps(reference_records,indent=2))
                    write_observations()
                    evaluation.initialize(np.array(visual_state['estimated_object_pose']))
                    action_records.append({'step':frame_count,'tool':'initialize_reconstruction_reference',
                        'cameras':list(args_cli.reconstruction_cameras),'isolated_perception_map':True,
                        'GT_read':False})
            periodic_tracking_phase=phase_name in ('descend','close','lift','explore','observe','park_observer','inspect_grasp','recover_registration','recover_preclosure')
            # In the geometry backend, retain calibrated parallax frames while
            # the observer parks and the left arm has not approached the object.
            # Two isolated wrist endpoints are often inadequate for dense MVS.
            tracking_request={'due':False}
            if visual_state and visual_state.get('initialized') and periodic_tracking_phase:
                k=wrist_camera.data.intrinsic_matrices[0].detach().cpu().numpy()
                tracking_request=tracking_cadence.decision(frame_count,hand_pose() if grasp_commanded else None,
                    wrist_camera.data.pos_w[0].detach().cpu().numpy(),
                    quat_to_matrix(wrist_camera.data.quat_w_ros[0].detach().cpu().numpy()),
                    [k[0,0],k[1,1],k[0,2],k[1,2]],tuple(wrist_camera.data.output['rgb'].shape[1:3]))
            if (phase_name=='explore' and registration_gate.mode in ('paused','returning','verify')
                    and tracking_request.get('elapsed_steps',0)>=8):
                tracking_request.update(due=True,reason='registration_recovery_resample')
            if phase_name=='lift' and lift_registration_lost_at is not None and tracking_request.get('elapsed_steps',0)>=8:
                tracking_request.update(due=True,reason='lift_registration_recovery_resample')
            if tracking_request['due']:
                # Motion-triggered packets only run local RGB tracking. A lost
                # track must not silently turn a faster sampler into API retries.
                try:visual_state=perceive('held' if grasp_commanded else 'pregrasp',allow_grounding=False)
                except Exception as exc:abort_reason='visual_tracking_'+type(exc).__name__;break
                if depth_keyframes is not None:
                    selected_depth=depth_keyframes.select(visual_state.get('records',[]),root=out)
                    if selected_depth:
                        records.extend(selected_depth);write_observations()
                        with (out/'vision/reconstruction_keyframes.jsonl').open('a') as stream:
                            stream.write(json.dumps({'step':frame_count,'selected_cameras':[r['camera'] for r in selected_depth],
                                'total_tracking_keyframes':depth_keyframes.count,'API_calls':0})+'\n')
                with (out/'vision/tracking_cadence.jsonl').open('a') as log:
                    log.write(json.dumps({'step':frame_count,'phase':phase_name,**tracking_request,
                        'tracking_valid':visual_state['tracking_valid'],'allow_grounding':False})+'\n')
                estimated_lift=visual_state['lift_m']
                if grasp_commanded and visual_state['tracking_valid'] and visual_state.get('registration_valid',False):
                    hp=hand_pose();focus_offset_hand=hp[:3,:3].T@(camera_focus(visual_state)-hp[:3,3])
                if grasp_commanded and frame_count-last_hold_check_step>=48:
                    # Preserve the physical-time spacing of grasp verification;
                    # three faster tracking packets are not three hold checks.
                    last_hold_check_step=frame_count
                    held=visual_state['held']
                    grasp_success=attempts.observe_hold(held and visual_state.get('registration_valid',False))
                    lost_hold_steps=0 if held else lost_hold_steps+1
                    if phase_name=='explore' and lost_hold_steps>=3:abort_reason='visual_hold_lost';break
                elif not grasp_commanded and visual_state['tracking_valid']:
                    perceived_object_center=np.array(visual_state['surface_center_xyz']);perception_valid=True
        if cameras_updated and frame_count % max(1, args_cli.video_step) == 0:
            save_rollout_frame(frame_count, top_camera, wrist_camera,left_camera)
            evaluation.record(frame_count)
            safety_records.append({
                "step": frame_count,
                "phase": phase_name,
                "left_joint_speed_max": float(torch.max(torch.abs(left.data.joint_vel[0, left_entity.joint_ids])).item()),
                "right_joint_speed_max": float(torch.max(torch.abs(right.data.joint_vel[0, right_entity.joint_ids])).item()),
                "left_ee_xyz": left.data.body_pos_w[0, left_ee].detach().cpu().numpy().astype(float).tolist(),
                "left_hand_quat_wxyz": left.data.body_quat_w[0,left_ee].detach().cpu().numpy().astype(float).tolist(),
                "left_finger_opening_m": float(left.data.joint_pos[0,left_finger_ids].sum().item()),
                "right_ee_xyz": right.data.body_pos_w[0, right_ee].detach().cpu().numpy().astype(float).tolist(),
                "perceived_object_xyz": perceived_object_center.tolist(),
                "left_target_xyz": left_target.tolist(),
                "estimated_object_pose_source":visual_state.get("tracking_source") if visual_state else None,
                "grasp_success": grasp_success,
                "holding_tilt_deg":holding_tilt,"holding_motion_active":holding_motion_active,
                "holding_yaw_deg":holding_yaw,
                "dual_arm_clearance":clearance_report,
                "left_joints":joint_array(left,left_entity).tolist(),"right_joints":joint_array(right,right_entity).tolist(),
            })
            with (out/'safety.jsonl').open('a') as stream:
                stream.write(json.dumps(safety_records[-1])+'\n')

        if cameras_updated:
            actual_hand=right.data.body_pos_w[0,right_ee].detach().cpu().numpy().astype(float)
            actual_quat=right.data.body_quat_w[0,right_ee].detach().cpu().numpy().astype(float)
            predicted_eye,predicted_r=camera_from_hand(actual_hand,actual_quat)
            measured_eye=wrist_camera.data.pos_w[0].detach().cpu().numpy().astype(float)
            measured_r=quat_to_matrix(wrist_camera.data.quat_w_ros[0].detach().cpu().numpy().astype(float))
            mount_error=float(np.linalg.norm(measured_eye-predicted_eye))
            axis_error=float(np.degrees(np.arccos(np.clip(measured_r[:,2]@predicted_r[:,2],-1,1))))
            if phase_name=='explore':
                focus=left.data.body_pos_w[0,left_ee].detach().cpu().numpy()+quat_to_matrix(left.data.body_quat_w[0,left_ee].detach().cpu().numpy())@(focus_offset_hand if detail_focus_offset_hand is None else detail_focus_offset_hand)
                standoff=float(np.linalg.norm(measured_eye-focus));point_error=pointing_error_degrees(measured_eye,measured_r,focus)
                pose_error=float(np.linalg.norm(actual_hand-target_hand))
                camera_safety_records.append({'step':frame_count,'view_id':active_view,'mount_translation_error_m':mount_error,
                    'optical_axis_error_deg':axis_error,'standoff_m':standoff,'pointing_error_deg':point_error,
                    'hand_target_error_m':pose_error,'camera_position_world':measured_eye.tolist()})
                with (out/'camera_audit.jsonl').open('a') as stream:
                    stream.write(json.dumps(camera_safety_records[-1])+'\n')
                if mount_error>.005 or axis_error>2:
                    abort_reason='wrist_camera_calibration_inconsistent';break
                if standoff<.14:
                    abort_reason='wrist_camera_standoff_violation';break
                readiness=capture_readiness.update((active_view,waypoint_index),measured_eye,measured_r,
                    motion_finished=not holding_motion_active and solved_waypoint is not None and camera_route_index==len(camera_route)-1,
                    position_error=pose_error,pointing_error=point_error,
                    requested_eye=goal_eye if not holding_motion_active and solved_waypoint is not None else None,focus=focus)
                arrived=readiness['ready']
                if arrived and waypoint_index<len(view_waypoints)-1:
                    waypoint_index+=1;view_stable_steps=0
                elif arrived:
                    view_stable_steps+=sensor_step
                else:view_stable_steps=0
                if frame_count%120==0:print(f'[view] id={active_view} waypoint={waypoint_index+1}/{len(view_waypoints)} pos_error={pose_error:.3f} angle={point_error:.1f} standoff={standoff:.3f}',flush=True)
                if not view_captured and view_stable_steps>=args_cli.view_hold_steps:
                    try:visual_state=perceive_checkpoint('held')
                    except Exception as exc:abort_reason='capture_perception_'+type(exc).__name__;break
                    if not visual_state.get('registration_valid',False):
                        if retry_camera_view('visual_pose_not_verified'):continue
                        break
                    pair=visual_state['records']
                    for rec in pair:rec['view_id']=active_view
                    from runtime.result_paths import resolve_sensor_path
                    wrist_mask=np.load(resolve_sensor_path(next(r['mask_npy'] for r in pair if r['camera']=='wrist_right'),out))
                    from sensing.capture_mask import rejection_reason as capture_mask_rejection
                    mask_rejection=capture_mask_rejection(wrist_mask)
                    if mask_rejection is not None:
                        if retry_camera_view(mask_rejection):continue
                        break
                    from motion.view_evidence import describe as describe_view
                    actual_view=describe_view(measured_eye,np.array(visual_state['estimated_object_pose']),actual_views)
                    nearest=actual_view.get('nearest_acquired_direction_deg')
                    requested_back=chosen.get('predicted_view_evidence',{}).get('back_facing_cosine',-1)
                    from motion.view_evidence import acquisition_gain
                    from policy.online_reconstruction import pending_measurements
                    previous=view_evidence_reference
                    if depth_keyframes is not None and online is not None:
                        previous=online.modeled_records
                    new_evidence=pending_measurements(previous,reference_records+records,pair)
                    gain=acquisition_gain(out/'mesh.ply',previous,new_evidence,out,
                        geometry_accepted=bool(reconstruction_feedback and reconstruction_feedback.get('visible_geometry_acceptable') is True),
                        initial_back=requested_back>.25)
                    from motion.view_ranking import actual_view_is_useful
                    if not actual_view_is_useful(actual_view,requested_back,gain):
                        if retry_camera_view('actual_view_does_not_resolve_requested_region'):continue
                        break
                    with (out/'acquisition_gain.jsonl').open('a') as stream:
                        stream.write(json.dumps({'step':frame_count,'view_id':active_view,**gain})+'\n')
                    if gain['action'] in ('replan','relocalize'):
                        # Preserve valid evidence even if it failed this goal;
                        # subsequent planning must remember the failed view.
                        records.extend(pair);write_observations()
                        action_records.append({'step':frame_count,'tool':'capture_without_gain','view_id':active_view,'evidence_gain':gain})
                        if retry_camera_view('acquisition_'+gain['status']):
                            camera_motion_feedback['evidence_gain']=gain
                            continue
                        break
                    records.extend(pair);capture_index+=1;write_observations()
                    action_records.append({'step':frame_count,'tool':'capture_verified_view','view_id':active_view,
                        'standoff_m':standoff,'pointing_error_deg':point_error,'mount_translation_error_m':mount_error,
                        'capture_readiness':readiness,
                        'achieved_view_evidence':actual_view,'evidence_gain':gain,
                        'verification_scope':'Motion, registration and acquired fixed-model support checked; inconclusive shape cases remain explicit. Full missing-surface coverage is not implied.'})
                    if online is not None:
                        try:
                            from runtime.observation_roles import reconstruction_records
                            reconstruction_feedback=online.update(reconstruction_records(reference_records+records),frame_count,args_cli.object)
                        except Exception as exc:
                            abort_reason='online_model_failed_'+type(exc).__name__
                            print('[online] stopped safely: '+type(exc).__name__,flush=True)
                            break
                    view_captured=True
                    camera_motion_failures=0;camera_motion_feedback=None
                    print(f'[capture] view={active_view} accepted; model_rounds={online.round if online else 0}',flush=True)

    (out/'camera_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in camera_safety_records))

    schedule_completed = phase_idx >= len(phases) or (phase_idx == len(phases) - 1 and frame_count - phase_start >= phase_len)
    accepted_held_views=sum(r.get('tool')=='capture_verified_view' for r in action_records)
    from policy.geometry_feedback import modeling_finished
    model_reports_complete=modeling_finished(reconstruction_feedback)
    if abort_reason is None and not schedule_completed:
        abort_reason = "step_limit_or_simulator_stopped"
    if abort_reason is None and args_cli.task!='grasp' and accepted_held_views<args_cli.explore_views and not model_reports_complete and not (use_harness and agent.finished):
        abort_reason='exploration_budget_exhausted'
    all_records=reference_records+records
    (out / "observations.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n")
    from runtime.observation_roles import reconstruction_records
    (out / "reconstruction_observations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in reconstruction_records(all_records)) + "\n")
    (out / "safety.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in safety_records) + "\n")
    reconstruction_backend = 'VIGA_online' if online is not None else None
    if online is not None and os.getenv('RGBD_NUMERIC_ONLY')=='1':reconstruction_backend='measured_RGBD_online'
    (out / "actions.json").write_text(json.dumps(action_records, ensure_ascii=False, indent=2))
    meta = {"framework": ("Codex_CLI_task_harness" if use_harness else "Code as Policies official LMP/LMPFGen" if use_cap else
                           "direct_agent_cartesian_planner" if use_direct else "legacy_candidate_selector"),
            "model":agent.config.model,"reasoning_effort":agent.config.reasoning_effort,
            "pregrasp_reference_count": len(reference_records),
            "reconstruction_record_count": len(reconstruction_records(all_records)),
            "manipulation_only_record_count": len(all_records)-len(reconstruction_records(all_records)),
            "episode_status": "failed" if abort_reason else "completed",
            "failure_reason": abort_reason, "grasp_attempts": attempts.history,
            "max_grasp_attempts": args_cli.max_grasp_attempts,
            "object": args_cli.object, "object_scale": args_cli.object_scale,
            "asset":custom_asset,"task":args_cli.task,
            "initial_condition":{"offset_xy_m":args_cli.initial_offset_xy,"yaw_deg":args_cli.initial_yaw_deg,
                                 "scope":"Simulator placement condition; not used as perception or planning input"},
            "sensor_mode":args_cli.sensor_mode,"perception_backend":"selected_VLM_RGB_grounding_SAM2_SIFT_LightGlue_stereo_PnP_validated_kinematic_prior",
            "camera_focal_lengths_mm":{"top":args_cli.top_camera_focal_mm,"wrist_left":args_cli.left_camera_focal_mm,"wrist_right":args_cli.right_camera_focal_mm},
            "camera_resolution_pixels":{"width":args_cli.camera_width,"height":args_cli.camera_height},
            "renderer_antialiasing":args_cli.antialiasing,
            "oracle_object_pose_in_observations":False,"simulator_semantic_masks":False,
            "grasp_evaluation": "lift >55 mm with independent sensor registration (RGB or explicitly enabled RGB-D) and measured gripper opening across spaced hold checks; simulator trajectory is offline evaluation only",
            "frames": frame_count, "captures": len({(r['step'], r.get('phase')) for r in reference_records + records if not r.get('selection_source')}),
            "capture_count_definition": "all_formal_groups", "legacy_capture_counter": capture_index,
            "registered_tracking_keyframes":sum(bool(r.get('selection_source')) for r in records),
            "held_views_accepted":accepted_held_views,
            "exploration_view_budget_fulfilled":accepted_held_views>=args_cli.explore_views,
            "exploration_step_budget":exploration_step_budget,
            "capture_camera": args_cli.capture_camera, "explore_views": args_cli.explore_views,
            "reconstruction_cameras": list(args_cli.reconstruction_cameras),
            "grasp_cameras": list(args_cli.grasp_cameras),
            "grasp_sensor_contract": camera_contract(args_cli.grasp_cameras,args_cli.reconstruction_cameras),
            "strict_top_grasp_path": strict_top_grasp,
            "perception_maps_isolated": True,
            "reconstruction_reference_cameras":sorted({r['camera'] for r in reconstruction_records(reference_records)}),
            "camera_roles":camera_usage(args_cli.grasp_cameras,args_cli.reconstruction_cameras),
            "grasp_policy_claim": ("Direct Agent proposes Cartesian approach/contact; workspace, IK, collision, descent and registration remain deterministic."
                                   if use_direct else
                                   "The manipulation camera may be used for localization and grasp execution; it is excluded from reconstruction unless explicitly listed."),
            "view_hold_steps": args_cli.view_hold_steps, "reorient_object": args_cli.reorient_object,
            "reconstruction_backend": reconstruction_backend, "agent_calls": agent.calls,
            "agent_api_successes": agent.successes, "agent_api_failures": agent.failures,
            "agent_fallbacks": agent.fallbacks, "agent_last_error": agent.last_error,
            "agent_rgb_inputs": True, "wrist_camera_mount": "rigid_panda_hand_optical_Z_parallel_to_gripper_Z",
            "reconstruction_mode":args_cli.reconstruction_mode, "online_model_rounds":online.round if online else 0,
            "model_complete":reconstruction_feedback.get("complete",False) if reconstruction_feedback else False,
            "artifact_ready":model_reports_complete,
            "inferred_regions":(reconstruction_feedback or {}).get("completion_assessment",{}).get("inferred_regions",[]),
            "perception_valid": perception_valid,
            "oracle_attachment": bool(args_cli.oracle_attachment), "grasp_success": grasp_success,
            "sim_dt": sim_dt, "max_joint_step_rad": args_cli.max_joint_step,
            "physics_device":"cpu","render_device":"GPU","physics_fabric":False,
            "holding_control":"CaP reorient_and_observe; coupled calibrated small turns; independent registration gates each stage; contact only",
            "registration_motion_gate":{"enabled":True,"last_state":registration_gate.mode,
                "recovery":"Freeze measured joints, local RGB resampling, one collision-checked return to last registered stage, fresh registration before replanning; bounded stop on failure"},
            "holding_tilt_deg":holding_tilt,
            "holding_yaw_deg":holding_yaw,
            "dual_arm_safety":{"model":str(dual_safety.source),"planned_clearance_m":.025,
                "runtime_stop_clearance_m":.015,"path_joint_sample_rad":.02,
                "self_planning_clearance_m":.015,"self_runtime_stop_clearance_m":0.,
                "minimum_measured_clearance_m":min((r['dual_arm_clearance']['inter_arm_clearance_m'] for r in safety_records),default=None),
                "scope":"Official collision-sphere approximation plus fingers/camera/held-object; sampled paths and measured/commanded state each step; not a formal collision certificate"},
            "cartesian_gain": args_cli.cartesian_gain, "sensor_step": sensor_step,
            "pure_contact": bool(args_cli.pure_contact),
            "hold_tool_orientation": bool(args_cli.hold_tool_orientation),
            "contact_grasp_joint_created": False}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    if use_harness:
        meta.update(codex_harness=True,codex_model=agent.config.model,codex_asset_versions=agent.asset_rounds,
            codex_review=agent.last_review,full_asset_accepted=False,
            control_scope='Codex control code and modeling/inspection/edit tools; deterministic initialization/grasp execution phases',
            reconstruction_backend='Codex-selected measured RGB-D and Blender tools')
        (out/'metadata.json').write_text(json.dumps(meta,indent=2));agent.close();ACTIVE_HARNESS=None
    if abort_reason:
        (out / "failure.json").write_text(json.dumps({"reason": abort_reason,
            "further_reconstruction_stopped": True,"retained_online_rounds":online.round if online else 0}, indent=2))
    if (out/'mesh.ply').exists():
        import trimesh
        report=save_report(trimesh.load(out/'mesh.ply',force='mesh',process=False),out/'mesh.ply',out/'gt_mesh.ply',export_mesh=False)
        meta['metrics']=report
        (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    if vision:vision.close()
    if grasp_vision:grasp_vision.close()
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_assets.py"), "--run", str(out)], check=True)
    completion_code = 3 if abort_reason else 0
    print(f"[done] output={out} status={meta['episode_status']}", flush=True)
    # All local writers and the comparison subprocess have finished here.
    # Kit 5.1 teardown has repeatedly hung after [done] on this host. Bound
    # cleanup only after artifacts are saved; never abandon active work.
    import threading

    def shutdown_timeout():
        print("[shutdown] Artifacts saved; Kit cleanup exceeded 15 s. Exiting.", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(completion_code)

    watchdog = threading.Timer(15.0, shutdown_timeout)
    watchdog.daemon = True
    watchdog.start()
    simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
    # Keep the daemon watchdog armed through Python's own extension teardown.
    return completion_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Stop physics immediately, without selecting any local fallback action.
        from policy.code_policy import PolicyValidationError
        from runtime.request_budget import BudgetExceeded
        reason='api_budget_stopped' if isinstance(exc,BudgetExceeded) else 'policy_validation_exhausted' if isinstance(exc,PolicyValidationError) else 'api_decision_failed' if isinstance(exc,AgentAPIError) else 'simulation_runtime_failed'
        import traceback
        failure_path=OUT/'failure.json'
        failure=json.loads(failure_path.read_text()) if failure_path.exists() else {'reason':reason}
        failure.update(error_type=type(exc).__name__,exception_frames=[
            {'file':Path(frame.filename).name,'line':frame.lineno,'function':frame.name}
            for frame in traceback.extract_tb(exc.__traceback__)])
        # Keep a preceding grasp/tracking failure; export errors must not hide
        # the physical outcome. Stack locations omit exception text/locals.
        failure_path.write_text(json.dumps(failure,indent=2))
        if ACTIVE_HARNESS is not None:
            ACTIVE_HARNESS.close()
        print(f"[failed] {reason}: {type(exc).__name__}; simulation stopped.", flush=True)
        import threading
        threading.Timer(15.0, lambda: os._exit(2)).start()
        try:
            simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(2)
