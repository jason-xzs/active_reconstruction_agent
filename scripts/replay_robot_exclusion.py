"""Refilter saved foreground using synchronized robot FK and visual CAD only.

Old runs lacking per-frame FK use exact-step encoder audits plus the measured
hand pose to recover the robot base frame. Never interpolate missing stamps.
Poses, RGB, depth, actions and original masks remain unchanged. This isolates
mask exclusion; it is not a rerun of tracking or robot acquisition.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from reconstruction import load_observations
from geometry.robot_visibility import GripperVisibility
from motion.franka_camera_ik import FrankaCameraIK
from sensing.vision_geometry import unproject


def restore_arm_states(record,audit,ik):
    if all('arm_link_poses_world' in s for s in record['robot_grippers']):return True
    if audit is None or audit['step']!=record['step']:return False
    for state in record['robot_grippers']:
        joints=audit[state['arm']]
        poses=ik.link_transforms(joints,[0,0,0],[1,0,0,0])
        world_from_base=np.array(state['hand_pose_world'])@np.linalg.inv(poses['panda_hand'])
        state.update(arm_joints_rad=joints,arm_state_source='exact_step_joint_audit_and_measured_hand_FK',
            arm_link_poses_world={name:(world_from_base@pose).tolist() for name,pose in poses.items()
                if name in {'panda_link'+str(i) for i in range(8)}})
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False);(out/'masks').mkdir()
    records=load_observations(source/'observations.jsonl')
    audits={r['step']:r for r in json.loads((source/'robot_audit.json').read_text())};ik=FrankaCameraIK();rows=[]
    for i,record in enumerate(records):
        before=np.load(record['mask_npy']).astype(bool);mask=before.copy()
        available=restore_arm_states(record,audits.get(record['step']),ik)
        provenance=None
        if available and mask.any():
            points=unproject(record,np.load(record['depth_npy']),mask)
            gate=GripperVisibility(record)
            mask[np.where(mask)]=gate.unoccluded(record['camera_pos_xyz'],points);provenance=gate.report()
        destination=out/'masks'/f'{i:04d}.npy';np.save(destination,mask)
        rows.append(dict(step=record['step'],full_arm_state_available=available,
            before_pixels=int(before.sum()),after_pixels=int(mask.sum()),removed_pixels=int((before&~mask).sum()),
            original_mask=record['mask_npy'],original_mask_sha256=hashlib.sha256(Path(record['mask_npy']).read_bytes()).hexdigest(),
            output_mask_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),robot_exclusion=provenance))
        record.update(mask_npy=str(destination),robot_exclusion_replay=True,
            mask_source='Original measured foreground minus synchronized full robot visual CAD; unchanged when exact-step FK unavailable')
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (out/'mask_audit.json').write_text(json.dumps(dict(source=str(source),rows=rows,GT_read=False,API_calls=0,
        poses_reestimated=False,new_robot_episode=False),indent=2))
    # Reference metadata is copied only after masks are frozen, for evaluation.
    meta=json.loads((source/'metadata.json').read_text());meta.update(source_robot_run=str(source),new_robot_episode=False,
        robot_reexecuted=False,robot_exclusion_replay=True,replay_API_calls=0,poses_reestimated=False)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));shutil.copy2(source/'robot_audit.json',out/'robot_audit.json')
    (out/'evaluation').mkdir();shutil.copy2(source/'evaluation/reference_frame.json',out/'evaluation/reference_frame.json')
    print(json.dumps(dict(records=len(records),with_arm_state=sum(r['full_arm_state_available'] for r in rows),
        removed_pixels=sum(r['removed_pixels'] for r in rows),API_calls=0,GT_read=False)),flush=True)


if __name__=='__main__':main()
