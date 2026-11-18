"""Replay a frozen sole-sensor trajectory to diagnose registration changes.

Only recorded RGB-D and synchronized robot state enter the tracker. This does
not validate motions a new policy would have requested after a different result.
"""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.single_rgbd import SingleRGBDTracker


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--integration-strides',type=int,nargs='+',default=[4,1])
    a=p.parse_args();source=a.source/'tracking_observations.jsonl'
    rows=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if len({r['camera'] for r in rows})!=1:raise ValueError('Expected exactly one sensor')
    trials=[]
    for stride in a.integration_strides:
        if stride<1:raise ValueError('Stride must be positive')
        tracker=SingleRGBDTracker();reports=[]
        for row in rows:
            hand=np.asarray(next(s for s in row['robot_grippers'] if s['arm']=='left')['hand_pose_world'])
            held=row['phase']=='held'
            if held and tracker.hand_object is None:raise ValueError('Missing recorded closure/hand lock')
            result,_=tracker.observe(row,np.asarray(Image.open(row['rgb']).convert('RGB')),
                np.load(row['depth_npy'],allow_pickle=False),hand,held=held)
            tracker.tracker.integration_stride=stride
            reports.append(dict(step=row['step'],phase=row['robot_action_phase'],**result))
            # The original controller locks the hand relationship immediately
            # after closure, before a possible physical visibility probe.
            if row['robot_action_phase']=='close':tracker.lock(hand)
        trials.append(dict(integration_stride=stride,reports=reports))
    report=dict(source=str(a.source),source_records_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        trials=trials,GT_read=False,API_calls=0,new_robot_episode=False,
        scope='Same frozen sensor/robot trajectory; preserves closure hand-lock timing. No new control execution or complete-task claim.')
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps([dict(stride=t['integration_stride'],results=[(r['phase'],r['accepted']) for r in t['reports']]) for t in trials]))


if __name__=='__main__':main()
