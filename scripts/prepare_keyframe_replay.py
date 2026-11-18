"""Select already captured registered motion frames causally, without API or GT."""
from _bootstrap import ROOT
import argparse,json,shutil,hashlib
from pathlib import Path
import numpy as np
from sensing.reconstruction_keyframes import ReconstructionKeyframes


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--max-frames',type=int,default=32)
    p.add_argument('--angle-deg',type=float,default=7.5);a=p.parse_args()
    source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    raw=source/'tracking_observations.jsonl';selector=ReconstructionKeyframes(a.angle_deg,a.max_frames)
    rows=[json.loads(x) for x in raw.read_text().splitlines()];records=[];audit=[]
    for r in rows:
        keep,why=selector.consider(r,int(np.load(r['mask_npy']).sum()))
        audit.append(dict(step=r['step'],selected=keep,**why))
        if keep:records.append(dict(r,selected_for_offline_keyframe_replay=True))
    (out/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    # Evaluation metadata is copied only after selection is frozen. No geometry
    # or reference pose was opened when selecting the input frames above.
    meta=json.loads((source/'metadata.json').read_text())
    meta.update(source_robot_run=str(source),new_robot_episode=False,robot_reexecuted=False,
        acquisition_status=meta['episode_status'],accepted_observations=len(records),
        keyframe_replay=True,selection_GT_read=False,API_calls=0)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'evaluation').mkdir();shutil.copy2(source/'evaluation/reference_frame.json',out/'evaluation/reference_frame.json')
    shutil.copy2(source/'robot_audit.json',out/'robot_audit.json')
    report=dict(input_tracking_records=len(rows),selected=len(records),min_angle_deg=a.angle_deg,max_frames=a.max_frames,
        source_tracking_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),API_calls=0,GT_read_for_selection=False,
        selected_failed_frames=sum(not r['registration_valid'] for r in records),decisions=audit)
    (out/'selection.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='decisions'}))


if __name__=='__main__':main()
