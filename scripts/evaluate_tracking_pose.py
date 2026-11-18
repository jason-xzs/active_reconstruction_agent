"""Post-episode pose audit against isolated simulator reference recordings.

Use only exact matching physics steps; do not interpolate or align future
trajectory poses. The common frame is frozen at initialization by the recorder.
"""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform
from reconstruction import load_observations


def audit(run):
    run=Path(run)
    metadata=json.loads((run/'metadata.json').read_text())
    if metadata['episode_status'] not in ('failed','completed'):
        raise ValueError('Freeze acquisition before independent pose evaluation')
    observations=run/'observations.jsonl';rows=load_observations(observations)
    digest=hashlib.sha256(observations.read_bytes()).hexdigest()
    frame=np.asarray(json.loads((run/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
    references={r['step']:np.asarray(r['T_world_object']) for r in
        (json.loads(s) for s in (run/'evaluation/object_trajectory.jsonl').read_text().splitlines())}
    values=[]
    for row in rows:
        if row['step'] not in references or not row.get('object_pos_xyz'):continue
        estimated=transform(row['object_pos_xyz'],row['object_quat_wxyz'])
        reference=references[row['step']]@np.linalg.inv(frame)
        relative=np.linalg.inv(reference)@estimated
        values.append(dict(step=row['step'],camera=row['camera'],
            origin_translation_mm=float(np.linalg.norm(relative[:3,3])*1000),
            orientation_deg=float(np.degrees(Rotation.from_matrix(relative[:3,:3]).magnitude()))))
    if not values:raise ValueError('No exactly synchronized retained pose/reference pairs')
    summary={}
    for key in ('origin_translation_mm','orientation_deg'):
        x=np.array([r[key] for r in values])
        summary[key]=dict(mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(x.max()))
    return dict(source=str(run.resolve()),observations_sha256=digest,
        retained_records=len(rows),exact_step_pairs=len(values),unique_steps=len({r['step'] for r in values}),
        unmatched_records=len(rows)-len(values),summary=summary,per_record=values,
        GT_evaluation_only=True,online_feedback_allowed=False,API_calls=0,
        scope='Relative tracking in the initialization-frozen metric frame; not an absolute extrinsic-calibration certificate. Exact steps only, no future ICP/alignment/interpolation. Correlated frames are not independent task repetitions.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve previous pose evaluations')
    report=audit(a.run);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']))
