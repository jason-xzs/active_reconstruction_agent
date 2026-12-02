"""Diagnose estimated relative camera errors using simulation truth offline only."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from sensing.vision_geometry import transform


def relative_error(first_estimate,second_estimate,first_true,second_true):
    estimate=np.linalg.inv(first_estimate)@second_estimate
    reference=np.linalg.inv(first_true)@second_true
    angle=Rotation.from_matrix(reference[:3,:3].T@estimate[:3,:3]).magnitude()*180/np.pi
    distance=np.linalg.norm(estimate[:3,3]-reference[:3,3])*1000
    return float(angle),float(distance)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--effective',type=Path,help='Completed runs with recorded continuations')
    p.add_argument('--output',type=Path)
    a=p.parse_args();root=a.root.resolve();rows=[]
    effective={r['object']:Path(r['run']) for r in json.loads(a.effective.read_text())['objects']} if a.effective else {}
    for item in json.loads((root/'cohort.json').read_text())['objects']:
        case=root/item['id'];prediction=effective.get(item['id'],case/'ours');metadata=json.loads((prediction/'metadata.json').read_text())
        if metadata['episode_status'] not in ('completed','incomplete','failed'):raise ValueError('Prediction not frozen')
        path=Path(metadata['selected_asset'])/'report.json';report=json.loads(path.read_text())
        selection=json.loads((case/'source_selection.json').read_text());source=Path(selection['source'])
        raw=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
        raw=[raw[i] for i in selection['selected_record_indices']]
        truth=[np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@
            transform(r['camera_pos_xyz'],r['camera_quat_wxyz']) for r in raw]
        estimates=np.asarray(report['T_reference_camera']);accepted=report['fused_view_ids'];pairs=[]
        if len(truth)!=len(estimates):raise ValueError('Camera identity mapping differs')
        for i,j in combinations(accepted,2):
            rotation,translation=relative_error(estimates[i],estimates[j],truth[i],truth[j])
            identity=relative_error(truth[i],truth[j],truth[i],truth[j])
            assert max(identity)<1e-8
            pairs.append(dict(views=[i,j],rotation_deg=rotation,translation_mm=translation))
        rows.append(dict(object=item['id'],run=str(prediction),accepted_views=len(accepted),accepted_pairs=len(pairs),
            rotation_deg_median=float(np.median([r['rotation_deg'] for r in pairs])) if pairs else None,
            rotation_deg_p95=float(np.quantile([r['rotation_deg'] for r in pairs],.95)) if pairs else None,
            translation_mm_median=float(np.median([r['translation_mm'] for r in pairs])) if pairs else None,
            translation_mm_p95=float(np.quantile([r['translation_mm'] for r in pairs],.95)) if pairs else None,
            pairs=pairs,estimated_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    result=dict(objects=rows,GT_used_only_after_prediction_frozen=True,online_feedback_allowed=False,
        model_calls=0,scale_fit=False,
        scope='All pairs of accepted camera estimates, compared in the first camera frame of each pair against simulator truth. No alignment or scale fit. Diagnostic only: these are not reconstruction-quality scores or an online acceptance threshold. Rotational symmetry can make some pose differences unobservable without worsening geometry; inspect appearance and part correspondence separately.')
    output=a.output or root/'pose_error_audit.json';output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k not in ('pairs','estimated_report_sha256')} for r in rows]))


if __name__=='__main__':main()
