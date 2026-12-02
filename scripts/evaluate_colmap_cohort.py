"""Offline evaluation of terminal native COLMAP predictions in their camera gauge."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from sensing.vision_geometry import transform
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment
from run_development_cohort import wait_status,save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();cohort=json.loads((root/'cohort.json').read_text());results=[]
    for item in cohort['objects']:
        case=root/item['id'];out=case/'colmap';state=wait_status(case/'colmap_status.json',root/'colmap_batch.json')
        retry=case/'colmap_retry_execution/status.json'
        if retry.exists():
            state=wait_status(retry,root/'colmap_batch.json');out=case/'colmap_retry'
        result=dict(object=item['id'],status='no_frozen_output',fscore_missing_output_zero=True)
        result['prediction_directory']=str(out)
        if (out/'mesh.ply').exists():
            metadata=json.loads((out/'metadata.json').read_text())
            if metadata['episode_status'] not in ('completed','failed'):raise ValueError('Prediction still running')
            camera_index=metadata['evaluation_camera_reference_record_index']
            selection=json.loads((case/'source_selection.json').read_text());source=Path(selection['source'])
            records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
            record=records[selection['selected_record_indices'][camera_index]]
            matrix=np.linalg.inv(transform(record['object_pos_xyz'],record['object_quat_wxyz']))@transform(record['camera_pos_xyz'],record['camera_quat_wxyz'])
            prediction=trimesh.load(out/'mesh.ply',force='mesh',process=False);prediction.apply_transform(matrix)
            reference=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
            raw=metrics(prediction,reference,n=20000,closest_backend='open3d')
            alignment,stages=rigid_alignment(prediction,reference);prediction.apply_transform(alignment)
            aligned=metrics(prediction,reference,n=20000,closest_backend='open3d')
            result.update(status='evaluated',raw_camera_gauge=raw,rigid_aligned_shape=aligned,
                reference_used_only_after_prediction_frozen=True,scale_fit=False,alignment_stages=stages,
                mesh_sha256=hashlib.sha256((out/'mesh.ply').read_bytes()).hexdigest(),
                reference_sha256=hashlib.sha256((source/'gt_mesh.ply').read_bytes()).hexdigest(),
                evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            prediction.export(out/'offline_aligned.ply')
        else:result['failure']=state.get('failure',state.get('error'))
        save(out/'offline_evaluation.json',result);results.append(result)
        print(json.dumps(dict(object=item['id'],status=result['status'])),flush=True)
    save(root/'colmap_evaluation.json',dict(objects=results,total=len(results),
        evaluated=sum(r['status']=='evaluated' for r in results),model_requests=0,
        input_scope='Same 12 photos and shared observation-only masks; unknown extrinsics. Sensor depth sets metric scale/range, never supplies a geometry fallback.'))


if __name__=='__main__':main()
