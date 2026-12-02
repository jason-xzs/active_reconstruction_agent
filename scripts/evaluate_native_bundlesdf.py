"""Evaluate a frozen native BundleSDF export in the common rigid-only protocol."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from sensing.vision_geometry import transform
from evaluate_triangle_distance import metrics
from evaluate_uncalibrated_benchmark import rigid_alignment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('job','case','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--input-regime',choices=('sparse','dense'),default='sparse')
    a=p.parse_args();status=json.loads((a.job/'status.json').read_text())
    if status['state']=='running':raise ValueError('Native job still active')
    if not (a.job/'process_terminal.json').exists():raise ValueError('Missing native termination record')
    a.output.mkdir(exist_ok=False,parents=True);mesh_path=a.job/'output/textured_mesh.obj'
    dense=a.input_regime=='dense'
    row=dict(object=a.case.name,method='BundleSDF',variant='native_dense_input_v20' if dense else 'native_sparse_input_v11',source_asset=str(a.job.resolve()),
        model='LoFTR + native neural SDF',reasoning_effort='',generation_status=status['state'],
        adaptation='Upstream run_custom, compatibility patch recorded, millimetre-quantized depth, '+
            ('72-frame sequence, RGB-prompted SAM2 video masks and measured table-plane filtering; separate budget from the 12-photo table' if dense else 'sparse common photos'),
        surface_mm=None,precision_2mm=None,coverage_2mm=None,f2=None,coverage_5mm=None,
        raw_surface_mm=None,normal_consistency=None)
    if mesh_path.exists():
        selection=json.loads((a.case/'source_selection.json').read_text());source=Path(selection['source'])
        records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
        first=records[selection['selected_record_indices'][0]]
        known=np.linalg.inv(transform(first['object_pos_xyz'],first['object_quat_wxyz']))@transform(first['camera_pos_xyz'],first['camera_quat_wxyz'])
        # Native mesh_to_real_world exports metric model coordinates anchored to
        # the first camera. ob_in_cam maps those coordinates into that camera.
        native_pose=a.job/'output/ob_in_cam/000000.txt';gauge=known@np.loadtxt(native_pose)
        pred=trimesh.load(mesh_path,force='mesh',process=False);pred.apply_transform(gauge)
        reference=source/'gt_mesh.ply';gt=trimesh.load(reference,force='mesh',process=False)
        raw=metrics(pred,gt,n=20000,closest_backend='open3d');align,trace=rigid_alignment(pred,gt);pred.apply_transform(align)
        m=metrics(pred,gt,n=20000,closest_backend='open3d');pred.export(a.output/'aligned.ply')
        row.update(surface_mm=m['symmetric_distance_mm']['mean'],precision_2mm=m['precision_at_2mm'],
            coverage_2mm=m['recall_at_2mm'],f2=m['fscore_at_2mm'],coverage_5mm=m['recall_at_5mm'],
            raw_surface_mm=raw['symmetric_distance_mm']['mean'],normal_consistency=m['normal_consistency_unoriented'],
            size_error_xyz_mm=json.dumps((abs(pred.extents-gt.extents)*1000).tolist()))
        detail=dict(raw=raw,aligned=m,alignment_trace=trace,T_evaluation_prediction_raw=gauge.tolist(),
            T_evaluation_prediction_aligned=(align@gauge).tolist(),scale_fit=False,GT_after_generation_only=True,
            input_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [mesh_path,native_pose,reference]},
            scope='Native '+a.input_regime+'-input development baseline; common geometric metric, no color/semantic judgment added.')
        (a.output/'geometry.json').write_text(json.dumps(detail,indent=2))
    else:row['generation_status']='no_final_metric_export_'+status['state']
    (a.output/'result.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)


if __name__=='__main__':main()
