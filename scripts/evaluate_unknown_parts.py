"""Freeze inferred parts, align assembly once, then audit identities and edits."""
from _bootstrap import ROOT
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import trimesh
from sensing.vision_geometry import transform
from evaluate_uncalibrated_benchmark import rigid_alignment
from evaluate_triangle_distance import metrics
from evaluate_parts import obj_parts,audit,visible_surface_audit


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True)
    p.add_argument('--partition',type=Path,required=True);p.add_argument('--pose-report',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--reuse-frame',type=Path,help='Prior part audit for an identical surface; isolates label changes from alignment')
    a=p.parse_args();out=a.partition/'offline_evaluation';out.mkdir(exist_ok=True)
    selection=json.loads((a.case/'source_selection.json').read_text());source=Path(selection['source'])
    records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
    selected=[records[i] for i in selection['selected_record_indices']]
    def camera(r):return np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
    report=json.loads(a.pose_report.read_text());gauge=camera(selected[0])@np.linalg.inv(np.array(report['T_reference_camera'][0]))
    predicted=obj_parts(a.partition/'mesh.obj');whole=trimesh.util.concatenate(list(predicted.values()));whole.apply_transform(gauge)
    gt=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False)
    if a.reuse_frame:
        old=a.reuse_frame.parent/'mesh.ply'
        if hashlib.sha256(old.read_bytes()).digest()!=hashlib.sha256((a.partition/'mesh.ply').read_bytes()).digest():raise ValueError('Reuse frame only for unchanged measured surface')
        prior=json.loads(a.reuse_frame.read_text())
        known=np.array(json.loads((source/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
        aligned=known@np.linalg.inv(np.array(prior['reference_to_prediction']))@np.linalg.inv(gauge);stages=prior['alignment_stages']
    else:aligned,stages=rigid_alignment(whole,gt)
    whole.apply_transform(aligned)
    total=aligned@gauge
    frame=np.linalg.inv(total)@np.array(json.loads((source/'evaluation/reference_frame.json').read_text())['reference_to_reconstruction'])
    reference=obj_parts(a.reference)
    for mesh in reference.values():mesh.apply_transform(frame)
    views=[]
    from PIL import Image
    for i,r in enumerate(selected):
        t=np.linalg.inv(total)@camera(r);w,h=Image.open(r['rgb']).size
        views.append(dict(id=i,camera_position_object=t[:3,3].tolist(),camera_rotation_ros_to_object=t[:3,:3].tolist(),
            intrinsics=r['intrinsics'],width=w,height=h))
    result=audit(predicted,reference)
    result['visible_exterior']=visible_surface_audit(predicted,reference,result['matches'],views,independent_assignment=True)
    relaxed=audit(predicted,reference,tolerance_m=.005)
    result['supplementary_5mm_visible']=visible_surface_audit(predicted,reference,relaxed['matches'],views,tolerance_m=.005,independent_assignment=True)
    result['whole_shape']=metrics(whole,gt,n=5000,closest_backend='open3d')
    result['reused_alignment_from']=str(a.reuse_frame) if a.reuse_frame else None
    result['scope']='Offline evaluation after a single assembly-wide rigid alignment. No per-part ICP, no scale fitting; no reference used in generation.'
    result['reference_to_prediction']=frame.tolist();result['alignment_stages']=stages
    (a.partition/'parts_evaluation.json').write_text(json.dumps(result,indent=2))
    blender='/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'
    for name,script,argv in [('checkpoint','blender_partition_checkpoint.py',['--directory',str(a.partition)]),
        ('edits','blender_audit_part_edits.py',['--source',str(a.partition/'scene.blend'),'--output',str(a.partition/'edit_audit.json')])]:
        with (out/(name+'.log')).open('w') as log:
            subprocess.run([blender,'-b','--threads','4','--python',str(ROOT/'scripts'/script),'--',*argv],stdout=log,stderr=log,check=True)
    subprocess.run(['/share/personal/xiangzishang/omnisugar/envs/viga/bin/python',str(ROOT/'scripts/summarize_component_edits.py'),
        '--correspondence',str(a.partition/'parts_evaluation.json'),'--edits',str(a.partition/'edit_audit.json'),
        '--output',str(a.partition/'correct_edits.json')],check=True)
    print(json.dumps(dict(matched=result['matched_parts'],visible=result['visible_exterior']['matched_visible_parts'],
        visible5mm=result['supplementary_5mm_visible']['matched_visible_parts'],reference=result['reference_parts'])))


if __name__=='__main__':main()
