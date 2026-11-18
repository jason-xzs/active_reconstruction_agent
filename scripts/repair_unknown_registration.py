"""Bounded RGB-D surface registration recovery, without camera/target truth.

Alternative rigid hypotheses come from local ICP and measured FPFH matches.
Held-out surface support and observed free space gate fusion. Symmetry remains
ambiguous; this is a development recovery, not a registration certificate.
"""
from _bootstrap import ROOT
import argparse,json,sys,shutil,os
# Open3D parallel RANSAC schedules random draws nondeterministically even with
# a fixed seed. Set before importing its OpenMP runtime. This recovery compares
# discrete hypotheses, so variation can change which views enter the asset.
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from PIL import Image
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=json.loads((a.source/'report.json').read_text())
    if report['camera_extrinsics_supplied'] or not report['input_preprocessing_verified']:raise ValueError('Expected pose-free inputs')
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    o3d.utility.random.seed(41)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1,user_api='openmp')
    registration=o3d.pipelines.registration
    archive=np.load(a.source/'processed_depths.npz');depths=[archive[f'arr_{i}'] for i in range(len(archive.files))]
    images=[np.array(Image.open(a.source/f'input_{i:02d}.png').convert('RGB')) for i in range(len(depths))]
    poses=[np.asarray(t) for t in report['T_reference_camera']];ks=report['processed_intrinsics'];clouds=[]
    for rgb,d,k,t in zip(images,depths,ks,poses):
        y,x=np.where(d>0);z=d[y,x];fx,fy,cx,cy=k
        c=o3d.geometry.PointCloud();c.points=o3d.utility.Vector3dVector(np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z])
        c.colors=o3d.utility.Vector3dVector(rgb[y,x]/255);c.transform(t);clouds.append(c.voxel_down_sample(.0015))
    fused=set(report['fused_view_ids']);reference=o3d.geometry.PointCloud()
    for i in sorted(fused):reference+=clouds[i]
    diagnostics=[]
    for iteration in range(2):
        progress=False
        for i in range(len(clouds)):
            if i in fused:continue
            target=reference.voxel_down_sample(.002);src=clouds[i]
            ids=np.arange(len(src.points));train=src.select_by_index(ids[ids%5!=0]);held=src.select_by_index(ids[ids%5==0])
            if min(len(train.points),len(target.points),len(held.points))<50:continue
            initial=[('predicted',np.eye(4))]
            centered=np.eye(4)
            centered[:3,3]=np.asarray(target.points).mean(0)-np.asarray(train.points).mean(0)
            initial.append(('measured_surface_centres',centered))
            def feature(c):
                c=c.voxel_down_sample(.004);c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.012,max_nn=40))
                return c,registration.compute_fpfh_feature(c,o3d.geometry.KDTreeSearchParamHybrid(radius=.025,max_nn=80))
            small_src,fs=feature(train);small_target,ft=feature(target)
            global_result=registration.registration_ransac_based_on_feature_matching(small_src,small_target,fs,ft,True,.008,
                registration.TransformationEstimationPointToPoint(False),3,
                [registration.CorrespondenceCheckerBasedOnEdgeLength(.85),registration.CorrespondenceCheckerBasedOnDistance(.008)],
                registration.RANSACConvergenceCriteria(30000,.995))
            initial.append(('measured_features',global_result.transformation))
            candidates=[]
            for label,matrix in initial:
                for radius in (.02,.008,.004):
                    fit=registration.registration_icp(train,target,radius,matrix,
                        registration.TransformationEstimationPointToPoint(False),registration.ICPConvergenceCriteria(max_iteration=60))
                    matrix=fit.transformation
                trial=o3d.geometry.PointCloud(held);trial.transform(matrix)
                distances=np.asarray(trial.compute_point_cloud_distance(target))
                reciprocal=np.asarray(target.compute_point_cloud_distance(trial))
                support=float((distances<.003).mean());reverse=float((reciprocal<.004).mean())
                camera=np.linalg.inv(matrix@poses[i]);points=np.asarray(target.points)
                pc=points@camera[:3,:3].T+camera[:3,3];fx,fy,cx,cy=ks[i]
                uv=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],1e-8)*[fx,fy]+[cx,cy]).astype(int)
                good=(pc[:,2]>.01)&(uv[:,0]>=0)&(uv[:,0]<504)&(uv[:,1]>=0)&(uv[:,1]<504)
                indices=np.flatnonzero(good);measured=depths[i][uv[indices,1],uv[indices,0]]
                valid=measured>0;indices=indices[valid];measured=measured[valid]
                # Existing surface may be hidden behind this view, but cannot
                # occupy well-observed empty space in front of its target depth.
                violation=float((pc[indices,2]<measured-.005).mean()) if len(indices) else 1.
                accepted=bool(support>=.50 and reverse>=.20 and len(indices)>=100 and violation<=.10)
                candidates.append(dict(hypothesis=label,support=support,reciprocal_support=reverse,
                    free_space_violation=violation,tested_depth_points=len(indices),accepted=accepted,
                    score=support+.25*reverse-2*violation,transform=matrix.tolist()))
            valid=[c for c in candidates if c['accepted']]
            chosen=max(valid,key=lambda c:c['score']) if valid else None
            diagnostics.append(dict(view=i,pass_index=iteration,candidates=candidates,accepted=chosen is not None))
            if chosen:
                matrix=np.array(chosen['transform']);poses[i]=matrix@poses[i];clouds[i].transform(matrix)
                reference+=clouds[i];fused.add(i);progress=True
        if not progress:break
    from geometry.fusion_resolution import fusion_parameters
    parameters=fusion_parameters(None,report)
    report['surface_fusion_parameters']=parameters
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=parameters['voxel_m'],sdf_trunc=parameters['sdf_trunc_m'],color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i in sorted(fused):
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(images[i])),
            o3d.geometry.Image(np.ascontiguousarray(depths[i].astype(np.float32))),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(504,504,*ks[i]),np.linalg.inv(poses[i]))
    mesh=volume.extract_triangle_mesh();o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    for path in a.source.glob('input_*.png'):shutil.copy2(path,out/path.name)
    shutil.copy2(a.source/'processed_depths.npz',out/'processed_depths.npz')
    report.update(T_reference_camera=[t.tolist() for t in poses],fused_view_ids=sorted(fused),
        recovery_randomness={'seed':41,'openmp_threads':1,'reason':'Serial random hypothesis sampling; a seed alone did not reproduce parallel RANSAC'},
        previous_fused_view_ids=report['fused_view_ids'],recovery_diagnostics=diagnostics,
        recovery_source='FPFH/point-to-point ICP; held-out depth support and free-space rejection',
        registration_verified=False,GT_used=False,API_calls=0,vertices=len(mesh.vertices),triangles=len(mesh.triangles))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(previous=report['previous_fused_view_ids'],current=sorted(fused),GT_used=False,API_calls=0)))


if __name__=='__main__':main()
