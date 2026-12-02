"""Estimate object-relative poses from RGB, then fuse depth; no input extrinsics.

Development backend. A predicted pose is not a verified metric registration.
Outputs stay separate from the historical calibrated reconstruction results.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,os,sys,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import load_pose_free,verified_mask_source
from geometry.fusion_resolution import fusion_parameters


def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default=os.getenv('PERCEPTION_DEVICE','cuda:3'))
    p.add_argument('--refine-measured-overlap',action='store_true')
    p.add_argument('--voxel-m',type=float,default=.001)
    p.add_argument('--sdf-trunc-m',type=float,default=.004)
    p.add_argument('--surface-metric-init',action='store_true',help='Experimental scale from object surface distances, not camera-depth ratios')
    p.add_argument('--crop-foreground',action='store_true',help='Observation-only foreground crop for pose inference; transform factory intrinsics consistently')
    p.add_argument('--measurement-only',action='store_true',help='Save measured depth and estimated poses without constructing a TSDF or any surface mesh')
    a=p.parse_args();parameters=fusion_parameters(a.voxel_m,{'surface_fusion_parameters':{'sdf_trunc_m':a.sdf_trunc_m}});data=load_pose_free(a.inputs)
    if any(not verified_mask_source(r.get('mask_source')) for r in data['records']):
        raise ValueError('All input masks require declared observation-only segmentation before reconstruction')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'),
                 str(WORKSPACE/'omnisugar/software/da3-deps'),str(WORKSPACE/'omnisugar/software/pycolmap-cuda12'),
                 str(WORKSPACE/'code/upstream/Depth-Anything-3/src')]
    import cv2,torch,open3d as o3d
    from depth_anything_3.api import DepthAnything3
    arrays=[];depths=[];masks=[];intrinsics=[];crops=[]
    for i,r in enumerate(data['records']):
        im=np.array(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy']).astype(bool);d=np.load(r['depth_npy'])
        if im.shape[:2]!=mask.shape or d.shape!=mask.shape:raise ValueError('RGB/depth/mask dimensions differ')
        mask &= np.isfinite(d)&(d>0)&(d<4)
        original_shape=list(mask.shape);x0=y0=0;x1=im.shape[1];y1=im.shape[0]
        if a.crop_foreground:
            yy,xx=np.where(mask)
            if len(xx)<100:raise ValueError('Insufficient foreground for pose crop')
            margin=max(12,int(max(np.ptp(xx),np.ptp(yy))*.15))
            x0=max(0,int(xx.min())-margin);y0=max(0,int(yy.min())-margin)
            x1=min(im.shape[1],int(xx.max())+margin+1);y1=min(im.shape[0],int(yy.max())+margin+1)
            im=im[y0:y1,x0:x1];mask=mask[y0:y1,x0:x1];d=d[y0:y1,x0:x1]
        crops.append(dict(source_shape=original_shape,crop_xyxy=[x0,y0,x1,y1],new_detail_created=False))
        h,w=mask.shape;side=max(h,w);xp=(side-w)//2;yp=(side-h)//2;scale=504/side
        canvas=np.full((side,side,3),255,np.uint8);canvas[yp:yp+h,xp:xp+w]=np.where(mask[...,None],im,255)
        md=np.zeros((side,side),np.float32);md[yp:yp+h,xp:xp+w]=np.where(mask,d,0)
        rgb=cv2.resize(canvas,(504,504));depth=cv2.resize(md,(504,504),interpolation=cv2.INTER_NEAREST)
        arrays.append(rgb);depths.append(depth);masks.append(depth>0)
        fx,fy,cx,cy=r['intrinsics'];intrinsics.append([fx*scale,fy*scale,(cx-x0+xp+.5)*scale-.5,(cy-y0+yp+.5)*scale-.5])
        Image.fromarray(rgb).save(out/f'input_{i:02d}.png')
    torch.set_num_threads(4);started=time.monotonic()
    model=DepthAnything3.from_pretrained(str(WORKSPACE/'omnisugar/models/DA3-LARGE'),local_files_only=True).to(a.device)
    prediction=model.inference(image=arrays,extrinsics=None,intrinsics=None,align_to_input_ext_scale=False,process_res=504)
    ratios=[]
    for measured,pred,mask in zip(depths,prediction.depth,masks):
        valid=mask&np.isfinite(pred)&(pred>0)
        if valid.sum()<100:raise ValueError('Insufficient target depth for metric scale')
        ratios.append(float(np.median(measured[valid]/pred[valid])))
    scale=float(np.median(ratios));relative_spread=float(np.std(ratios)/max(scale,1e-9))
    metric_init=None;metric_poses=None
    if a.surface_metric_init:
        from geometry.metric_pose_init import fit_metric_poses
        sensor_points=[];predicted_points=[]
        for i,(d,k) in enumerate(zip(depths,intrinsics)):
            valid=(d>0)&np.isfinite(prediction.depth[i])&(prediction.depth[i]>0)
            y,x=np.where(valid);selected=np.linspace(0,len(x)-1,min(len(x),4000),dtype=int);y=y[selected];x=x[selected]
            z=d[y,x];fx,fy,cx,cy=k
            sensor_points.append(np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z])
            pk=prediction.intrinsics[i];pz=prediction.depth[i,y,x]
            pc=np.c_[(x-pk[0,2])*pz/pk[0,0],(y-pk[1,2])*pz/pk[1,1],pz]
            t=np.eye(4);t[:3,:]=prediction.extrinsics[i];t=np.linalg.inv(t)
            predicted_points.append(pc@t[:3,:3].T+t[:3,3])
        metric_poses,metric_init=fit_metric_poses(sensor_points,predicted_points)
        scale=metric_init['metric_scale']
    poses=[];clouds=[]
    for i,(rgb,d,k) in enumerate(zip(arrays,depths,intrinsics)):
        t=np.eye(4);t[:3,:]=prediction.extrinsics[i];t=np.linalg.inv(t);t[:3,3]*=scale
        if metric_poses is not None:t=metric_poses[i]
        poses.append(t)
        y,x=np.where(d>0);z=d[y,x];fx,fy,cx,cy=k
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z])
        cloud.colors=o3d.utility.Vector3dVector(rgb[y,x]/255);cloud=cloud.voxel_down_sample(.0015);cloud.transform(t);clouds.append(cloud)
    refinement=[]
    if a.refine_measured_overlap:
        reference=clouds[0].voxel_down_sample(.002)
        for i in range(1,len(clouds)):
            src=clouds[i];xyz=np.asarray(src.points);train_ids=np.arange(len(xyz))%5!=0
            train=src.select_by_index(np.flatnonzero(train_ids));held=src.select_by_index(np.flatnonzero(~train_ids))
            train.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.012,max_nn=40))
            reference.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.012,max_nn=40))
            result=o3d.pipelines.registration.registration_icp(train,reference,.02,np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
            before=np.asarray(held.compute_point_cloud_distance(reference));held.transform(result.transformation)
            after=np.asarray(held.compute_point_cloud_distance(reference));t=result.transformation
            centre=xyz.mean(0);shift=float(np.linalg.norm(t[:3,:3]@centre+t[:3,3]-centre))
            angle=float(np.degrees(np.arccos(np.clip((np.trace(t[:3,:3])-1)/2,-1,1))))
            before_support=float((before<.003).mean());after_support=float((after<.003).mean())
            accepted=bool(result.fitness>.35 and after_support>before_support+.03 and shift<.05 and angle<20)
            refinement.append(dict(view=i,accepted=accepted,fitness=float(result.fitness),
                heldout_support_before=before_support,heldout_support_after=after_support,
                centroid_shift_m=shift,rotation_deg=angle,GT_read=False))
            if accepted:clouds[i].transform(t);poses[i]=t@poses[i]
            # Unverified views do not expand the registration reference.
            if accepted:reference=(reference+clouds[i]).voxel_down_sample(.002)
    consistency=[]
    for i in range(len(clouds)):
        for j in range(i):
            dist=np.asarray(clouds[i].compute_point_cloud_distance(clouds[j]))
            consistency.append(dict(a=i,b=j,source_fraction_within_3mm=float((dist<.003).mean()),median_distance_mm=float(np.median(dist)*1000)))
    fused_ids={0}|{r['view'] for r in refinement if r['accepted']} if a.refine_measured_overlap else set(range(len(poses)))
    mesh=None
    if not a.measurement_only:
        # Diagnostic fusion only: do not label guessed poses as verified records.
        volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=parameters['voxel_m'],sdf_trunc=parameters['sdf_trunc_m'],
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        for i,(rgb,d,k,t) in enumerate(zip(arrays,depths,intrinsics,poses)):
            if i not in fused_ids:continue
            rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),
                o3d.geometry.Image(np.ascontiguousarray(d.astype(np.float32))),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
            volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(504,504,*k),np.linalg.inv(t))
        mesh=volume.extract_triangle_mesh();o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    np.savez_compressed(out/'processed_depths.npz',*depths)
    report=dict(camera_extrinsics_supplied=False,hand_eye_supplied=False,GT_used=False,API_calls=0,
        mask_sources=[r.get('mask_source','undeclared_legacy_input') for r in data['records']],
        input_preprocessing_verified=all(verified_mask_source(r.get('mask_source')) for r in data['records']),
        pose_source='DA3-LARGE predicted from masked RGB with extrinsics=None and intrinsics=None',
        metric_scale_source='single median of sensor-depth/predicted-depth ratios; no CAD alignment',
        sensor_intrinsics_source='factory metadata used to unproject sensor depth only',
        input_manifest_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
        input_view_ids=[r['id'] for r in data['records']],
        metric_scale=scale,per_view_scale_ratios=ratios,relative_scale_spread=relative_spread,
        T_reference_camera=[t.tolist() for t in poses],pairwise_surface_diagnostics=consistency,
        processed_intrinsics=intrinsics,
        surface_fusion_parameters=parameters,
        foreground_crop_for_pose=a.crop_foreground,pose_image_crops=crops,
        measured_overlap_refinement=refinement,fused_view_ids=[] if a.measurement_only else sorted(fused_ids),
        accepted_view_ids=sorted(fused_ids),measurement_only=a.measurement_only,surface_mesh_created=mesh is not None,
        vertices=len(mesh.vertices) if mesh is not None else 0,triangles=len(mesh.triangles) if mesh is not None else 0,elapsed_s=time.monotonic()-started,
        quality_accepted=None,acceptance_status='not_assessed',registration_verified=False,
        limitations='Independent geometric registration and loop consistency remain required. Pairwise nonoverlap is not alone a pose error; symmetric objects and hidden surfaces are ambiguous.')
    if metric_init:report.update(metric_initialization=metric_init,metric_scale_source=metric_init['metric_scale_source'])
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('T_reference_camera','pairwise_surface_diagnostics')}))


if __name__=='__main__':main()
