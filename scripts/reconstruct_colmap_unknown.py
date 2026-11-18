"""Native COLMAP SfM/MVS from pose-free photos; sensor depth sets scale only."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import load_pose_free


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--gpu',default='2')
    a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    data=load_pose_free(a.inputs);records=data['records'];start=time.monotonic()
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/pycolmap-cuda12'));import pycolmap as p
    meta=dict(method='COLMAP native SIFT/SfM/PatchMatch/fusion/Poisson with sensor-depth metric scale',
        pycolmap=p.__version__,episode_status='running',camera_extrinsics_supplied=False,GT_online=False,
        model_requests=0,depth_role='Metric scale and stereo depth range only; no TSDF or depth geometry fallback',
        input_manifest_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),input_count=len(records))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));stage='prepare';failure=None
    try:
        images=out/'images';images.mkdir();masks=out/'masks';masks.mkdir();mapping={}
        for i,r in enumerate(records):
            rgb=np.asarray(Image.open(r['rgb']).convert('RGB'));mask=np.load(r['mask_npy']).astype(bool)
            name=f'view_{i:03d}.png';mapping[name]=(i,r)
            Image.fromarray(np.where(mask[...,None],rgb,255).astype('uint8')).save(images/name)
            Image.fromarray(mask.astype('uint8')*255).save(masks/(name+'.png'))
        db_path=out/'features.db';reader=p.ImageReaderOptions();reader.camera_model='PINHOLE';reader.mask_path=masks
        feature=p.FeatureExtractionOptions();feature.num_threads=4;feature.gpu_index=a.gpu
        stage='SIFT_features';p.extract_features(db_path,images,camera_mode=p.CameraMode.PER_IMAGE,reader_options=reader,extraction_options=feature,device=p.Device.cuda)
        with p.Database.open(db_path) as db:
            for name,(_,r) in mapping.items():
                image=db.read_image_with_name(name);camera=db.read_camera(image.camera_id)
                fx,fy,cx,cy=r['intrinsics'];camera.params=np.array([fx,fy,cx+.5,cy+.5]);camera.has_prior_focal_length=True;db.update_camera(camera)
        stage='matching';matching=p.FeatureMatchingOptions();matching.num_threads=4;matching.gpu_index=a.gpu
        p.match_exhaustive(db_path,matching_options=matching,device=p.Device.cuda)
        stage='unknown_pose_SfM';options=p.IncrementalPipelineOptions();options.num_threads=4;options.random_seed=41
        options.min_model_size=2;options.ba_refine_focal_length=False;options.ba_refine_principal_point=False
        options.ba_refine_extra_params=False;options.ba_refine_sensor_from_rig=False
        sparse=out/'sparse';sparse.mkdir();models=p.incremental_mapping(db_path,images,sparse,options=options)
        meta['sparse_models']=[dict(model=int(k),registered_views=v.num_reg_images(),points=v.num_points3D()) for k,v in models.items()]
        if not models:raise ValueError('COLMAP did not recover a connected camera model from these masked photos')
        model=max(models.values(),key=lambda v:(v.num_reg_images(),v.num_points3D()))
        registered=[im for im in model.images.values() if im.has_pose()]
        stage='metric_scale';ratios=[];per_view=[]
        for im in registered:
            index,r=mapping[im.name];depth=np.load(r['depth_npy']);mask=np.load(r['mask_npy']).astype(bool);local=[]
            for q in im.points2D:
                if not q.has_point3D():continue
                x,y=np.rint(np.asarray(q.xy)-.5).astype(int)
                if not (0<=y<depth.shape[0] and 0<=x<depth.shape[1] and mask[y,x]):continue
                measured=float(depth[y,x]);predicted=float((im.cam_from_world()*model.points3D[q.point3D_id].xyz)[2])
                if np.isfinite(measured) and measured>.02 and predicted>1e-8:local.append(measured/predicted)
            ratios.extend(local);per_view.append(dict(view_id=index,scale_samples=len(local)))
        if len(ratios)<20 or sum(r['scale_samples']>0 for r in per_view)<2:raise ValueError('Insufficient measured-depth correspondences to establish metric scale')
        scale=float(np.median(ratios));model.transform(p.Sim3d(scale,p.Rotation3d(),np.zeros(3)))
        reference=min(registered,key=lambda im:mapping[im.name][0]);reference_index=mapping[reference.name][0]
        camera_from_world=np.eye(4);camera_from_world[:3]=model.images[reference.image_id].cam_from_world().matrix()
        metric=out/'metric_sparse';metric.mkdir();model.write(metric)
        meta.update(metric_scale=scale,scale_relative_MAD=float(np.median(abs(np.asarray(ratios)-scale))/scale),
            scale_support=per_view,registered_input_indices=sorted(mapping[im.name][0] for im in registered),
            evaluation_camera_reference_record_index=reference_index)
        stage='undistort';workspace=out/'workspace';p.undistort_images(workspace,metric,images,num_threads=4)
        samples=np.concatenate([np.load(r['depth_npy'])[np.load(r['mask_npy']).astype(bool)][::10] for r in records])
        samples=samples[np.isfinite(samples)&(samples>.02)]
        stage='PatchMatch';pm=p.PatchMatchOptions();pm.gpu_index=a.gpu;pm.num_threads=4;pm.cache_size=2
        pm.depth_min=float(np.quantile(samples,.01)*.8);pm.depth_max=float(np.quantile(samples,.99)*1.2)
        pm.geom_consistency=True;pm.filter_min_num_consistent=2
        p.patch_match_stereo(workspace,options=pm)
        stage='fusion';fusion=p.StereoFusionOptions();fusion.num_threads=4
        p.stereo_fusion(out/'fused.ply',workspace,input_type='geometric',options=fusion,output_type='ply')
        import trimesh
        cloud=trimesh.load(out/'fused.ply',process=False)
        if len(cloud.vertices)<100:raise ValueError('COLMAP produced insufficient dense stereo points')
        stage='Poisson';poisson=p.PoissonMeshingOptions();poisson.depth=9;poisson.trim=7.;poisson.num_threads=4
        p.poisson_meshing(out/'fused.ply',out/'world_mesh.ply',poisson)
        mesh=trimesh.load(out/'world_mesh.ply',force='mesh',process=False)
        if not len(mesh.faces):raise ValueError('COLMAP dense output has no mesh surface')
        mesh.apply_transform(camera_from_world);mesh.export(out/'mesh.ply')
        (out/'report.json').write_text(json.dumps(dict(T_reference_camera=[np.eye(4).tolist()],camera_extrinsics_supplied=False,GT_used=False,
            evaluation_camera_reference_record_index=reference_index,input_manifest_sha256=meta['input_manifest_sha256']),indent=2))
        meta.update(episode_status='completed',vertices=len(mesh.vertices),triangles=len(mesh.faces))
    except Exception as exc:
        failure=dict(stage=stage,type=type(exc).__name__,detail=str(exc)[:600]);meta.update(episode_status='failed',failure=failure)
    finally:
        meta['elapsed_s']=time.monotonic()-start;(out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
    return 0 if failure is None else 2


if __name__=='__main__':raise SystemExit(main())
