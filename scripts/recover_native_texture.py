"""Finish saved native geometry's texture stage; no retraining or target geometry."""
from _bootstrap import ROOT
import argparse,hashlib,json,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--patched-source',type=Path,required=True);a=p.parse_args();start=time.monotonic()
    source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    status=dict(state='running',retraining=False,model_requests=0,GT_read=False,source=str(source),original_failure_preserved=True)
    def save():(out/'recovery.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        if json.loads((source/'status.json').read_text())['state']!='failed' or not (source/'process_terminal.json').exists():
            raise ValueError('Recovery requires a terminated failed native run')
        sys.path.insert(0,str(a.patched_source.resolve()))
        import numpy as np,torch,trimesh,yaml
        from PIL import Image
        from types import SimpleNamespace
        from nerf_runner import NerfRunner
        from Utils import mesh_to_real_world
        original=source/'output';cfg_path=original/'final/nerf/config.yml';cfg=yaml.safe_load(cfg_path.read_text())
        latest=sorted((original/'ob_in_cam').glob('*.txt'))[-1].stem
        keyframes_path=original/latest/'keyframes.yml';keyframes=yaml.safe_load(keyframes_path.read_text())
        frame_ids=[k.replace('keyframe_','') for k in keyframes]
        poses_paths=list(original.glob('*/poses_after_nerf.txt'))
        if len(poses_paths)!=1:raise ValueError('Ambiguous saved final pose array')
        poses_path=poses_paths[0];optimized=np.loadtxt(poses_path).reshape(-1,4,4)
        if len(frame_ids)!=len(optimized) or len(frame_ids)!=len(cfg['sampled_frame_ids']):raise ValueError('Saved view ordering/count differs')
        # Upstream PoseArray fixes delta pose 0 to identity. Check its saved anchor.
        train_poses_path=original/'final/nerf/trainval_poses.txt';training=np.loadtxt(train_poses_path).reshape(-1,4,4)
        cvgl=np.diag([1,-1,-1,1]);first=training[0].copy();first[:3,3]=first[:3,3]/cfg['sc_factor']-cfg['translation']
        if not np.allclose(first@cvgl,optimized[0],rtol=0,atol=1e-6):raise ValueError('Cannot establish identity first-pose offset')
        poses=optimized@cvgl;poses[:,:3,3]=(poses[:,:3,3]+cfg['translation'])*cfg['sc_factor']
        input_dir=source/'input';rgbs=np.array([np.asarray(Image.open(input_dir/'rgb'/f'{i}.png').convert('RGB')) for i in frame_ids])
        masks=np.array([np.asarray(Image.open(input_dir/'masks'/f'{i}.png'))>0 for i in frame_ids]);height,width=rgbs.shape[1:3]
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        context=SimpleNamespace(images=rgbs,c2w_array=torch.as_tensor(poses,dtype=torch.float32,device='cuda'),models={'pose_array':None},
            cfg=cfg,K=np.loadtxt(input_dir/'cam_K.txt').reshape(3,3),H=height,W=width,masks=masks)
        mesh_path=original/'mesh_cleaned.obj';mesh=trimesh.load(mesh_path,force='mesh',process=False)
        expected=mesh.vertices.copy()/cfg['sc_factor']-np.asarray(cfg['translation'])
        with torch.no_grad():textured=NerfRunner.mesh_texture_from_train_images(context,mesh,rgbs_raw=rgbs,train_texture=False,tex_res=512)
        textured=mesh_to_real_world(textured,pose_offset=np.eye(4),translation=cfg['translation'],sc_factor=cfg['sc_factor'])
        # UV seam duplication is permitted, but no vertex may move or disappear.
        from scipy.spatial import cKDTree
        drift=max(cKDTree(expected).query(textured.vertices)[0].max(),cKDTree(textured.vertices).query(expected)[0].max())
        if drift>1e-8:raise ValueError('Texture recovery changed saved geometry')
        textured.export(out/'textured_mesh.obj')
        paths=[mesh_path,cfg_path,poses_path,train_poses_path,keyframes_path,a.patched_source/'nerf_runner.py']
        status.update(state='completed',elapsed_s=time.monotonic()-start,frame_ids=frame_ids,
            preserved_vertex_positions_max_error_m=float(drift),mesh=str(out/'textured_mesh.obj'),first_pose_offset='identity, source-checked and saved-anchor-verified',
            source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    except BaseException as error:
        status.update(state='failed',error=str(error),elapsed_s=time.monotonic()-start);save();raise
    save();print(json.dumps(status))


if __name__=='__main__':main()
