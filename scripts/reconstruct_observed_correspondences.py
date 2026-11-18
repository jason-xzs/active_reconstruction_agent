"""Native RGB-D feature graph diagnostic. No GT, known extrinsics, or learned depth."""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from sensing.uncalibrated_input import load_pose_free
from geometry.observed_registration import sift_packet,match_packets,robust_correspondence_pose,dense_pair_check
from refine_unknown_pose_graph import largest_connected_component


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True,help='Only supplies the existing reference gauge for compatible offline evaluation')
    p.add_argument('--planes',action='store_true',help='Use measured color-associated planes for low-texture regions')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    for source in (Path(__file__),ROOT/'src/geometry/observed_registration.py',ROOT/'src/geometry/observed_planes.py'):(out/source.name).write_bytes(source.read_bytes())
    data=load_pose_free(a.inputs);base=json.loads((a.source/'report.json').read_text())
    if base.get('input_manifest_sha256')!=hashlib.sha256(a.inputs.read_bytes()).hexdigest():raise ValueError('Source must use identical input manifest')
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    reg=o3d.pipelines.registration;clouds=[];packets=[];images=[];depths=[];ks=[]
    for i,r in enumerate(data['records']):
        rgb=np.array(Image.open(r['rgb']).convert('RGB'));d=np.load(r['depth_npy']);m=np.load(r['mask_npy']).astype(bool)
        m &= np.isfinite(d)&(d>.03)&(d<4);k=r['intrinsics']
        packets.append(dict(xyz=np.empty((0,3))) if a.planes else sift_packet(rgb,d,m,k))
        images.append(np.where(m[...,None],rgb,255));depths.append(np.where(m,d,0));ks.append(k)
        y,x=np.where(m);z=d[y,x];fx,fy,cx,cy=k;c=o3d.geometry.PointCloud()
        c.points=o3d.utility.Vector3dVector(np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z]);c.colors=o3d.utility.Vector3dVector(rgb[y,x]/255)
        clouds.append(c.voxel_down_sample(.0015))
    planes=[]
    if a.planes:
        from geometry.observed_planes import extract_planes,plane_pose_candidates,choose_unambiguous
        o3d.utility.random.seed(41)
        planes=[extract_planes(c.select_by_index(np.flatnonzero(np.arange(len(c.points))%5!=0)),o3d) for c in clouds]
        (out/'measured_planes.json').write_text(json.dumps([[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in p.items()} for p in row] for row in planes],indent=2))
    edges=[];diagnostics=[]
    for i in range(len(packets)):
        for j in range(i):
            if a.planes:
                aa,bb=np.array(clouds[i].points),np.array(clouds[j].points);ca,cb=np.array(clouds[i].colors),np.array(clouds[j].colors)
                proposals=plane_pose_candidates(planes[i],planes[j],aa,bb,ca,cb);t=None;diag=dict(accepted=False,reason='no_supported_color_plane_pair',candidates=[])
                supported=[]
                for cost,matrix,evidence in proposals:
                    held=np.arange(len(aa))%5==0
                    check=dense_pair_check(aa[held],bb,ca[held],cb,matrix)
                    diag['candidates'].append(dict(**evidence,check=check))
                    if check['accepted']:supported.append((cost,matrix,evidence));diag['held_inliers']=int(check['forward_support']*held.sum())
                t,ambiguous=choose_unambiguous(supported,aa.mean(0))
                diag.update(accepted=t is not None,ambiguous_pose_hypotheses=ambiguous)
            else:
                ids=match_packets(packets[i],packets[j]);t,diag=robust_correspondence_pose(packets[i]['xyz'][ids[:,0]],packets[j]['xyz'][ids[:,1]])
            diag.update(source=i,target=j)
            if t is not None:
                check=dense_pair_check(np.asarray(clouds[i].points),np.asarray(clouds[j].points),np.asarray(clouds[i].colors),np.asarray(clouds[j].colors),t)
                diag['dense_check']=check;diag['accepted']=check['accepted']
                if check['accepted']:
                    score=diag['held_inliers']*check['color_support']
                    edges.append((score,i,j,t,reg.get_information_matrix_from_point_clouds(clouds[i],clouds[j],.003,t)))
            diagnostics.append(diag)
    parent=list(range(len(clouds)));tree=[]
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    for score,i,j,t,info in sorted(edges,key=lambda e:e[0],reverse=True):
        if root(i)!=root(j):parent[root(i)]=root(j);tree.append((i,j,t))
    included=largest_connected_component(parent,[len(c.points) for c in clouds]);anchor=min(included)
    (out/'pairwise_diagnostics.json').write_text(json.dumps(dict(feature_counts=[len(p['xyz']) for p in packets],edges=diagnostics,included=included),indent=2))
    if len(included)<2:
        (out/'failure.json').write_text(json.dumps(dict(reason='insufficient_verified_material_correspondences',included=included),indent=2));print(json.dumps(dict(failed=True,included=included)));return 2
    poses=[np.array(t) for t in base['T_reference_camera']];known={anchor}
    while len(known)<len(included):
        progress=False
        for i,j,t in tree:
            if i not in included:continue
            if j in known and i not in known:poses[i]=poses[j]@t;known.add(i);progress=True
            elif i in known and j not in known:poses[j]=poses[i]@np.linalg.inv(t);known.add(j);progress=True
        if not progress:raise ValueError('Disconnected tree')
    graph=reg.PoseGraph();indices={i:k for k,i in enumerate(included)};treeids={(i,j) for i,j,_ in tree}
    for i in included:graph.nodes.append(reg.PoseGraphNode(poses[i]))
    for score,i,j,t,info in edges:
        if i in indices and j in indices:graph.edges.append(reg.PoseGraphEdge(indices[i],indices[j],t,info,uncertain=(i,j) not in treeids))
    reg.global_optimization(graph,reg.GlobalOptimizationLevenbergMarquardt(),reg.GlobalOptimizationConvergenceCriteria(),reg.GlobalOptimizationOption(max_correspondence_distance=.003,reference_node=indices[anchor]))
    for i,k in indices.items():poses[i]=np.asarray(graph.nodes[k].pose)
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=.001,sdf_trunc=.004,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i in included:
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(images[i])),o3d.geometry.Image(np.ascontiguousarray(depths[i].astype('float32'))),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        h,w=depths[i].shape;volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,*ks[i]),np.linalg.inv(poses[i]))
    mesh=volume.extract_triangle_mesh();o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    for i,im in enumerate(images):Image.fromarray(im).save(out/f'input_{i:02d}.png')
    np.savez_compressed(out/'processed_depths.npz',*depths)
    base.update(T_reference_camera=[t.tolist() for t in poses],fused_view_ids=included,processed_intrinsics=ks,
        pose_source=('Native RGB-D color-associated measured planes and surface checks' if a.planes else 'Native RGB-D material correspondences; RANSAC with withheld matches; measured surface and color checks'),
        metric_scale_source='native camera-Z sensor depth; no learned-depth scale',registration_verified=False,
        camera_extrinsics_supplied=False,GT_used=False,API_calls=0,offline_variant_only=True,
        previous_fused_view_ids=base['fused_view_ids'],vertices=len(mesh.vertices),triangles=len(mesh.triangles),
        anchor_gauge_source=str(a.source.resolve()),independent_relative_registration=True)
    base['source_pose_refinement']=base.get('measured_overlap_refinement',[])
    base['measured_overlap_refinement']=[];base['recovery_diagnostics']=[]
    base['correspondence_diagnostics_file']='pairwise_diagnostics.json'
    (out/'report.json').write_text(json.dumps(base,indent=2));print(json.dumps(dict(fused_views=included,edges=len(edges),triangles=len(mesh.triangles))))
    return 0


if __name__=='__main__':raise SystemExit(main())
