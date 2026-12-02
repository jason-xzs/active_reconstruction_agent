"""Joint RGB-D pose refinement from observation overlap, without extrinsics/GT.

Unlike sequential fusion, all overlapping view pairs constrain a pose graph.
Disconnected views remain excluded; accepted edges are measured hypotheses.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,json,shutil,sys
from pathlib import Path
import numpy as np
from PIL import Image
from geometry.fusion_resolution import fusion_parameters


def largest_connected_component(parent,point_counts):
    groups={}
    for i in range(len(parent)):
        root=i
        while parent[root]!=root:root=parent[root]
        groups.setdefault(root,[]).append(i)
    return max(groups.values(),key=lambda ids:(len(ids),sum(point_counts[i] for i in ids),-min(ids)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--colored-fine',action='store_true',help='Offline variant: use observed color in the two fine ICP stages')
    p.add_argument('--online-candidate',action='store_true',help='Default harness candidate requiring original/photo comparison, never independent acceptance')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (out/'invocation.json').write_text(json.dumps(dict(source=str(a.source.resolve()),colored_fine=a.colored_fine,online_candidate=a.online_candidate,GT_used=False,API_calls=0),indent=2))
    report=json.loads((a.source/'report.json').read_text())
    if report['camera_extrinsics_supplied'] or not report['input_preprocessing_verified']:raise ValueError('Pose-free sensor provenance required')
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    reg=o3d.pipelines.registration;o3d.utility.random.seed(41)
    archive=np.load(a.source/'processed_depths.npz');depths=[archive[f'arr_{i}'] for i in range(len(archive.files))]
    images=[np.array(Image.open(a.source/f'input_{i:02d}.png').convert('RGB')) for i in range(len(depths))]
    poses=[np.array(t) for t in report['T_reference_camera']];ks=report['processed_intrinsics'];clouds=[]
    for image,d,k in zip(images,depths,ks):
        y,x=np.where(d>0);z=d[y,x];fx,fy,cx,cy=k
        c=o3d.geometry.PointCloud();c.points=o3d.utility.Vector3dVector(np.c_[(x-cx)*z/fx,(y-cy)*z/fy,z]);c.colors=o3d.utility.Vector3dVector(image[y,x]/255)
        c=c.voxel_down_sample(.0015);c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.008,max_nn=35));clouds.append(c)
    edges=[];diagnostics=[]
    for i in range(len(clouds)):
        for j in range(i):
            source,target=clouds[i],clouds[j]
            ids=np.arange(len(source.points));train=source.select_by_index(ids[ids%5!=0]);held=source.select_by_index(ids[ids%5==0])
            initial=np.linalg.inv(poses[j])@poses[i];matrix=initial.copy()
            failed=False
            for radius in (.02,.01,.005,.003):
                try:
                    if a.colored_fine and radius<=.005:
                        fit=reg.registration_colored_icp(train,target,radius,matrix,reg.TransformationEstimationForColoredICP(),reg.ICPConvergenceCriteria(max_iteration=50))
                    else:
                        fit=reg.registration_icp(train,target,radius,matrix,reg.TransformationEstimationPointToPlane(),reg.ICPConvergenceCriteria(max_iteration=50))
                except RuntimeError:
                    diagnostics.append(dict(source=i,target=j,accepted=False,reason='pair_registration_failed',colored_fine=a.colored_fine));failed=True;break
                matrix=fit.transformation
            if failed:continue
            test=o3d.geometry.PointCloud(held);test.transform(matrix)
            forward=np.asarray(test.compute_point_cloud_distance(target));back=np.asarray(target.compute_point_cloud_distance(test))
            f=float((forward<.003).mean());b=float((back<.004).mean())
            delta=matrix@np.linalg.inv(initial);angle=float(np.degrees(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))
            center=np.asarray(source.points).mean(0);shift=float(np.linalg.norm((matrix[:3,:3]-initial[:3,:3])@center+matrix[:3,3]-initial[:3,3]))
            accepted=min(f,b)>=.22 and max(f,b)>=.45 and shift<.06 and angle<25
            diagnostics.append(dict(source=i,target=j,support=f,reverse_support=b,correction_deg=angle,centroid_shift_m=shift,accepted=accepted))
            if accepted:
                info=reg.get_information_matrix_from_point_clouds(source,target,.003,matrix)
                edges.append((min(f,b),i,j,matrix,info))
    # Maximum-support tree fixes connectivity. Remaining edges are uncertain
    # loop closures handled by Open3D's robust graph optimizer.
    parent=list(range(len(clouds)))
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    tree=set()
    for score,i,j,matrix,info in sorted(edges,key=lambda e:e[0],reverse=True):
        if root(i)!=root(j):parent[root(i)]=root(j);tree.add((i,j))
    # The first tabletop photograph can be disconnected from a well-supported
    # held-view cluster. Its arbitrary gauge is not evidence that its component
    # must be selected. Keep the largest measured connected component instead.
    included=largest_connected_component(parent,[len(c.points) for c in clouds]);indices={i:k for k,i in enumerate(included)}
    anchor=min(included)
    (out/'pairwise_diagnostics.json').write_text(json.dumps(dict(source=str(a.source),
        included=included,candidates=diagnostics,GT_used=False,API_calls=0),indent=2))
    if len(included)<2:raise ValueError('No connected overlapping view graph')
    graph=reg.PoseGraph()
    for i in included:graph.nodes.append(reg.PoseGraphNode(poses[i]))
    for _,i,j,matrix,info in edges:
        if i in indices and j in indices:graph.edges.append(reg.PoseGraphEdge(indices[i],indices[j],matrix,info,uncertain=(i,j) not in tree))
    reg.global_optimization(graph,reg.GlobalOptimizationLevenbergMarquardt(),reg.GlobalOptimizationConvergenceCriteria(),
        reg.GlobalOptimizationOption(max_correspondence_distance=.003,edge_prune_threshold=.25,preference_loop_closure=1.,reference_node=indices[anchor]))
    for i,k in indices.items():poses[i]=np.asarray(graph.nodes[k].pose)
    parameters=fusion_parameters(previous=report)
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=parameters['voxel_m'],sdf_trunc=parameters['sdf_trunc_m'],color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i in included:
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(images[i])),
            o3d.geometry.Image(np.ascontiguousarray(depths[i].astype(np.float32))),depth_scale=1,depth_trunc=4,convert_rgb_to_intensity=False)
        h,w=depths[i].shape;volume.integrate(rgbd,o3d.camera.PinholeCameraIntrinsic(w,h,*ks[i]),np.linalg.inv(poses[i]))
    mesh=volume.extract_triangle_mesh();o3d.io.write_triangle_mesh(str(out/'candidate.ply'),mesh)
    for path in a.source.glob('input_*.png'):shutil.copy2(path,out/path.name)
    shutil.copy2(a.source/'processed_depths.npz',out/'processed_depths.npz')
    report.update(T_reference_camera=[t.tolist() for t in poses],fused_view_ids=included,previous_fused_view_ids=report['fused_view_ids'],
        pose_graph_diagnostics=diagnostics,pose_graph_tree=[list(e) for e in sorted(tree)],pose_graph_reference_view=anchor,
        recovery_source='Joint measured-overlap pose graph, held-out pairwise support, no supplied camera pose',
        registration_verified=False,GT_used=False,API_calls=0,vertices=len(mesh.vertices),triangles=len(mesh.triangles),surface_fusion_parameters=parameters)
    report['pose_graph_variant']='geometry_coarse_colored_fine' if a.colored_fine else 'point_to_plane_geometry'
    report['offline_variant_only']=not a.online_candidate
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(fused_views=included,edges=len(edges),triangles=len(mesh.triangles))))


if __name__=='__main__':main()
