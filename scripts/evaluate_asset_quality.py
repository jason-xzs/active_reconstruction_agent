"""Offline surface/topology and original-vs-reconstruction render diagnostics."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from skimage.metrics import structural_similarity
from evaluation.mesh_topology import inspect_topology,component_count


def quality(run):
    meshes={name:trimesh.load(run/file,force='mesh',process=False) for name,file in [('pred','mesh.ply'),('gt','gt_mesh.ply')]}
    topology={};topology_diagnostics={}
    for name,mesh in meshes.items():
        topology_diagnostics[name]=inspect_topology(mesh)
        mesh.merge_vertices(merge_tex=True,merge_norm=True)
        _,counts=np.unique(mesh.edges_unique_inverse,return_counts=True)
        topology[name]={'vertices_after_uv_seam_merge':len(mesh.vertices),'faces':len(mesh.faces),
            'watertight':bool(mesh.is_watertight),'winding_consistent':bool(mesh.is_winding_consistent),
            'boundary_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum()),
            'degenerate_faces':int((mesh.area_faces<1e-14).sum()),'euler_number':int(mesh.euler_number),
            'connected_components':component_count(mesh),
            'extents_mm':(mesh.extents*1000).tolist(),'surface_area_cm2':float(mesh.area*1e4)}
    volume={'voxel_pitch_mm':1.,'status':'not_computed_open_or_inconsistent_mesh'}
    grid_sizes=[int(np.prod(np.ceil(m.extents/.001)+3)) for m in meshes.values()]
    if max(grid_sizes)>10_000_000:
        volume.update(status='not_computed_grid_budget',estimated_bbox_cells=grid_sizes,max_cells=10_000_000)
    elif all(m.is_watertight and m.is_winding_consistent for m in meshes.values()):
        occupancy=[{tuple(p) for p in np.rint(m.voxelized(.001).fill().points/.001).astype(int)} for m in meshes.values()]
        volume.update(status='computed',iou=len(occupancy[0]&occupancy[1])/len(occupancy[0]|occupancy[1]),
            protocol='1 mm globally aligned voxels, surface voxelization then interior fill; includes voxel discretization error')
    views=[]
    for file in sorted((run/'comparison_frames').glob('original_*.png')):
        pred=file.with_name(file.name.replace('original_','reconstructed_'))
        if not pred.exists():continue
        a=np.asarray(Image.open(file).convert('RGBA')).astype(float)/255
        b=np.asarray(Image.open(pred).convert('RGBA')).astype(float)/255
        am=a[:,:,3]>.5;bm=b[:,:,3]>.5;mask=am|bm
        # Composite over the same white background; score only union foreground.
        ar=a[:,:,:3]*a[:,:,3:]+1-a[:,:,3:];br=b[:,:,:3]*b[:,:,3:]+1-b[:,:,3:]
        mse=np.mean((ar[mask]-br[mask])**2)
        _,ssim=structural_similarity(ar,br,channel_axis=2,data_range=1.,full=True)
        views.append({'view':file.stem.removeprefix('original_'),'silhouette_iou':float((am&bm).sum()/max(mask.sum(),1)),
            'union_mask_psnr_db':float(-10*np.log10(max(mse,1e-12))),'union_mask_ssim':float(ssim[mask].mean())})
    camera_path=run/'comparison_frames/protocol.json'
    camera_protocol=json.loads(camera_path.read_text()) if camera_path.exists() else {'camera_fit':'unknown'}
    result={'topology':topology,'topology_numerical_cleanup':topology_diagnostics,'voxel_volume':volume,
        'quality_dimensions':{
            'geometry':{'metric_file':'triangle_surface_metrics.json',
                'signed_axis_extent_error_mm':(meshes['pred'].extents*1000-meshes['gt'].extents*1000).tolist(),
                'scope':'Global surface distances and fixed-frame dimensions; not a certificate for every local feature.'},
            'appearance':{'metric_file':'lpips.json','scope':'Report separately from geometry. Render colour includes illumination and is not intrinsic material/albedo.'},
            'part_structure':{'status':'not_evaluated','scope':'Connected mesh components are not semantic parts. Part identity, boundaries and editability require separate annotations/tests.'},
            'autonomous_system':{'status':'not_evaluated_by_asset_test'},
            'overall_acceptance':'No aggregate pass/fail is inferred from these diagnostics. Use a predeclared task protocol and separately report each dimension.'},
        'canonical_render_comparison':{'protocol':'Offline original-asset texture vs observed-RGB mesh, identical camera and white compositing, union foreground masks. These canonical views are never fed to the agent. Lit reconstruction RGB versus source texture is not albedo error. NOT directly comparable with input-view PSNR/SSIM.',
            'camera_protocol':camera_protocol,
            'views':views,'mean':{k:float(np.mean([v[k] for v in views])) for k in ('silhouette_iou','union_mask_psnr_db','union_mask_ssim')} if views else None}}
    (run/'asset_quality.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    quality(parser.parse_args().run)
