"""Oriented RGB stereo surface fusion with observed silhouette bounds.

All geometry inputs are acquired RGB correspondences, predicted masks and
calibrated/visually estimated poses. No reference asset or sensor depth is read.
"""
from project_paths import WORKSPACE
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(WORKSPACE/'omnisugar/software/geometry-deps'))
import cv2,numpy as np,trimesh
from scipy.spatial import cKDTree
from sensing.vision_geometry import transform
from sensing.clean_reference_selection import poisson_clean_constraints


def reconstruct_poisson(source,mvs,out,voxel=.0005,octree_depth=10,clip_silhouette=True,part_fits=()):
    source=Path(source).resolve();mvs=Path(mvs).resolve();out=Path(out).resolve()
    part_fits=[Path(p).resolve() for p in part_fits]
    protocol=json.loads((mvs/'protocol.json').read_text())
    if protocol.get('GT_used_for_generation') is not False or protocol.get('sensor_depth_used') is not False or protocol.get('learned_depth_used'):raise ValueError('Need oriented classical RGB stereo evidence')
    if protocol['source_observations_sha256']!=hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest():raise ValueError('MVS source changed')
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    cloud=trimesh.load(mvs/'fused.ply',process=False);raw=cloud.metadata['_ply_raw']['vertex']['data'];all_xyz=np.c_[raw['x'],raw['y'],raw['z']]
    target=np.load(mvs/'target_points.npz')['xyz'];dist,ids=cKDTree(all_xyz).query(target)
    if np.max(dist)>1e-6:raise ValueError('Target points do not match the oriented fusion')
    xyz=all_xyz[ids];normals=np.c_[raw['nx'],raw['ny'],raw['nz']][ids];colors=np.c_[raw['red'],raw['green'],raw['blue']][ids]
    keys={tuple(k) for k in json.loads((source/'snapshot.json').read_text())['clean_reference_keys']}
    records=[json.loads(x) for x in (source/'observations.jsonl').read_text().splitlines()]
    keep=np.isfinite(xyz).all(axis=1)&np.isfinite(normals).all(axis=1);checks=[]
    constraints,rejected=poisson_clean_constraints(records,keys)
    if len(constraints)<2:raise ValueError('Need two valid full silhouettes for bounded RGB Poisson')
    for r,raw_mask in constraints:
        mask=cv2.dilate(raw_mask.astype(np.uint8),np.ones((5,5),np.uint8));h,w=mask.shape
        t=np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        pc=(xyz-t[:3,3])@t[:3,:3];fx,fy,cx,cy=r['intrinsics'];xy=np.rint(pc[:,:2]/np.maximum(pc[:,2,None],1e-6)*[fx,fy]+[cx,cy]).astype(int)
        visible=(pc[:,2]>.01)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);valid=np.flatnonzero(visible);visible[valid]&=mask[xy[valid,1],xy[valid,0]]>0
        keep&=visible;checks.append({'step':r['step'],'camera':r['camera'],
            'mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest(),
            'mask_area_pixels':int(raw_mask.sum()),'remaining_correspondence_points':int(keep.sum())})
    xyz,normals,colors=xyz[keep],normals[keep],colors[keep]
    _,inverse=np.unique(np.floor(xyz/voxel).astype(int),axis=0,return_inverse=True);count=np.bincount(inverse)
    average=lambda values:np.column_stack([np.bincount(inverse,weights=values[:,i])/count for i in range(3)])
    xyz,normals,colors=average(xyz),average(normals),average(colors);length=np.linalg.norm(normals,axis=1);valid=length>.2
    xyz,normals,colors=xyz[valid],normals[valid]/length[valid,None],colors[valid]
    if len(xyz)<500:raise ValueError('Insufficient consistent oriented RGB samples')
    point_file=out/'oriented_points.ply'
    with point_file.open('w') as stream:
        stream.write('ply\nformat ascii 1.0\nelement vertex '+str(len(xyz))+'\n'+''.join('property float '+v+'\n' for v in ('x','y','z','nx','ny','nz'))+''.join('property uchar '+v+'\n' for v in ('red','green','blue'))+'end_header\n')
        np.savetxt(stream,np.c_[xyz,normals,colors.round()],fmt=['%.8g']*6+['%d']*3)
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/pycolmap-cuda12'));import pycolmap
    options=pycolmap.PoissonMeshingOptions();options.depth=octree_depth;options.trim=0;options.num_threads=4
    pycolmap.poisson_meshing(str(point_file),str(out/'poisson_raw.ply'),options)
    mesh=trimesh.load(out/'poisson_raw.ply',force='mesh',process=False)
    if not len(mesh.faces):raise ValueError('Poisson produced no surface')
    if mesh.volume<0:mesh.invert()
    regularization=None
    if clip_silhouette:
        # Poisson extrapolates near unsupported boundaries. The calibrated
        # clean visual hull supplies an observed outer bound, never GT shape.
        from geometry.rgb_visual_hull import reconstruct
        sys.path.insert(0,str(WORKSPACE/'omnisugar/software/geometry-deps'))
        import manifold3d
        hull,_,hull_evidence=reconstruct(source,part_fits=part_fits)
        before={'vertices':len(mesh.vertices),'faces':len(mesh.faces),'extents_m':mesh.extents.tolist()}
        boundary_repair=None
        if not mesh.is_volume:
            from geometry.rgb_mesh_boundary import close_external_planar_boundaries
            mesh,boundary_repair=close_external_planar_boundaries(mesh,hull.bounds,margin=2*voxel)
        local_parts=[]
        for fit in hull_evidence.get('RGB_fitted_local_parts',[]):
            part=trimesh.creation.icosphere(subdivisions=4)
            part.vertices=(part.vertices*np.array(fit['radii_m']))@np.array(fit['rotation_part_to_object']).T+fit['center_object_m']
            local_parts.append(part)
        # Avoid trimesh's boolean return wrapper: its automatic coordinate
        # merging can destroy valid Manifold topology at near-coincident seams.
        def native(m):
            return manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.asarray(m.vertices,dtype=np.float64),
                tri_verts=np.asarray(m.faces,dtype=np.uint64)))
        solid=native(mesh)
        for part in local_parts:solid=solid+native(part)
        solid=(solid^native(hull)).simplify(voxel/20)
        if solid.status()!=manifold3d.Error.NoError:raise ValueError('Invalid RGB-bounded surface topology')
        data=solid.to_mesh64()
        mesh=trimesh.Trimesh(np.asarray(data.vert_properties)[:,:3],np.asarray(data.tri_verts),process=False)
        if not len(mesh.faces):raise ValueError('Poisson surface and RGB silhouette hull have no intersection')
        regularization={'method':'Poisson union RGB-validated local convex parts, intersect calibrated clean silhouette hull',
            'GT_used':False,'raw_poisson':before,'external_boundary_repair':boundary_repair,
            'hull_evidence':hull_evidence,'part_fit_paths':[str(p.resolve()) for p in part_fits]}
    report={'framework':'RGB oriented-point Poisson diagnostic','episode_status':'completed','sensor_mode':'rgb','GT_used_for_generation':False,'sensor_depth_used':False,
        'source':str(source),'mvs':str(mvs),'input_target_points':len(target),'silhouette_consistent_points':int(keep.sum()),'voxel_averaged_oriented_points':len(xyz),
        'voxel_m':voxel,'poisson_options':options.todict(),'clean_silhouette_checks':checks,
        'rejected_clean_silhouette_candidates':rejected,'elapsed_s':time.monotonic()-started,
        'regularization':regularization,'quality_status':'unreviewed','quality_pass':False,'api_calls':0,
        'limitations':'Poisson may close unseen regions. A closed mesh is not observed completeness. Explicit local priors, if used, are recorded in regularization.'}
    return mesh,report
