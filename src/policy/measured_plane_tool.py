"""Measured RGB-D plane proposals for an Agent-selected current mesh region."""
import hashlib,json
from pathlib import Path
import numpy as np


def measured_group_points(output,calibration,object_name):
    """Measured points near a named current group; no CAD membership labels."""
    import trimesh
    out=Path(output);path=out/'measurement_points.npz';archive=out/'editable_geometry.npz'
    if not calibration.get('measurement_mesh',{}).get('sensor_depth_used') or not calibration.get('measured_completion_observations'):
        raise ValueError('This tool requires registered RGB-D evidence')
    with np.load(path,allow_pickle=False) as d:points=np.asarray(d['xyz'],float)
    with np.load(archive,allow_pickle=False) as d:
        rows=json.loads(str(d['manifest']))['objects'];row=next((r for r in rows if r['name']==object_name),None)
        if row is None:raise ValueError('Select an exact current mesh object name')
        prefix=row['array_prefix'];matrix=np.asarray(row['matrix_world'])
        vertices=d[prefix+'_vertices']@matrix[:3,:3].T+matrix[:3,3];faces=d[prefix+'_faces'].copy()
    if not len(vertices) or not len(faces):raise ValueError('Cannot inspect an empty group')
    # Proximity locates the requested current group; it never reads CAD labels.
    near=np.isfinite(points).all(1)&(points>=vertices.min(0)-.002).all(1)&(points<=vertices.max(0)+.002).all(1)
    points=points[near]
    if len(points)>20000:points=points[np.random.default_rng(29).choice(len(points),20000,replace=False)]
    mesh=trimesh.Trimesh(vertices,faces,process=False);retained=[]
    for start in range(0,len(points),512):
        sample=points[start:start+512];distance=trimesh.proximity.closest_point(mesh,sample)[1]
        retained.append(sample[distance<.0015])
    points=np.concatenate(retained) if retained else np.empty((0,3))
    return points,path,archive


def inspect_measured_planes(output,calibration,object_name):
    from geometry.rgb_plane_evidence import fit_planes
    out=Path(output);points,path,archive=measured_group_points(output,calibration,object_name)
    # Direct registered depth can support thin plate side faces that the
    # conservative RGB-only eight-millimetre span rule intentionally excludes.
    report=fit_planes(points,threshold=.0003,max_planes=12,min_fraction=.01,
        minimum_inplane_span_m=.001)
    for plane in report['planes']:
        xyz=np.array([plane['point_object_m'],*plane['support_rectangle_object_m']]);projections=[]
        for view in calibration['views']:
            pc=(xyz-np.asarray(view['camera_position_object']))@np.asarray(view['camera_rotation_ros_to_object'])
            if (pc[:,2]<=.005).any():continue
            k=np.asarray(view['intrinsics']);uv=pc[:,:2]/pc[:,2,None]*k[:2]+k[2:]
            projections.append(dict(view_id=view['id'],center_xy_pixels=uv[0].tolist(),support_rectangle_xy_pixels=uv[1:].tolist()))
        plane['calibrated_projections']=projections
    report.update(object_name=object_name,sensor_depth_used=True,GT_read=False,API_calls=0,
        measured_points_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        current_geometry_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        scope='Registered depth points near the requested CURRENT group, not noisy mesh-vertex PCA. '
              'RANSAC planes are conditional hypotheses; image evidence must establish a planar manufactured surface. '
              'Support rectangles are not part outlines, and covered joints/thickness remain uncertain. No geometry changed.')
    folder=out/'measured_planes';folder.mkdir(exist_ok=True)
    token=hashlib.sha256(object_name.encode()).hexdigest()[:12]
    (folder/(token+'_'+report['current_geometry_sha256'][:12]+'.json')).write_text(json.dumps(report,indent=2))
    return {'text':[json.dumps(report)]}
