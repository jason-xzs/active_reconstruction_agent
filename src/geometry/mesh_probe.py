"""Numerical first-hit probes of generated geometry; no target/reference reads."""
import hashlib
from pathlib import Path
import numpy as np


def probe_generated_surface(mesh_path, positions_m, toward_observer):
    import trimesh
    from geometry.model_ray_visibility import ModelRayVisibility
    positions=np.asarray(positions_m,float);direction=np.asarray(toward_observer,float)
    if positions.ndim!=2 or positions.shape[1]!=3 or not 1<=len(positions)<=32 or not np.isfinite(positions).all():
        raise ValueError('Need 1..32 finite metric query points')
    if direction.shape!=(3,) or not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-8:
        raise ValueError('Need a finite nonzero direction toward the observer')
    direction=direction/np.linalg.norm(direction)
    mesh_path=Path(mesh_path);mesh=trimesh.load(mesh_path,force='mesh',process=False)
    bounds=np.asarray(mesh.bounds);span=float(np.linalg.norm(bounds[1]-bounds[0]))
    if not np.isfinite(bounds).all() or span<=0:raise ValueError('Invalid generated mesh')
    if np.any(positions<bounds[0]-span) or np.any(positions>bounds[1]+span):
        raise ValueError('Query coordinates lie too far from the generated mesh')
    scene=ModelRayVisibility(mesh.vertices,mesh.faces,engine='embree')
    reach=4*span+.01;rows=[]
    for point in positions:
        origin=point+direction*reach
        distance=scene.first_hit_distance(origin,np.array([point-direction*reach]),extra_distance_m=0)[0]
        hit=origin-direction*distance if np.isfinite(distance) else None
        rows.append({'query_position_m':point.tolist(),'hit_position_m':hit.tolist() if hit is not None else None,
            'surface_coordinate_along_direction_mm':float(hit@direction*1000) if hit is not None else None})
    return {'mesh_sha256':hashlib.sha256(mesh_path.read_bytes()).hexdigest(),'toward_observer_unit':direction.tolist(),
        'probes':rows,'GT_read':False,'sensor_depth_used':False,'quality_pass':None,
        'scope':'Parallel first-hit rays into the CURRENT GENERATED mesh. A larger signed surface coordinate lies toward the requested observer. Compare a feature with adjacent reference surfaces to check relief direction. Query localization, target RGB interpretation, hidden surfaces and target dimensions remain unverified; a miss does not prove a through-hole.'}
