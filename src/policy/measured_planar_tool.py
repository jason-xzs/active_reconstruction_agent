"""Stage an Agent-selected measured plane edit for explicit execution."""
import hashlib,json
from pathlib import Path
import numpy as np


def plan_measured_planar_edit(output,calibration,contract,object_name,plane_ids):
    from geometry.local_surface import load_editable_object
    from geometry.measured_planar_edit import planar_projection
    from policy.measured_plane_tool import inspect_measured_planes
    out=Path(output)
    if contract.get('stage')!='geometry':raise ValueError('Planar editing needs the current geometry contract')
    if (not isinstance(plane_ids,list) or not plane_ids or len(plane_ids)>12
            or any(type(i) is not int or i<0 for i in plane_ids) or len(set(plane_ids))!=len(plane_ids)):
        raise ValueError('Choose unique plane IDs from the measured-plane inspection')
    vertices,faces,row=load_editable_object(out,object_name)
    evidence=json.loads(inspect_measured_planes(out,calibration,object_name)['text'][0])
    available={p['plane_id']:p for p in evidence['planes']}
    if not set(plane_ids)<=set(available):raise ValueError('Unknown measured plane ID')
    matrix=np.asarray(row['matrix_world']);world=vertices@matrix[:3,:3].T+matrix[:3,3]
    equations=[available[i]['plane_equation_n_dot_x_plus_d_equals_zero'] for i in plane_ids]
    proposed,report=planar_projection(world,faces,equations)
    if not report['vertices_changed']:raise ValueError('No supported interior vertices for this bounded plane edit')
    inverse=np.linalg.inv(matrix);local=proposed@inverse[:3,:3].T+inverse[:3,3]
    # Avoid numerical coordinate changes at explicitly locked/unaffected sites.
    untouched=(proposed==world).all(1);local[untouched]=vertices[untouched]
    binding=dict(object_name=object_name,plane_ids=plane_ids,source_scene_sha256=row['scene_sha256'],
        measured_points_sha256=evidence['measured_points_sha256'],geometry_sha256=evidence['current_geometry_sha256'])
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:20]
    folder=out/'measured_planar_edits';folder.mkdir(exist_ok=True);path=folder/(key+'.npz')
    np.savez_compressed(path,source_vertices=vertices,vertices=local,faces=faces,matrix_world=matrix)
    plan=dict(**binding,**report,path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ready=True,GT_read=False,API_calls=0,asset_changed=False,quality_accepted=False,
        code=f'apply_measured_planar_edit({key!r})',
        instruction='Execute the returned code, then review the result. This locks shared open boundaries and preserves topology. Nearby closed creases can move to supported measured-plane intersections within 0.75 mm. It does not replace the part by an estimated box or fill hidden surfaces. Subsequent depth, silhouette, topology and visual checks remain required.')
    (folder/(key+'.json')).write_text(json.dumps(plan,indent=2))
    calibration.setdefault('measured_planar_edits',{})[key]=plan
    (out/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
    return {'text':[json.dumps(plan)]}
