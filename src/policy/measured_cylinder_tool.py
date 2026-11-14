"""Read-only cylinder evidence for an Agent-selected current object."""
import hashlib
import json
from pathlib import Path
from geometry.measured_cylinder import fit_measured_cylinder
from policy.measured_plane_tool import measured_group_points


def inspect_measured_cylinder(output,calibration,object_name):
    points,path,archive=measured_group_points(output,calibration,object_name)
    report=fit_measured_cylinder(points)
    report.update(object_name=object_name,GT_read=False,API_calls=0,asset_changed=False,
        measured_points_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        current_geometry_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        instruction='Use only if photos support a smooth exposed cylindrical surface. Prefer bounded radial correction of nearby lateral vertices; preserve actual joints, endpoints, open boundaries, materials and other parts. Use safe_displace(obj, coordinates, max_displacement_m=..., preserve_open_boundaries=True) for an interior lateral correction: feathering only at measured axial endpoints does not protect all open interfaces with other groups. The support range is NOT a complete part length. Execute and independently review any edit; this fit is not asset acceptance.')
    folder=Path(output)/'measured_cylinders';folder.mkdir(exist_ok=True)
    token=hashlib.sha256(object_name.encode()).hexdigest()[:12]
    (folder/(token+'_'+report['current_geometry_sha256'][:12]+'.json')).write_text(json.dumps(report,indent=2))
    return {'text':[json.dumps(report)]}
