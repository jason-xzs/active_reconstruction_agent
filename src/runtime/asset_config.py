"""Portable single-object descriptions for the tabletop simulator."""
import json,math,re
from pathlib import Path


def load_asset(path):
    path=Path(path).resolve();data=json.loads(path.read_text())
    if data.get('schema_version')!=1 or not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}',data.get('name','')):
        raise ValueError('Asset needs schema_version=1 and a simple lowercase name')
    for key in ('urdf','reference_mesh'):
        value=Path(data[key]);value=value if value.is_absolute() else path.parent/value
        if not value.is_file():raise ValueError('Missing asset file: '+key)
        data[key]=str(value.resolve())
    for key in ('scale','mass_kg'):
        if not isinstance(data[key],(float,int)) or not math.isfinite(data[key]) or data[key]<=0:raise ValueError('Invalid '+key)
    p=data['position_m']
    if len(p)!=3 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in p):raise ValueError('Invalid placement')
    if abs(p[0])>.18 or abs(p[1])>.18 or not .75<p[2]<1.0:raise ValueError('Placement outside this tabletop demo workspace')
    data['config_path']=str(path)
    return data
