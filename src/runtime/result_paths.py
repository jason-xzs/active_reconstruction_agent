"""Locate retained results after user-requested archival, without rerunning jobs."""
import json
from pathlib import Path

OUTPUTS=Path(__file__).resolve().parents[2]/'outputs'


def resolve_artifact(path, root=OUTPUTS.parent):
    """Resolve one existing artifact through the archive's prefix map.

    Curated files win over history. Frozen manifests are not rewritten; resolve
    their paths at read time. External paths never match project-relative keys.
    """
    root=Path(root).resolve();path=Path(path)
    if not path.is_absolute():path=root/path
    path=path.resolve()
    if path.exists():return path
    try:relative=path.relative_to(root)
    except ValueError:return path
    index=root/'archive/locations.json'
    if not index.is_file():return path
    locations=json.loads(index.read_text())['locations']
    for old,new in sorted(locations.items(),key=lambda item:len(Path(item[0]).parts),reverse=True):
        try:tail=relative.relative_to(old)
        except ValueError:continue
        candidate=(root/new/tail).resolve()
        if not candidate.is_relative_to(root/'archive'):
            raise ValueError('Archive mapping escapes archive directory')
        if candidate.exists():return candidate
    return path


def resolve_sensor_path(path, base, root=OUTPUTS.parent):
    """Read run-relative, legacy project-relative, or absolute sensor paths.

    Older recordings already include the run directory in relative paths.
    Prefer a file local to the recording, then the project/archive location;
    never depend on the caller's working directory.
    """
    path=Path(path)
    if path.is_absolute():return resolve_artifact(path,root)
    local=resolve_artifact(Path(base)/path,root)
    if local.exists():return local
    project=resolve_artifact(path,root)
    return project if project.exists() else local


def resolve_record_paths(record, base, root=OUTPUTS.parent):
    """Resolve only declared sensor paths, leaving data and frozen files intact."""
    result=dict(record)
    for key in ('rgb','depth_npy','mask_npy','illumination_json','lighting_json'):
        if result.get(key):
            result[key]=str(resolve_sensor_path(result[key],base,root))
    if isinstance(result.get('surface_illumination'),dict) and result['surface_illumination'].get('field'):
        result['surface_illumination']=dict(result['surface_illumination'])
        result['surface_illumination']['field']=str(resolve_sensor_path(result['surface_illumination']['field'],base,root))
    return result


def resolve_result(path, outputs=OUTPUTS):
    outputs=Path(outputs).resolve();path=Path(path)
    if not path.is_absolute():path=outputs/path
    resolved=resolve_artifact(path,outputs.parent)
    if resolved.exists():return resolved
    try:relative=path.relative_to(outputs)
    except ValueError:return path
    if not relative.parts or relative.parts[0].startswith('_'):return path
    for group in ('runs','failures'):
        archived=resolve_artifact(outputs/'_archive'/group/relative,outputs.parent)
        if archived.exists():return archived
    return path
