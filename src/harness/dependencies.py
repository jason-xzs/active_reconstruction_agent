"""Check shared local tool files before starting a model-controlled episode."""
import json
import os
from pathlib import Path
from project_paths import ROOT, WORKSPACE


def verify_local_backends(workspace=None, source=None):
    workspace=Path(workspace) if workspace is not None else WORKSPACE
    source=Path(source) if source is not None else ROOT
    cfg=json.loads((source/'configs/perception_models.json').read_text())
    paths={
        'SAM weights':workspace/'code/active_reconstruction_agent'/cfg['checkpoint'],
        'SAM executor':Path(cfg['sam2_root'])/'sam2/build_sam.py',
        'DA3 configuration':workspace/'omnisugar/models/DA3-LARGE/config.json',
        'DA3 weights':workspace/'omnisugar/models/DA3-LARGE/model.safetensors',
        'Blender':workspace/'omnisugar/software/blender-4.5.3-linux-x64/blender',
        'tool Python':workspace/'omnisugar/envs/viga/bin/python',
    }
    missing=[name+': '+str(path) for name,path in paths.items()
        if not path.is_file() or path.stat().st_size==0]
    for name in ('Blender','tool Python'):
        if paths[name].is_file() and not os.access(paths[name],os.X_OK):missing.append(name+' is not executable')
    if missing:raise FileNotFoundError('Local reconstruction dependencies unavailable before model invocation: '+'; '.join(missing))
    return dict(shared_workspace=str(workspace),files={name:str(path.resolve()) for name,path in paths.items()},
        perception_device=os.getenv('PERCEPTION_DEVICE','cuda:3'),model_requests=0,
        scope='File availability and executable permissions; not a GPU inference or quality test.')
