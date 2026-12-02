"""Explicit scope of our local integrations, distinct from native benchmarks."""
import hashlib
from pathlib import Path


def adaptation_manifest(method, root):
    root=Path(root)
    shared=dict(native_benchmark_reproduction=False,
        model_control='Selected current-account model; not necessarily the model from the source paper',
        input_adaptation='Multiple sensor RGB images with observation-estimated poses and metric scale; no known extrinsics or target CAD',
        preprocessing_cost='Shared segmentation and pose/scale preparation must be added to every dependent method',
        comparison_scope='Task-adapted system comparison. Dense RGB-D Ours versus RGB plus pose/scale is not an equal-information algorithm comparison.',
        historical_scope='These hashes describe this launch only; do not retroactively assign them to older runs.')
    if method=='viga':
        files=['src/policy/viga_adapter.py','scripts/blender_viga_render.py','prompts/reconstruction_shared.txt',
               'prompts/reconstruction_generator.txt','prompts/reconstruction_verifier.txt','prompts/reconstruction_solid_tools.txt']
        shared.update(retained='Pinned upstream generator/verifier run and memory update loops',
            algorithm_adaptations=['Custom reconstruction system prompts replace upstream prompts',
                'Verifier receives current paired RGB and gray geometry; generated claims are withheld',
                'Additional geometry/inspection tools, edit contracts and candidate acceptance checks',
                'Local Blender renderer uses observation-estimated cameras and portable exports'],
            label='VIGA, task-adapted implementation; not upstream algorithm with only a model swap')
    elif method=='procedura':
        files=['scripts/procedura_reconstruct.py','scripts/procedura_account_preload.ts','src/policy/procedura_account.py']
        shared.update(retained='Pinned upstream planning, incremental OpenSCAD generation, 3D feedback and paint pipeline',
            algorithm_adaptations=['Account transport appends sensor RGB context to upstream model requests',
                'Task brief and metric-size convention adapted to reconstruction of an observed rigid object',
                'Assembly-design mode is opt-in; default omits invented manufacturing mates',
                'Sensor reference replaces any generated reference-image stage; no articulation generation'],
            label='Procedura, task-adapted multiview reconstruction; not native paper benchmark')
    else:raise ValueError(method)
    shared['implementation_sha256']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    return shared
