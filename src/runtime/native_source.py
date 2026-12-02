"""Create a recorded BundleSDF source overlay without modifying upstream files."""
import hashlib,json,shutil
from pathlib import Path


def prepare_bundlesdf_source(upstream,output):
    upstream=Path(upstream).resolve();output=Path(output).resolve()
    original=(upstream/'nerf_runner.py').read_text()
    replacements=[
        ('      uvs = torch.round(uvs).long()\n      uvs_flat = uvs[:,1]*(W-1) + uvs[:,0]',
         '      from runtime.native_texture_index import bounded_uv_indices\n      uvs, uvs_flat = bounded_uv_indices(uvs, W, H)'),
        ('      uvs_unique = torch.stack((uvs_flat_unique%(W-1), uvs_flat_unique//(W-1)), dim=-1).reshape(-1,2)',
         '      uvs_unique = torch.stack((uvs_flat_unique%W, uvs_flat_unique//W), dim=-1).reshape(-1,2)')]
    updated=original
    for before,after in replacements:
        if updated.count(before)!=1:raise ValueError('BundleSDF source changed: texture-index patch needs explicit review')
        updated=updated.replace(before,after)
    output.mkdir(parents=True,exist_ok=False)
    for child in upstream.iterdir():
        if child.name in ('.git','__pycache__'):continue
        target=output/child.name
        if child.is_file() and child.suffix=='.py':shutil.copy2(child,target)
        else:target.symlink_to(child,target_is_directory=child.is_dir())
    (output/'nerf_runner.py').write_text(updated)
    digest=lambda value:hashlib.sha256(value).hexdigest()
    helper=Path(__file__).with_name('native_texture_index.py')
    report=dict(upstream=str(upstream),private_source=str(output),original_sha256=digest(original.encode()),
        patched_sha256=digest(updated.encode()),texture_index_helper_sha256=digest(helper.read_bytes()),
        upstream_unchanged=True,changes='Bound finite UV texels; use texture width, not width minus one, as row stride',
        training_or_geometry_parameters_changed=False)
    (output/'compatibility.json').write_text(json.dumps(report,indent=2))
    return output
