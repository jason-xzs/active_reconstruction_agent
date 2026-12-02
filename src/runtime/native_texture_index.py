"""Correct row-major UV indexing for the recorded BundleSDF compatibility patch."""
def bounded_uv_indices(uvs,width,height):
    import torch
    if width<1 or height<1 or uvs.ndim!=2 or uvs.shape[1]!=2:
        raise ValueError('Invalid texture dimensions or UV array')
    if not torch.isfinite(uvs).all():raise ValueError('Nonfinite projected texture UVs')
    pixels=torch.round(uvs).long()
    pixels[:,0].clamp_(0,width-1);pixels[:,1].clamp_(0,height-1)
    return pixels,pixels[:,1]*width+pixels[:,0]
