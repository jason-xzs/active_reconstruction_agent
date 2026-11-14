"""Image-space capture checks, independent of target truth or estimated pose."""


def rejection_reason(mask):
    if mask.sum() < 80:
        return 'target_segmentation_empty_or_insufficient'
    if mask.mean() > .65:
        return 'target_mask_exceeds_capture_area'
    if any((mask[0].any(), mask[-1].any(), mask[:, 0].any(), mask[:, -1].any())):
        return 'target_mask_touches_image_boundary'
    return None
