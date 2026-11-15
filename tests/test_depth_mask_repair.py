import numpy as np
from sensing.depth_mask_repair import restore_supported_holes


def scene():
    mask=np.zeros((50,50),bool);mask[5:45,5:45]=True;mask[20:30,20:30]=False
    depth=np.full(mask.shape,.3);return mask,depth


def test_colour_patch_with_measured_raised_depth_is_preserved():
    mask,depth=scene();depth[20:30,20:30]=.29
    result,report=restore_supported_holes(mask,depth)
    assert result[20:30,20:30].all() and report['added_pixels']==100
    assert not result[:5].any() and not report['depth_invented']


def test_real_aperture_invalid_depth_and_open_limb_gap_are_not_closed():
    for value in (.36,0.,float('nan'),.20):
        mask,depth=scene();depth[20:30,20:30]=value
        result,report=restore_supported_holes(mask,depth)
        assert np.array_equal(result,mask) and report['added_pixels']==0
    mask,depth=scene();mask[:30,24:26]=False
    result,report=restore_supported_holes(mask,depth)
    assert np.array_equal(result,mask)


def test_large_hole_remains_ambiguous():
    mask,depth=scene();mask[10:40,10:40]=False
    result,report=restore_supported_holes(mask,depth)
    assert np.array_equal(result,mask)
