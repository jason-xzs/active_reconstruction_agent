import numpy as np
from geometry.metric_texture_atlas import metric_triangle_layout,triangle_tile_padding
from geometry.retained_texture_atlas import retained_metric_layout,retained_mixed_layout


def fixture():
    triangles=np.array([[[0,0,0],[.001,0,0],[0,.001,0]],
                        [[0,0,0],[.003,0,0],[0,.003,0]]])
    origins,tiles,size,_=metric_triangle_layout(triangles,.0001)
    uv=[]
    for origin,tile in zip(origins,tiles):
        pad=triangle_tile_padding(tile);lo=pad+.5;hi=tile-pad-.5
        uv.append((origin+np.array([[lo,lo],[hi,lo],[lo,hi]]))/size)
    return np.array(uv,dtype=np.float32),origins,tiles,size


def test_generated_layout_is_recognized_at_float32_precision():
    uv,origins,tiles,size=fixture()
    actual=retained_metric_layout(uv,size)
    assert actual is not None
    assert np.array_equal(actual[0],origins) and np.array_equal(actual[1],tiles)


def test_shared_uvs_and_mirrored_or_changed_uvs_require_fallback():
    uv,_,_,size=fixture()
    assert retained_metric_layout(np.concatenate([uv,uv[:1]]),size) is None
    assert retained_metric_layout(uv[:,[0,2,1]],size) is None
    uv[0,0,0]+=.01
    assert retained_metric_layout(uv,size) is None


def test_nonfinite_or_outside_atlas_requires_fallback():
    uv,_,_,size=fixture()
    assert retained_metric_layout(uv-1,size) is None
    uv[0,0,0]=np.nan
    assert retained_metric_layout(uv,size) is None


def mixed_fixture():
    # A generated metric tile, and one continuous square native-photo chart.
    metric=np.array([[[2.5,2.5],[5.5,2.5],[2.5,5.5]]])
    photo=np.array([[[32,32],[48,32],[32,48]],[[48,32],[48,48],[32,48]]])
    return np.concatenate([metric,photo])/128


def test_native_photo_chart_shared_edge_can_retain_original_atlas():
    uv=mixed_fixture();layout=retained_mixed_layout(uv,128)
    assert layout is not None and layout['photo_triangles']==2
    assert layout['metric_mask'].tolist()==[True,False,False]
    assert retained_metric_layout(uv,128) is None


def test_mixed_atlas_rejects_overlap_even_below_one_pixel():
    uv=mixed_fixture()
    assert retained_mixed_layout(np.concatenate([uv,uv[1:2]]),128) is None
    uv[2]-=.0001
    assert retained_mixed_layout(uv,128) is None


def test_mixed_atlas_rejects_metric_gutter_collision_and_degenerate_uv():
    uv=mixed_fixture();uv[1:]-=28/128
    assert retained_mixed_layout(uv,128) is None
    uv=mixed_fixture();uv[2,2]=uv[2,1]
    assert retained_mixed_layout(uv,128) is None


def test_overlapping_photo_faces_get_disjoint_tiles_without_moving_other_uvs():
    uv=mixed_fixture()
    uv=np.concatenate([uv,uv[1:2]])
    before=uv.copy()
    layout=retained_mixed_layout(uv,128,isolate_overlaps=True)
    assert layout is not None and layout['isolated_overlap_faces']==2
    assert np.array_equal(before,uv)
    target=layout['destination_uvs']
    assert np.array_equal(target[[0,2]],uv[[0,2]])
    assert retained_mixed_layout(target,128) is not None
