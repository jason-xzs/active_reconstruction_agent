import numpy as np
from geometry.completion_diagnostics import completion_criteria,unsupported_completion_regions


def test_inferred_fraction_does_not_become_a_new_gate():
    r=dict(watertight=True,winding_consistent=True,candidate_accepted=True,
        inferred_surface_fraction=.7,inference_beyond_limit_fraction=.0005,
        recorded_depth_mean_before_m=.001,recorded_depth_mean_after_m=.00101,
        recorded_depth_p95_before_m=.002,recorded_depth_p95_after_m=.0021,
        original_surface_to_completion_p95_m=.0005,
        free_space_conflict_before=0.,free_space_conflict_after=0.)
    d=completion_criteria(r)
    assert d['failed_criteria']==[] and d['unrecorded_criteria']==[]
    r['inference_beyond_limit_fraction']=.001
    assert completion_criteria(r)['failed_criteria']==['fraction_beyond_maximum_inference_distance']
    assert r['candidate_accepted'] is True  # explanation never mutates a verdict


def test_legacy_missing_metadata_is_unknown_not_passed():
    d=completion_criteria({'candidate_accepted':False,'watertight':True})
    assert 'consistent_winding' in d['unrecorded_criteria']
    assert d['original_candidate_accepted'] is False and not d['acceptance_changed']


def test_separated_unsupported_regions_localized_without_changing_samples():
    p=np.array([[0,0,0],[.001,0,0],[.02,0,0],[.021,0,0],[.1,0,0]])
    before=p.copy();d=np.array([.007,.008,.009,.007,.0002]);free=np.zeros(5,bool)
    r=unsupported_completion_regions(p,d,free,.006)
    assert r['total_sampled_regions']==2
    assert sorted(x['samples'] for x in r['regions'])==[2,2]
    assert all(x['reason']=='beyond_inference_distance' for x in r['regions'])
    np.testing.assert_array_equal(p,before)


def test_mesh_distance_is_distinguished_from_recorded_depth_support():
    p=np.array([[0,0,0],[.001,0,0],[.02,0,0]])
    r=unsupported_completion_regions(p,np.full(3,.007),np.zeros(3,bool),.006,
        recorded_points=np.array([[0,0,.0001],[.001,0,.0001]]))
    supported,unknown=r['regions']
    assert supported['recorded_depth_support']['fraction_within_2mm']==1.
    assert unknown['recorded_depth_support']['fraction_within_2mm']==0.
    assert not r['quality_accepted'] and not r['GT_read']
