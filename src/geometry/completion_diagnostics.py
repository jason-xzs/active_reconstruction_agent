"""Explain existing completion limits; never alter or promote a proposal."""
import numpy as np


def completion_criteria(report):
    checks=[]
    def maximum(name,value,limit,strict=False):
        if value is None:
            checks.append(dict(name=name,value=None,limit=float(limit),comparison='<' if strict else '<=',passed=None));return
        checks.append(dict(name=name,value=float(value),limit=float(limit),
            comparison='<' if strict else '<=',passed=bool(value<limit if strict else value<=limit)))
    for name,key in [('watertight','watertight'),('consistent_winding','winding_consistent')]:
        checks.append(dict(name=name,value=report.get(key),passed=report.get(key)))
    def delta(after,before):
        return report[after]-report[before] if report.get(after) is not None and report.get(before) is not None else None
    maximum('recorded_depth_mean_regression_m',delta('recorded_depth_mean_after_m','recorded_depth_mean_before_m'),.00005)
    maximum('recorded_depth_p95_regression_m',delta('recorded_depth_p95_after_m','recorded_depth_p95_before_m'),.00015)
    maximum('original_surface_to_completion_p95_m',report.get('original_surface_to_completion_p95_m'),.00075,True)
    maximum('fraction_beyond_maximum_inference_distance',report.get('inference_beyond_limit_fraction'),.001,True)
    maximum('free_space_conflict_increase',delta('free_space_conflict_after','free_space_conflict_before'),.001)
    return dict(checks=checks,failed_criteria=[c['name'] for c in checks if c['passed'] is False],
        unrecorded_criteria=[c['name'] for c in checks if c['passed'] is None],
        original_candidate_accepted=report.get('candidate_accepted'),acceptance_changed=False,
        note='inferred_surface_fraction is descriptive, NOT an acceptance threshold. '
             'A failed global prior can be a wrong operation or insufficient measurements; inspect the localized candidate regions before deciding. '
             'Missing legacy winding metadata stays unknown.')


def unsupported_completion_regions(points,distance,free_space,maximum_distance_m,max_regions=6,recorded_points=None):
    """Connected sampled regions of a rejected prior, NOT missing-part truth."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    points=np.asarray(points,float);distance=np.asarray(distance,float);free_space=np.asarray(free_space,bool)
    if (points.ndim!=2 or points.shape[1]!=3 or distance.shape!=(len(points),)
            or free_space.shape!=(len(points),) or not np.isfinite(points).all()
            or not np.isfinite(distance).all() or not 0<maximum_distance_m<=.01):
        raise ValueError('Expected finite generated completion samples and existing inference bound')
    tree=None
    if recorded_points is not None:
        recorded_points=np.asarray(recorded_points,float)
        if recorded_points.ndim!=2 or recorded_points.shape[1]!=3 or not np.isfinite(recorded_points).all():
            raise ValueError('Recorded points must be finite object-frame measurements')
        if len(recorded_points):tree=cKDTree(recorded_points)
    result=[];total=0
    for reason,mask in [('beyond_inference_distance',distance>maximum_distance_m),('measured_free_space_conflict',free_space)]:
        ids=np.flatnonzero(mask)
        if not len(ids):continue
        # The existing metric inference bound sets neighborhood scale; this
        # affects diagnostic grouping only, never acceptance or geometry.
        pairs=cKDTree(points[ids]).query_pairs(maximum_distance_m,output_type='ndarray')
        graph=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(ids),len(ids)))
        count,labels=connected_components(graph,directed=False);total+=count
        for label in range(count):
            selected=ids[labels==label];p=points[selected]
            region=dict(reason=reason,samples=len(selected),fraction_of_candidate_samples=len(selected)/len(points),
                center_object_m=p.mean(0).tolist(),bounds_object_m=[p.min(0).tolist(),p.max(0).tolist()],
                maximum_distance_to_starting_mesh_m=float(distance[selected].max()))
            if tree is not None:
                nearest=tree.query(p)[0]
                region['recorded_depth_support']=dict(nearest_point_median_m=float(np.median(nearest)),
                    fraction_within_2mm=float(np.mean(nearest<.002)),measured_points=len(recorded_points),
                    diagnostic_only=True,scope='Nearest acquired object-frame depth point, not inferred vertices. '
                    'Lack of support can reflect an unseen surface OR an invalid closure across empty space; inspect photographs before choosing a new view.')
            result.append(region)
    result.sort(key=lambda row:(-row['samples'],row['reason']))
    return dict(regions=result[:max_regions],total_sampled_regions=total,
        omitted_sampled_regions=max(0,len(result)-max_regions),GT_read=False,quality_accepted=False,
        scope='Localized unsupported portions of a generated Poisson proposal, not reference geometry or verified missing surfaces. '
              'Inspect against existing RGB/depth: the prior may bridge a genuine gap. Centers may guide a diagnostic view only if the Agent identifies relevant ambiguity. '
              'Approximate area fractions use fixed uniform surface samples; grouping is diagnostic only.')
