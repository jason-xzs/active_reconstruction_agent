"""Bind negative geometry opinions to unchanged geometry and RGB evidence.

This prevents an unchanged candidate being promoted by a later opinion. It is
not an oracle: a first positive opinion still needs independent asset review.
"""
import hashlib
import json
from pathlib import Path


def accepted_checkpoint_guard(history, accepted_execution):
    """Never attach a rejected candidate's defects to the retained renders."""
    return next((row for row in reversed(history)
                 if row.get('execution') == accepted_execution and row.get('accepted') is True), None)


def directional_measurement_support(mesh, measured_points, *, samples=4096, tolerance_m=.002):
    """Explain which candidate patches are near acquired points, never GT."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    measured=np.asarray(measured_points,dtype=float)
    if measured.ndim!=2 or measured.shape[1]!=3 or not len(measured) or not np.isfinite(measured).all():
        raise ValueError('Need finite acquired measurement points')
    points,faces=trimesh.sample.sample_surface(mesh,samples,seed=13)
    distance=cKDTree(measured).query(points)[0]
    normals=mesh.face_normals[faces];axis=np.abs(normals).argmax(axis=1)
    rows=[]
    for i,name in enumerate(('x','y','z')):
        for sign,label in ((1,'pos'),(-1,'neg')):
            selected=(axis==i)&(normals[:,i]*sign>0)
            values=distance[selected]
            rows.append(dict(direction=label+'_'+name,samples=len(values),
                fraction_within_tolerance=float((values<=tolerance_m).mean()) if len(values) else None,
                distance_p95_m=float(np.quantile(values,.95)) if len(values) else None))
    return dict(tolerance_m=tolerance_m,directions=rows,GT_read=False,
        scope='Candidate area samples to acquired registered points, grouped by dominant outward normal. Sampling density and pose errors affect distances. Nearness is not coverage, topology, physical correctness or independent validation. A planar patch is not a defect merely because it looks flat; preserve measured support.')


def geometry_signature(path):
    import numpy as np
    import trimesh
    mesh=trimesh.load(path,force='mesh',process=False)
    triangles=np.rint(np.asarray(mesh.vertices)[mesh.faces]*1e6).astype('<i8')
    # Same faces/geometry despite vertex/face order; texture is irrelevant.
    order=np.lexsort((triangles[:,:,2],triangles[:,:,1],triangles[:,:,0]),axis=1)
    triangles=np.take_along_axis(triangles,order[:,:,None],axis=1).reshape(-1,9)
    triangles=triangles[np.lexsort(triangles.T[::-1])]
    return hashlib.sha256(triangles.tobytes()).hexdigest()


def observation_signature(output,calibration):
    inputs=Path(output)/'inputs';views=calibration['views'];files={}
    for view in views:
        for key in ('image','mask','raw_context'):
            name=view.get(key)
            if name:files[name]=hashlib.sha256((inputs/name).read_bytes()).hexdigest()
    payload={'views':views,'files':files}
    contexts=calibration.get('semantic_context_views',[])
    if contexts:
        # Qualitative evidence can change an interpretation without changing
        # any calibrated view. It is evidence, never metric pose/coverage.
        payload['semantic_context_views']=contexts
        for view in contexts:
            name=view['image'];files[name]=hashlib.sha256((inputs/name).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def mesh_edit_guard(candidate,previous=None):
    """Reject newly broken surfaces without inspecting the target asset."""
    import numpy as np
    import trimesh
    def defects(path):
        mesh=trimesh.load(path,force='mesh',process=False)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            return {'valid':False}
        mesh.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=10)
        _,counts=np.unique(mesh.edges_unique_inverse,return_counts=True)
        return {'valid':True,'boundary_edges':int((counts==1).sum()),
            'nonmanifold_edges':int((counts>2).sum()),
            'degenerate_faces':int((mesh.area_faces<1e-14).sum())}
    after=defects(candidate);before=defects(previous) if previous else {'valid':True}
    excess=[key for key in ('boundary_edges','nonmanifold_edges','degenerate_faces')
        if after.get(key,0)>before.get(key,0)+max(8,int(before.get(key,0)*.01))]
    return {'accepted':bool(after['valid'] and before['valid'] and not excess),
        'candidate':after,'previous':before,'new_defects':excess,'GT_read':False,
        'scope':'Numerical surface regression guard, not a geometry accuracy or self-intersection certificate.'}


def measured_depth_edit_guard(candidate, previous, points, max_samples=12000, anchor=None):
    """Preserve recorded depth support across arbitrary authored geometry edits.

    Use the same mean/p95 regression allowances as measured completion (0.05 /
    0.15 mm). Witnesses are selected from acquired data alone, identically for
    both meshes. Hidden additions are not penalized by a reverse coverage test.
    This reuses observations; it is not a held-out accuracy certificate.
    """
    import numpy as np
    import trimesh
    points=np.asarray(points,float)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points)
            or not np.isfinite(points).all() or type(max_samples) is not int or max_samples<100):
        raise ValueError('Expected finite registered depth points and a valid witness budget')
    # Fixed metric voxelization avoids dense repeated captures dominating.
    _,ids=np.unique(np.floor(points/.001).astype(np.int64),axis=0,return_index=True)
    witnesses=points[ids]
    if len(witnesses)>max_samples:
        witnesses=witnesses[np.random.default_rng(41).choice(len(witnesses),max_samples,replace=False)]
    def distances(path):
        mesh=trimesh.load(path,force='mesh',process=False)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():raise ValueError('Invalid depth-check mesh')
        values=np.concatenate([trimesh.proximity.closest_point(mesh,witnesses[i:i+1024])[1]
            for i in range(0,len(witnesses),1024)])
        if not np.isfinite(values).all():raise ValueError('Invalid measured point-to-triangle distances')
        return dict(mean_m=float(values.mean()),p95_m=float(np.quantile(values,.95)))
    before=distances(previous);after=distances(candidate)
    fixed=distances(anchor) if anchor is not None else before
    limits={'mean_m':.00005,'p95_m':.00015}
    failed=[key for key,tolerance in limits.items() if after[key]>min(before[key],fixed[key])+tolerance]
    return dict(accepted=not failed,previous=before,candidate=after,measurement_anchor=fixed,
        fixed_anchor_used=anchor is not None,regression_allowances_m=limits,
        regressed_statistics=failed,witnesses=len(witnesses),voxel_m=.001,
        witnesses_sha256=hashlib.sha256(witnesses.astype('<f8').tobytes()).hexdigest(),
        GT_read=False,independent_validation=False,
        scope='Recorded depth points to full candidate triangles; same witnesses for before/after. When supplied, a fixed measurement anchor prevents cumulative small regressions. No target CAD, no unseen coverage or semantic acceptance. Tolerances inherited from measured completion.')


def bind_feedback(output,geometry,evidence,feedback):
    path=Path(output)/'geometry_verdicts.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    key=geometry+':'+evidence;old=state.get(key);answer=dict(feedback)
    if old and old.get('candidate_rejected') and answer.get('candidate_geometry_acceptable') is True:
        answer.update(candidate_geometry_acceptable=False,complete=False,verification_conflict=True,
            quality_gate='Conflicting structural opinions on the unchanged candidate and acquired evidence. An inference label cannot clear the earlier missing-surface finding.',prior_rejection=old['feedback'])
    if old and old['rejected'] and answer.get('visible_geometry_acceptable') is True:
        answer.update(visible_geometry_acceptable=False,complete=False,
            quality_gate='Conflicting opinions on unchanged geometry and RGB remain unverified; neither opinion proves the disputed feature.',
            verification_conflict=True,
            prior_rejection=old['feedback'],edit_suggestion='Resolve the disputed feature with numerical mesh inspection or new observed evidence. Do not deform the mesh solely to satisfy the earlier negative opinion, and do not repeat model-only voting.')
    answer['evidence_binding']={'geometry_signature':geometry,'observation_signature':evidence,
        'verification_level':'model_opinion_not_independent_asset_certificate'}
    audit=answer.get('observation_review',{})
    if (audit.get('unaudited_geometry_view_ids') and audit.get('geometry_verdict_before_coverage') is True
            and not answer.get('inventory_audit',{}).get('failures')):
        # Missing review is not a negative shape observation. Recording it as
        # one would veto a later completed audit of the unchanged mesh and
        # force pointless deformation or additional acquisition.
        answer['evidence_binding']['verification_level']='incomplete_review_not_a_geometry_rejection'
        return answer
    rejected=answer.get('visible_geometry_acceptable') is not True
    # An omitted direction is an incomplete review, not observed damage.
    # A later complete review of the same mesh must remain possible. Preserve
    # an explicit defect even when other directions were omitted.
    candidate_rejected=(answer.get('candidate_geometry_acceptable') is False and
        (not answer.get('candidate_review_required') or
         any(c.get('requires_repair') is True for c in answer.get('candidate_geometry_checks',[]))))
    if not old or rejected and not old['rejected'] or candidate_rejected and not old.get('candidate_rejected'):
        state[key]={'rejected':rejected or bool(old and old['rejected']),
            'candidate_rejected':candidate_rejected or bool(old and old.get('candidate_rejected')),
            'feedback':{k:answer.get(k) for k in ('visible_geometry_acceptable','visual_difference','edit_suggestion','candidate_geometry_acceptable','candidate_geometry_checks')}}
    path.write_text(json.dumps(state,indent=2)+'\n')
    return answer
