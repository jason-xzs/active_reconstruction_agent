"""Review component membership independently of measured surface quality."""
import hashlib
import json
from pathlib import Path


def partition_signature(path):
    """Ignore renames/order, but distinguish joining and splitting surfaces."""
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        objects = json.loads(str(archive['manifest']))['objects']
    members = sorted((row['surface_signature'], row['matrix_world']) for row in objects)
    return hashlib.sha256(json.dumps(members, sort_keys=True).encode()).hexdigest()


def grouping_check_schema():
    return {'type': 'array', 'minItems': 1,
        'description': 'Audit EVERY current mesh object against observed component boundaries, not just its shape. Use the colored membership renders and legend. A planar face or rib is not automatically a physical component.',
        'items': {'type': 'object', 'additionalProperties': False,
            'required': ['object_name', 'view_ids', 'boundary_evidence', 'status', 'suggested_grouping_edit'],
            'properties': {
                'object_name': {'type': 'string'},
                'view_ids': {'type': 'array', 'items': {'type': 'integer'}},
                'boundary_evidence': {'type': 'string'},
                'status': {'type': 'string', 'enum': ['supported', 'merge_required', 'split_required', 'unresolved']},
                'suggested_grouping_edit': {'type': 'string'}}}}


def feature_membership_schema(inventory):
    return {'type':'array','minItems':1,
        'description':'Map EVERY independently observed feature to the current editable objects. Distinguish an assembly region, a separate component, an integral shape feature, and unresolved membership. Geometric contact or matching color alone does not establish integral construction. Never infer the original CAD part count.',
        'items':{'type':'object','additionalProperties':False,
            'required':['feature_id','object_names','relation','view_ids','boundary_evidence'],
            'properties':{
                'feature_id':{'type':'string','enum':[f['feature_id'] for f in inventory['features']]},
                'object_names':{'type':'array','items':{'type':'string'}},
                'relation':{'type':'string','enum':['assembly_region','separate_component','integral_feature','unresolved']},
                'view_ids':{'type':'array','items':{'type':'integer'}},
                'boundary_evidence':{'type':'string','description':'Evidence for this membership, or the specific unresolved interface requiring another view. A visible protrusion need not be a separate component.'}}}}


def enforce_grouping_feedback(feedback, object_names, view_ids, inventory=None):
    """Never reinterpret successful grouping as a complete-asset pass."""
    answer = dict(feedback)
    checks = answer.get('grouping_checks', [])
    expected = set(object_names)
    cited = [row.get('object_name') for row in checks]
    allowed = set(view_ids)
    invalid = any(row.get('status') not in ('supported', 'merge_required', 'split_required', 'unresolved')
        or not row.get('boundary_evidence', '').strip()
        or any(type(i) is not int or i not in allowed for i in row.get('view_ids', []))
        or (row.get('status') != 'unresolved' and not row.get('view_ids')) for row in checks)
    covered = {i for row in checks for i in row.get('view_ids', []) if type(i) is int and i in allowed}
    reviewed = bool(expected) and len(cited) == len(set(cited)) and set(cited) == expected and not invalid and covered == allowed
    ready = reviewed and all(row['status'] == 'supported' for row in checks)
    feature_audit=None
    if inventory is not None:
        features={f['feature_id']:f for f in inventory['features']}
        rows=answer.get('feature_membership_checks',[])
        keys=[r.get('feature_id') for r in rows]
        invalid_features=[];components={};unresolved=[]
        for row in rows:
            key=row.get('feature_id');names=row.get('object_names',[]);relation=row.get('relation')
            cited_views=row.get('view_ids',[])
            valid=(key in features and relation in ('assembly_region','separate_component','integral_feature','unresolved')
                and isinstance(row.get('boundary_evidence'),str) and bool(row['boundary_evidence'].strip())
                and len(names)==len(set(names)) and set(names)<=expected
                and all(type(i) is int and i in allowed for i in cited_views)
                and (relation=='unresolved' or (bool(names) and bool(cited_views))))
            if not valid:invalid_features.append(key)
            if relation=='unresolved':unresolved.append(key)
            if relation=='separate_component':
                if len(names)!=1:invalid_features.append(key)
                for name in names:components.setdefault(name,[]).append(key)
        merged={name:keys for name,keys in components.items() if len(keys)>1}
        coverage=(bool(features) and len(keys)==len(set(keys)) and set(keys)==set(features) and not invalid_features)
        feature_audit=dict(review_complete=coverage,missing_feature_ids=sorted(set(features)-set(keys)),
            invalid_feature_ids=invalid_features,unresolved_feature_ids=unresolved,
            separate_components_merged_in_one_object=merged,
            scope='Observation-to-editable-object accountability, not a CAD identity oracle. Integral vs separate is still a revisable visual judgment.')
        reviewed=reviewed and coverage
        ready=ready and coverage and not unresolved and not merged
    answer['grouping_review'] = {
        'review_complete': reviewed, 'model_assessed_partition_ready': ready,
        'missing_objects': sorted(expected - set(cited)),
        'unknown_objects': sorted(set(cited) - expected, key=str),
        'unaudited_view_ids': sorted(allowed - covered),
        'unresolved_objects': [row.get('object_name') for row in checks if row.get('status') == 'unresolved'],
        'scope': 'Model opinion on predicted component membership only. Surface accuracy, semantic correctness against independent references, and edit isolation are separate.'}
    if feature_audit is not None:answer['grouping_review']['observed_feature_membership']=feature_audit
    # Geometry/appearance judgments remain intact; a grouping-only task cannot
    # clear them by splitting or naming objects.
    answer['complete'] = False
    answer['artifact_ready'] = False
    answer['grouping_review_required'] = not reviewed
    return answer


def grouping_prompt(*, allow_hypotheses=False):
    text=('GROUPING-ONLY TASK: prioritize physical component membership. The measured triangle union is frozen. '
        'Use split_existing_faces(obj, polygon_indices, new_name) for exact splits; it preserves the requested subset independently of stale vertex/edge selection. '
        'Do not use bpy.ops.mesh.separate: switching to Edit Mode can expand a face selection through preselected vertices and move almost the whole object. '
        'Validate actual post-edit face counts and cross-view membership, not merely the requested IDs or conserved total triangle union. Remove empty bookkeeping meshes explicitly; they are not editable parts. '
        'Read the current colored membership renders and object legend, and return grouping_checks for every object. '
        'Cite every supplied view in this audit, explicitly describing occlusion/uncertainty where applicable. '
        'Look for supported interfaces, fasteners, contacts and independent surfaces; do not equate every face, rib or hole with a component. '
        'When the independent observed-feature inventory is supplied, map EVERY feature with feature_membership_checks. '
        'A visually connected union may still be an assembly of touching components: contact and identical white material do not establish integral manufacture. '
        'Preserve ambiguous interfaces as unresolved rather than certifying a lumped housing. '
        'Use merge_required or split_required only with image evidence; keep ambiguous interfaces unresolved. '
        'Use the RGB feature-to-object ray audit to locate cited features in metric coordinates and check that each proposed object actually occupies its claimed feature across views. '
        'Before declaring a cropped interface unresolved, use inspect_acquired_image on relevant already-acquired native-resolution records, including records outside the overview subset. '
        'Report whether ambiguity persists at native detail; another model vote on the same overview is not new evidence. '
        'Do not name every disconnected scan island as a peg or independent part. Multiple islands can belong to one physical feature; group them only with consistent cross-view localization. '
        'Give actionable regrouping edits in edit_suggestion. Shape/appearance defects are a separate retained diagnosis: '
        'do not request smoothing, filling holes, deleting triangles, deformation or material repair in this task. '
        'A grouping review pass does not certify whole-asset accuracy or the true component count.')
    if allow_hypotheses:
        text += (' This trial ALSO requests useful editable-region hypotheses. Do not leave every identifiable peg, divider, plate and cover fused merely because a covered manufacturing interface is uncertain. '
            'Where observed geometry supports a bounded distinct feature, recommend a separate named editable region under its assembly, with an explicit inferred-boundary label. '
            'Keep grouping status/relation unresolved when physical membership is unproven; that uncertainty is NOT a ban on proposing and testing the region split. '
            'An integral-feature interpretation still needs image evidence. Preserve all triangles and existing real gaps; do not invent hidden components or counts. '
            'Propose face assignments from observed shape transitions and inspect their membership renders. Do not certify region count as physical component count.')
    return text
