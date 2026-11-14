"""Observation-only feature hypotheses and complete per-feature verification.

This prevents omission from being interpreted as acceptance. The inventory is
an API interpretation of acquired RGB, not ground truth or a geometry template.
"""
import base64
import hashlib
import json
from pathlib import Path


def object_schema(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def build_inventory_request(output, calibration, model):
    root = Path(output) / 'inputs'
    views = [v for v in calibration['views'] if v.get('phase') == 'pregrasp']
    if not views:
        raise ValueError('Feature inventory requires clean acquired RGB references')
    ids = [v['id'] for v in views]
    limit=inventory_feature_limit(calibration)
    text = ('Inspect only the observed target RGB below, before any generated mesh is shown. '
            'List the main body and each distinctive visible geometric feature that a reconstruction must account for: '
            'separate limbs/protrusions, recesses, apertures, asymmetric outline cutouts and separate planar walls. '
            f'Keep individual disconnected features separate. At most {limit} features; do not fill the quota. '
            'For assemblies, enumerate individually visible fasteners, shafts, supports and connectors; repeated appearance does not make two physical parts one feature. '
            'Use concise descriptions and supporting view IDs; describe the supporting image evidence, not category expectations. '
            'Locate features relative to the cited image, without declaring a world/object-axis orientation from image-up or image-front. '
            'A dark circular feature can have clearly visible relief but ambiguous through-depth: record that uncertainty, '
            'do not collapse it to a flat painted mark or invent a through-hole. Distinguish actual paint from relief. '
            'Only list features supported in these images; hidden geometry belongs in unresolved_surfaces. '
            'White background in a predicted-mask image is not proof of an aperture: check the accompanying raw RGB context. '
            'Do not infer metric dimensions, a CAD template, or an unseen backside. '
            'These are revisable visual hypotheses, not truth. No generated images, prior acceptance or reference asset is provided.')
    content = [{'type': 'text', 'text': text}]
    manifest = []
    for view in views:
        path = root / view['image']
        data = path.read_bytes()
        content.extend([{'type': 'text', 'text': f"Clean observed view {view['id']} with predicted foreground masking. This square crop is the coordinate reference for image_regions; use 0..1000 normalized coordinates."},
                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}])
        record = {'view_id': view['id'], 'image': view['image'], 'sha256': hashlib.sha256(data).hexdigest()}
        if view.get('raw_context'):
            raw = (root / view['raw_context']).read_bytes()
            content.extend([{'type': 'text', 'text': f"Raw RGB context for the same view {view['id']}; check masked boundaries and apparent openings against this. This full frame is NOT the coordinate reference for boxes."},
                            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(raw).decode()}}])
            record.update(raw_context=view['raw_context'], raw_context_sha256=hashlib.sha256(raw).hexdigest())
        manifest.append(record)
    region = object_schema({'view_id': {'type': 'integer', 'enum': ids},
                            'bbox_xyxy_1000': {'type': 'array', 'minItems': 4, 'maxItems': 4,
                                               'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000}}})
    feature = object_schema({'description': {'type': 'string'},
                             'visible_geometry': {'type': 'string', 'enum': ['main_body', 'planar_region', 'convex', 'concave', 'aperture', 'outline_cutout', 'relief_ambiguous', 'paint_only']},
                             'view_ids': {'type': 'array', 'minItems': 1, 'items': {'type': 'integer', 'enum': ids}},
                             'observed_evidence': {'type': 'string'}, 'uncertainty': {'type': 'string'},
                             'image_regions': {'type': 'array', 'minItems': 1, 'maxItems': 2, 'items': region,
                                'description': 'Tight boxes around this individual feature, including its rim, in the one or two clearest cited square target crops. Use two distinct views when available; never locate it on the full-frame raw context.'}})
    schema = object_schema({'features': {'type': 'array', 'minItems': 1, 'maxItems': limit, 'items': feature},
                            'unresolved_surfaces': {'type': 'string'}})
    args = {'model': model, 'messages': [{'role': 'user', 'content': content}],
            'tools': [{'type': 'function', 'function': {'name': 'report_observed_features',
                       'description': 'Record only RGB-supported feature hypotheses, separately from hidden surfaces.', 'parameters': schema}}]}
    return args, manifest


def inventory_feature_limit(calibration):
    limit=calibration.get('inventory_max_features',32)
    if type(limit) is not int or not 1<=limit<=64:raise ValueError('Inventory limit must be 1..64')
    return limit


def validate_inventory(answer, view_ids, max_features=32):
    if set(answer) != {'features', 'unresolved_surfaces'} or not isinstance(answer['unresolved_surfaces'], str):
        raise ValueError('Invalid observation inventory')
    features = answer['features']
    if not isinstance(features, list) or not 1 <= len(features) <= max_features:
        raise ValueError('Invalid feature count')
    kinds = {'main_body', 'planar_region', 'convex', 'concave', 'aperture', 'outline_cutout', 'relief_ambiguous', 'paint_only'}
    normalized = []
    for i, feature in enumerate(features):
        if set(feature) != {'description', 'visible_geometry', 'view_ids', 'observed_evidence', 'uncertainty', 'image_regions'}:
            raise ValueError('Invalid feature fields')
        if not all(isinstance(feature[k], str) for k in ('description', 'visible_geometry', 'observed_evidence', 'uncertainty')):
            raise ValueError('Invalid feature text')
        if not feature['description'].strip() or not feature['observed_evidence'].strip() or feature['visible_geometry'] not in kinds:
            raise ValueError('Feature lacks visible evidence')
        ids = feature['view_ids']
        if not isinstance(ids, list) or not ids or any(type(v) is not int or v not in view_ids for v in ids):
            raise ValueError('Feature cites unavailable RGB')
        regions = feature['image_regions']
        if not isinstance(regions, list) or not 1 <= len(regions) <= 2:
            raise ValueError('Invalid feature regions')
        region_views = set()
        for region in regions:
            if set(region) != {'view_id', 'bbox_xyxy_1000'} or type(region['view_id']) is not int or region['view_id'] not in ids or region['view_id'] in region_views:
                raise ValueError('Invalid feature region view')
            region_views.add(region['view_id']); box = region['bbox_xyxy_1000']
            if (not isinstance(box, list) or len(box) != 4 or any(type(x) is not int or not 0 <= x <= 1000 for x in box)
                    or box[2] <= box[0] or box[3] <= box[1]):
                raise ValueError('Invalid feature box')
        normalized.append({'feature_id': f'f{i:02d}', **feature})
    return {'features': normalized, 'unresolved_surfaces': answer['unresolved_surfaces']}


def reuse_inventory(source, inputs, model, max_features=32):
    """Keep stable feature IDs for identical observed RGB, never stale verdicts.

    Input image and raw-context hashes include their view IDs. Changed crops,
    masks, view order or raw frames require a new observation-only inventory.
    Revalidate the current schema; reuse neither generated-image judgments nor
    geometry-specific ray intersections. Legacy reports have no prompt hash,
    so this is explicit evidence/schema reuse, not prompt identity certification.
    """
    source=Path(source);data=source.read_bytes();report=json.loads(data)
    if (report.get('inputs')!=inputs or report.get('model')!=model
            or report.get('generated_geometry_seen') is not False
            or report.get('GT_read') is not False or report.get('role')!='verification_only'):
        raise ValueError('Previous inventory does not match current observation-only inputs/model')
    answer={'features':[{k:v for k,v in row.items() if k!='feature_id'} for row in report['features']],
            'unresolved_surfaces':report['unresolved_surfaces']}
    normalized=validate_inventory(answer,{row['view_id'] for row in inputs},max_features)
    if normalized['features']!=report['features']:raise ValueError('Previous feature IDs are not stable normalized IDs')
    return dict(normalized,inputs=inputs,model=model,generated_geometry_seen=False,GT_read=False,
        role='verification_only',scope='Observation-only feature hypotheses; current mesh must be reviewed independently.',
        reused_from=str(source.resolve()),reused_source_sha256=hashlib.sha256(data).hexdigest(),
        reuse_scope='Identical masked/raw observed RGB and view IDs, same model, current schema validated. No current geometry verdict reused; every feature must be reviewed again. Legacy prompt identity is not certified.')


def request_inventory(output, calibration, model, transport, client):
    args, inputs = build_inventory_request(output, calibration, model)
    source=calibration.get('_observation_inventory_source')
    if source:
        try:report=reuse_inventory(source,inputs,model,inventory_feature_limit(calibration))
        except (ValueError,TypeError,KeyError,OSError) as error:
            (Path(output)/'observation_inventory_reuse.json').write_text(json.dumps(
                dict(reused=False,source=str(source),reason=str(error)),indent=2))
        else:
            (Path(output)/'observation_inventory.json').write_text(json.dumps(report,indent=2)+'\n')
            (Path(output)/'observation_inventory_reuse.json').write_text(json.dumps(
                dict(reused=True,source=str(source),source_sha256=report['reused_source_sha256'],
                     feature_ids=[f['feature_id'] for f in report['features']],API_calls=0,
                     current_mesh_review_reused=False),indent=2))
            return report
    attempts=[]
    for attempt in range(2):
        reply = transport.call('observation_inventory', client, args, 1)
        calls=reply[0].choices[0].message.tool_calls or []
        arguments=calls[0].function.arguments if len(calls)==1 else None
        try:
            if len(calls)!=1 or calls[0].function.name!='report_observed_features':
                raise ValueError('Expected exactly one report_observed_features call')
            report = validate_inventory(json.loads(arguments), {v['view_id'] for v in inputs},inventory_feature_limit(calibration))
        except (ValueError,TypeError,KeyError) as error:
            attempts.append(dict(attempt=attempt+1,accepted=False,error=str(error),arguments=arguments))
            (Path(output)/'observation_inventory_attempts.json').write_text(json.dumps(attempts,indent=2))
            if attempt:raise
            args['messages'].append({'role':'user','content':'The previous inventory failed structural validation: '+str(error)+
                '. Correct the full report using the same observed images. Use only available view IDs; each box must have x1 < x2 and y1 < y2 within 0..1000, and its view must occur in that feature\'s view_ids. Do not invent evidence to fill missing fields. Previous report: '+str(arguments)})
            continue
        attempts.append(dict(attempt=attempt+1,accepted=True,arguments=arguments))
        (Path(output)/'observation_inventory_attempts.json').write_text(json.dumps(attempts,indent=2))
        break
    report.update(inputs=inputs, model=model, generated_geometry_seen=False, GT_read=False, role='verification_only',
                  scope='Independent clean-RGB feature hypotheses for this model cycle. Require a current check for every ID; a hypothesis may be disputed with image evidence. Not metric geometry or a quality certificate.')
    (Path(output) / 'observation_inventory.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def inventory_check_schema(inventory):
    return {'type': 'array', 'minItems': 1, 'items': object_schema({
        'feature_id': {'type': 'string', 'enum': [f['feature_id'] for f in inventory['features']]},
        'judgment': {'type': 'string', 'enum': ['matches_visible_evidence', 'visible_mismatch', 'ambiguous', 'observation_disputed']},
        'view_ids': {'type': 'array', 'minItems': 1, 'items': {'type': 'integer'}},
        'observed_evidence': {'type': 'string'}, 'current_gray_evidence': {'type': 'string'},
        'remaining_uncertainty': {'type': 'string'}})}


def enforce_inventory_feedback(feedback, inventory, view_ids, geometry_report=None):
    result = dict(feedback)
    expected = {f['feature_id']: f for f in inventory['features']}
    checks = result.get('inventory_checks', [])
    seen = set(); failures = []; unresolved = []
    for check in checks:
        key = check.get('feature_id')
        ids = check.get('view_ids')
        if key not in expected or key in seen:
            failures.append('Unknown or repeated inventory ID'); continue
        seen.add(key)
        if (not isinstance(ids, list) or not ids or any(type(v) is not int or v not in view_ids for v in ids)
                or not set(ids).intersection(expected[key]['view_ids'])):
            failures.append(f'{key}: missing supporting source-view comparison')
        if not all(isinstance(check.get(k), str) and check[k].strip() for k in ('observed_evidence', 'current_gray_evidence')):
            failures.append(f'{key}: missing actual evidence')
        judgment = check.get('judgment')
        if judgment == 'visible_mismatch': failures.append(f'{key}: visible geometry mismatch')
        elif judgment in ('ambiguous', 'observation_disputed'): unresolved.append(key)
        elif judgment != 'matches_visible_evidence': failures.append(f'{key}: invalid judgment')
    missing = sorted(set(expected) - seen)
    if missing: failures.append('Unaudited observed features: ' + ', '.join(missing))
    contradictions = []
    if geometry_report:
        judgments = {c.get('feature_id'):c.get('judgment') for c in checks}
        for row in geometry_report.get('features', []):
            if row.get('flat_patch_contradiction'):
                contradictions.append(row['feature_id'])
                if judgments.get(row['feature_id']) == 'matches_visible_evidence':
                    failures.append(row['feature_id'] + ': candidate rays hit an effectively planar patch in the RGB-localized relief region; check the paired crops and localization before claiming a geometry match')
    if failures:
        result.update(visible_geometry_acceptable=False, complete=False)
    if unresolved: result['complete'] = False
    result['inventory_audit'] = {'all_features_addressed': not missing and len(seen) == len(expected),
                                 'failures': failures, 'unresolved_feature_ids': unresolved,
                                 'candidate_flat_patch_contradictions': contradictions,
                                 'scope': 'Completeness of a visual audit; not independent proof of geometry.'}
    return result
