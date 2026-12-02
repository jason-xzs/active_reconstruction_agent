"""Development semantic review with a photo-only inventory frozen first.

Two independent-context requests: inventory has no prediction; review sees the
inventory and actual group evidence. This is an adapted model review, not human
acceptance, a reproduction of Procedura's judge, or a CAD matching score.
"""
from _bootstrap import ROOT
import argparse
import base64
import hashlib
import json
from pathlib import Path
from collections import Counter

from policy.agent_gateway import AgentConfig
from runtime.request_budget import RequestReservation
from runtime.response_protocol import normalize_response
from runtime.response_stream import terminal_response
from part_group_identity import review_scene_identities


def obj(fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


TEXT = {'type': 'string'}
STRINGS = {'type': 'array', 'items': TEXT}


def summarize_targets(inventory, review, edit_audit):
    if 'units' in inventory:return summarize_units(inventory,review,edit_audit)
    review, identity_map = review_scene_identities(review, edit_audit)
    ids = [t['id'] for t in inventory['targets']]
    returned = [r['target_id'] for r in review['targets']]
    if len(ids) != len(set(ids)) or sorted(returned) != sorted(ids):
        raise ValueError('Duplicate, missing or unexpected semantic target')
    required = {t['id'] for t in inventory['targets'] if t['required']}
    operations = {r['target']: r for r in edit_audit['results']}
    uses = Counter(group for r in review['targets'] if r['target_id'] in required for group in set(r['predicted_groups']))
    supported = []; editable = []
    for r in review['targets']:
        if r['target_id'] not in required or r['verdict'] != 'supported':
            continue
        supported.append(r['target_id'])
        if len(r['predicted_groups']) != 1:
            continue
        group = r['predicted_groups'][0]
        operation = operations.get(group, {})
        # One group serving two separate requested targets is not evidence
        # that either can be edited independently. Composite targets need a
        # separately frozen instruction and edit probe.
        if uses[group] == 1 and operation.get('accepted') and all(operation.get('operations', {}).get(k)
                for k in ['dimension', 'translation', 'removal', 'material']):
            editable.append(r['target_id'])
    return dict(required_targets=len(required), supported_required_targets=supported,
                correct_target_with_four_individual_edit_probes=editable,
                shared_required_target_groups={name: n for name, n in uses.items() if n > 1},
                review_to_scene_groups=identity_map)


def summarize_units(inventory,review,edit_audit):
    review, identity_map = review_scene_identities(review, edit_audit)
    targets={t['id'] for t in inventory['targets']};returned=[r['target_id'] for r in review['targets']]
    if len(targets)!=len(inventory['targets']) or sorted(returned)!=sorted(targets):raise ValueError('Invalid target identities')
    units=inventory['units'];ids=[u['id'] for u in units]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate semantic unit')
    rows={r['target_id']:r for r in review['targets']};operations={r['target']:r for r in edit_audit['results']}
    ownership={};supported=[];options_by_unit={}
    for unit in units:
        if not unit['required']:continue
        if not unit['acceptable_options']:raise ValueError('Unit needs an observable decomposition option')
        options=[]
        for option in unit['acceptable_options']:
            if not option or len(set(option))!=len(option) or not set(option)<=targets:raise ValueError('Invalid decomposition option')
            for target in option:
                for group in rows[target]['predicted_groups']:ownership.setdefault(group,set()).add(unit['id'])
            if all(rows[t]['verdict']=='supported' for t in option):
                supported.append(unit['id']);options.append(option)
        options_by_unit[unit['id']]=options
    joint={tuple(sorted(r['targets'])):r for r in edit_audit.get('joint_results',[])}
    editable=[]
    for unit,options in options_by_unit.items():
        for option in options:
            groups=[rows[t]['predicted_groups'] for t in option]
            flat=[g for target in groups for g in target]
            if not all(groups) or len(flat)!=len(set(flat)) or any(len(ownership[g])!=1 for g in flat):continue
            probes=[operations.get(g[0],{}) if len(g)==1 else joint.get(tuple(sorted(g)),{}) for g in groups]
            if all(probe.get('accepted') and all(probe.get('operations',{}).get(k)
                    for k in ('dimension','translation','removal','material')) for probe in probes):
                editable.append(unit);break
    return dict(required_semantic_units=sum(u['required'] for u in units),supported_required_units=sorted(set(supported)),
        correct_unit_with_four_individual_edit_probes=editable,shared_cross_unit_groups={g:sorted(u) for g,u in ownership.items() if len(u)>1},
        review_to_scene_groups=identity_map,
        denominator='semantic units with photo-only frozen alternative decompositions; not comparable to v1 required target counts')


def ask(folder, role, prompt, images, schema, config):
    from harness.authentication import authentication_mode
    if authentication_mode()=='chatgpt':
        from harness.account_vision import account_json
        return account_json(folder,role,prompt,images,schema,config)
    from openai import OpenAI
    if not config.base_url or not config.api_key:
        raise ValueError('Explicit endpoint and API credential required')
    inputs = dict(prompt=prompt, model=config.model, reasoning_effort=config.reasoning_effort,
                  images=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in images],
                  schema=schema, GT_input=False)
    (folder / f'{role}_inputs.json').write_text(json.dumps(inputs, indent=2))
    content = [dict(type='input_text', text=prompt)]
    for path in images:
        mime = 'image/jpeg' if path.suffix == '.jpg' else 'image/png'
        content.extend([dict(type='input_text', text=path.name),
                        dict(type='input_image', image_url=f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode())])
    body = dict(model=config.model, reasoning={'effort': config.reasoning_effort}, store=False, max_output_tokens=9000,
                input=[dict(role='user', content=content)],
                tools=[dict(type='function', name='report', description='Report the evidence-based review', parameters=schema)],
                tool_choice=dict(type='function', name='report'), parallel_tool_calls=False)
    client = OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=config.timeout_s, max_retries=0)
    with RequestReservation(folder, role, body) as reservation:
        raw = terminal_response(client, body)
        reservation.record(raw)
    result = normalize_response(raw.model_dump(exclude_none=True))
    calls = [r for r in result.get('output', []) if r.get('type') == 'function_call' and r.get('name') == 'report']
    if len(calls) != 1:
        raise ValueError('Expected one structured report')
    report = json.loads(calls[0]['arguments'])
    from jsonschema import validate
    validate(report, schema)
    (folder / f'{role}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--partition', type=Path, required=True)
    p.add_argument('--review-packet', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--inventory-only', action='store_true')
    p.add_argument('--summarize-only', action='store_true', help='Recompute deterministic checks without paid requests')
    p.add_argument('--include-detail', action='store_true', help='Prospective review with overview AND native crops; preserve prior reviews separately')
    p.add_argument('--protocol',type=Path,default=ROOT/'configs/evaluation/semantic_parts_v1.json')
    p.add_argument('--views',type=int,nargs='+',help='Optional source view IDs; defaults to up to eight available views, or the saved inventory images')
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    # Fail before any paid inventory/review request when its deterministic
    # prerequisite was omitted by a caller. Inventory-only intentionally has
    # no prediction yet and must remain independent of reconstruction output.
    if not a.inventory_only and not (a.partition/'edit_audit.json').is_file():
        raise ValueError('Run blender_audit_part_edits.py before semantic review; missing edit_audit.json')
    from harness.authentication import authentication_mode,harness_config
    cfg = harness_config(authentication_mode())
    available=[v['id'] for v in json.loads((a.inputs/'cameras.json').read_text())['views']]
    old_inputs=a.output/'photo_inventory_inputs.json'
    if old_inputs.exists():
        views=[int(Path(r['path']).stem.removeprefix('view_')) for r in json.loads(old_inputs.read_text())['images']]
        if a.views and a.views!=views:raise ValueError('Cannot change frozen inventory views')
    else:
        import numpy as np
        views=a.views or [available[i] for i in np.linspace(0,len(available)-1,min(8,len(available)),dtype=int)]
    if len(set(views))!=len(views) or not set(views)<=set(available):raise ValueError('Invalid source photo inventory view IDs')
    photos = [a.inputs / f'view_{i}.png' for i in views]
    protocol_path = a.protocol
    protocol = json.loads(protocol_path.read_text())
    inventory_schema = obj(dict(targets=dict(type='array', minItems=1, maxItems=24, items=obj(dict(
        id=TEXT, name=TEXT, description=TEXT, supporting_views={'type': 'array', 'items': {'type': 'integer', 'enum': views}, 'minItems': 1},
        ambiguity=TEXT, required={'type': 'boolean'}))), unobservable_summary=TEXT))
    if 'semantic-units' in protocol['version']:
        inventory_schema['properties']['units']=dict(type='array',minItems=1,maxItems=24,items=obj(dict(id=TEXT,name=TEXT,required={'type':'boolean'},
            acceptable_options=dict(type='array',minItems=1,items=dict(type='array',minItems=1,items=TEXT)),evidence=TEXT)))
        inventory_schema['required'].append('units')
    inventory_path = a.output / 'photo_inventory.json'
    if a.summarize_only and not all((a.output / f).is_file() for f in ['photo_inventory.json', 'photo_inventory_inputs.json', 'group_review.json', 'group_review_inputs.json']):
        raise ValueError('Summarize-only requires a completed saved review; no API request will be sent')
    if a.summarize_only:
        recorded_config = json.loads((a.output / 'group_review_inputs.json').read_text())
        cfg.model = recorded_config['model']; cfg.reasoning_effort = recorded_config['reasoning_effort']
    if inventory_path.exists():
        old = json.loads((a.output / 'photo_inventory_inputs.json').read_text())
        if [r['sha256'] for r in old['images']] != [hashlib.sha256(p.read_bytes()).hexdigest() for p in photos]:
            raise ValueError('Frozen inventory photos changed')
        inventory = json.loads(inventory_path.read_text())
    else:
        inventory = ask(a.output, 'photo_inventory',
            'Prepare a semantic editing target inventory from ONLY these acquired images of one rigid assembly. '
            'You see no reconstruction output, CAD labels or expected count. Identify meaningful independently editable '
            'visible units (panels, frame, end plate, clear repeated features). Do not require hidden manufacturing splits. '
            'List important clearly visible targets as required=true; unresolved ownership/instance alternatives are '
            'optional and must be described. Do not use texture or illumination changes as boundaries. A plate has several '
            'faces but is one edit target. A visible peg can be an editable feature without claiming separate manufacture. '
            'Do not invent hidden parts. Supporting views refer to the supplied filenames. Freeze this inventory before '
            'any output review. If the protocol requests units, every unit needs acceptable_options containing target IDs. '
            'Freeze alternative observable decompositions under one unit; never require incompatible ownership hypotheses simultaneously. '
            'A compound frame may be one acceptable target, or two separately editable ribs if both are supported alternatives. '
            'Protocol: ' + json.dumps(protocol), photos, inventory_schema, cfg)
    ids = [t['id'] for t in inventory['targets']]
    if 'semantic-units' in protocol['version'] and 'units' not in inventory:
        raise ValueError('A v1 inventory cannot silently acquire the v2 denominator; freeze a new photo-only inventory separately')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate semantic target identity')
    if a.inventory_only:
        return
    if (a.output / 'group_review.json').exists() and not a.summarize_only:
        raise ValueError('Existing completed review: do not silently overwrite or repeatedly rejudge')
    packet = json.loads((a.review_packet / 'manifest.json').read_text())
    if packet['source_mesh_sha256'] != hashlib.sha256((a.partition / 'mesh.obj').read_bytes()).hexdigest():
        raise ValueError('Review packet is stale relative to the exported mesh')
    edit_audit = json.loads((a.partition / 'edit_audit.json').read_text())
    if edit_audit['source_sha256'] != hashlib.sha256((a.partition / 'scene.blend').read_bytes()).hexdigest():
        raise ValueError('Edit audit is stale relative to the exported scene')
    joint_path=a.output/'joint_edit_audit.json'
    if joint_path.exists():
        joint=json.loads(joint_path.read_text())
        if joint['source_sha256']!=edit_audit['source_sha256'] or joint['review_sha256']!=hashlib.sha256((a.output/'group_review.json').read_bytes()).hexdigest():raise ValueError('Stale joint edit evidence')
        edit_audit['joint_results']=joint['joint_results']
    names = [r['name'] for r in packet['parts']]
    review_schema = obj(dict(targets={'type': 'array', 'items': obj(dict(
        target_id={'type': 'string', 'enum': ids}, verdict={'enum': ['supported', 'incorrect', 'insufficient_observation']},
        predicted_groups={'type': 'array', 'items': {'type': 'string', 'enum': names}},
        evidence=TEXT, remaining_defects=STRINGS))}, global_defects=STRINGS))
    if a.include_detail and any(not r.get('detail_review_image') for r in packet['parts']):
        raise ValueError('Detail review requires a crop for every component')
    keys=('review_image','detail_review_image') if a.include_detail else ('review_image',)
    images = photos + [a.review_packet / r[key] for r in packet['parts'] for key in keys]
    layout=(f"Each evidence sheet shows {packet.get('view_count',4)} independently framed turntable views of the actual EXPORTED candidate. "
        'Red is the named group and grey is the remaining candidate geometry. The source photos are supplied separately. '
        'Turntable cameras use candidate geometry only; there is NO pixel alignment, reference-shape alignment or hypothesis mask. '
        'Compare visible component shape and ownership across views, not image coordinates or displayed size. '
        if packet.get('evidence_layout')=='independent_geometry_turntable' else
        'Each evidence sheet shows acquired photo (left), generator hypothesis mask (middle), actual EXPORTED group in red '
        'and other geometry grey (right). The middle mask and proposed name are NOT ground truth. Judge the right column against the photo. ')
    if packet.get('evidence_version')=='opposite_hemispheres_v2':
        layout+=('The two rows show opposite hemispheres. Mesh coordinates have arbitrary orientation; the upper row need not show '
            'the semantic top. Inspect both rows before judging an opening closed, a surface missing, or the base as a lid. ')
    review = json.loads((a.output / 'group_review.json').read_text()) if a.summarize_only else ask(a.output, 'group_review',
        'Independently review candidate A against the FROZEN photo-only semantic inventory. Method name and CAD labels '
        'are withheld. For every inventory target return exactly one verdict. ' + layout +
        'If local native-pixel crop sheets are supplied, inspect shaft/body completeness there and use the full-frame '
        'overview to detect distant leakage; display enlargement does not add measurements. '
        'A supported target needs a coherent, substantially represented region without substantial unrelated surfaces '
        'or duplicate distant instances in its group. It need not recover invisible manufacture. '
        'One semantic target may be represented by several named Blender groups: return their complete set in predicted_groups and judge their combined visible geometry and ownership. '
        'Group count alone is not a defect: several surfaces or material regions may jointly form one semantic unit. '
        'Reject a group set if its combined geometry is missing, wrong, or includes unrelated regions; do not reject only because the target spans multiple groups. '
        'Joint editability is checked separately by actual operations on the returned set, and unrelated targets may not share groups. '
        'Missing observed geometry, fragmented ownership, or a wrong region must not pass just because its name matches. Separate '
        'insufficient photographic evidence from visible reconstruction defects. Check complementary views. '
        'Do not judge 2mm CAD accuracy from images. These photos use estimated camera poses, so explain uncertainty. '
        'Do not assume a successful edit command proves identity. If the inventory declares units with alternative options, '
        'judge each target within its stated decomposition; a coherent permitted compound target is not wrong merely because '
        'another permitted option splits it. Inventory: ' + json.dumps(inventory) +
        '\nCandidate group descriptions: ' + json.dumps([dict(name=r['name'], description=r['description']) for r in packet['parts']]),
        images, review_schema, cfg)
    counts = summarize_targets(inventory, review, edit_audit)
    result = dict(protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                  inventory_sha256=hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
                  prediction_sha256=packet['source_mesh_sha256'], evidence_version=packet.get('evidence_version','legacy'),
                  evidence_manifest_sha256=hashlib.sha256((a.review_packet/'manifest.json').read_bytes()).hexdigest(),
                  model=cfg.model, reasoning_effort=cfg.reasoning_effort,
                  inventory_created_without_prediction=True, human_reviewed=False, GT_used=False,
                  evidence_layout=packet.get('evidence_layout','source_aligned_photo_mask_group'),
                  review_evidence=('overview_and_native_crops' if any('_detail.' in r['path'] for r in json.loads((a.output/'group_review_inputs.json').read_text())['images']) else 'overview'),
                  **counts,
                  scope='Single-object development model review, not formal acceptance or original Procedura scores. Multi-group targets require bound joint edit probes. No CAD count/2mm gate.',
                  limitations=['Same underlying model family may share biases', 'Input-view review, not held-out identity validation',
                               'Image review cannot establish invisible manufacturing boundaries or metric precision'])
    (a.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
