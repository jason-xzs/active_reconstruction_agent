"""Adopt corrected review evidence only after the entire frozen audit completes."""
import hashlib
import json
from pathlib import Path


def complete_orientation_reviews(root):
    root=Path(root);protocol=root/'orientation_review_protocol.json'
    if not protocol.exists():return {}
    tasks=json.loads(protocol.read_text())['tasks'];rows=[]
    for shard in (0,1):
        path=root/f'orientation_review{shard}/status.json'
        if not path.exists():return {}
        state=json.loads(path.read_text())
        if state['state']!='completed':return {}
        rows+=state['objects']
    if len(rows)!=len(tasks) or any(r['state']!='completed' for r in rows):return {}
    indexed={r['id']:r for r in rows}
    if len(indexed)!=len(rows) or set(indexed)!={t['id'] for t in tasks}:
        raise ValueError('Orientation audit identities differ from frozen protocol')
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    result={}
    for task in tasks:
        row=indexed[task['id']];score=Path(row['score']);new=json.loads(score.read_text())
        previous=Path(task['previous_score']);old=json.loads(previous.read_text())
        if digest(previous)!=task['previous_score_sha256']:
            raise ValueError('Original review changed after orientation audit declaration')
        if (digest(Path(task['partition'])/'mesh.obj')!=new['prediction_sha256']
                or new['prediction_sha256']!=old['prediction_sha256']
                or new['inventory_sha256']!=old['inventory_sha256']
                or new.get('evidence_version')!='opposite_hemispheres_v2'):
            raise ValueError('Corrected review is stale or changed its inventory/evidence')
        result[task['id']]=dict(required_units=new['required_semantic_units'],
            supported_units=len(new['supported_required_units']),
            editable_units=len(new['correct_unit_with_four_individual_edit_probes']),
            score=str(score),evidence_version=new['evidence_version'])
    return result


def complete_edit_operation_reviews(root):
    """Adopt all-method deterministic edit fixes only after the whole replay."""
    root=Path(root);protocol=root/'edit_scale_replay/protocol.json';status=root/'edit_scale_replay/status.json'
    if not protocol.exists() or not status.exists():return {}
    tasks=json.loads(protocol.read_text())['tasks'];report=json.loads(status.read_text())
    if report['state']!='completed':return {}
    rows=report['objects'];indexed={r['id']:r for r in rows}
    if len(indexed)!=len(tasks) or len(rows)!=len(tasks) or set(indexed)!={r['id'] for r in tasks}:
        raise ValueError('Edit replay identities differ from the declared complete cohort')
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result={}
    for task in tasks:
        row=indexed[task['id']]
        if row['state']!='completed':return {}
        partition=Path(task['partition']);old=json.loads(Path(task['score']).read_text())
        new=json.loads(Path(row['new_score']).read_text())
        if (digest(partition/'scene.blend')!=task['source_scene_sha256']
                or digest(partition/'mesh.obj')!=task['source_mesh_sha256']
                or digest(task['score'])!=task['old_score_sha256']
                or new['inventory_sha256']!=old['inventory_sha256']
                or new['prediction_sha256']!=old['prediction_sha256']
                or new['required_semantic_units']!=old['required_semantic_units']
                or set(new['supported_required_units'])!=set(old['supported_required_units'])
                or new.get('dimension_operation')!='world_axis_transform_after_modifiers_v2'):
            raise ValueError('Edit replay source or semantic evidence changed')
        result[task['id']]=dict(required_units=new['required_semantic_units'],
            supported_units=len(new['supported_required_units']),editable_units=len(new['correct_unit_with_four_individual_edit_probes']),
            score=row['new_score'],evidence_version=new['evidence_version'],dimension_operation=new['dimension_operation'])
    return result
