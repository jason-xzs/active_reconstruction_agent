"""Resolve Blender OBJ's space-to-underscore export without guessing identities."""
from copy import deepcopy


def resolve_obj_groups(exported_names, scene_names):
    scene_names = list(scene_names)
    if len(scene_names) != len(set(scene_names)):
        raise ValueError('Duplicate scene object identity')
    mapping = {}
    for exported in set(exported_names):
        matches = [name for name in scene_names
                   if exported == name or exported == name.replace(' ', '_')]
        if len(matches) != 1:
            raise ValueError(f'OBJ group {exported!r} has {len(matches)} possible scene objects; explicit export mapping required')
        mapping[exported] = matches[0]
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('Several exported groups resolve to one scene object')
    return mapping


def review_scene_identities(review, edit_audit):
    mapping = resolve_obj_groups(
        [name for row in review['targets'] for name in row['predicted_groups']],
        [row['target'] for row in edit_audit['results']])
    normalized = deepcopy(review)
    for row in normalized['targets']:
        row['predicted_groups'] = [mapping[name] for name in row['predicted_groups']]
    return normalized, mapping
