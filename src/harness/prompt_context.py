"""Compact the model-facing evidence without changing executor observations."""
from copy import deepcopy


def prompt_observation(observation):
    result = deepcopy(observation)
    rows = result.pop('acquired_object_relative_views', None)
    if rows is not None:
        columns = ['step', 'camera', 'direction_object', 'distance_m']
        result['acquired_view_directions'] = {
            'columns': columns,
            'rows': [[r.get(k) for k in columns] for r in rows],
            'scope': 'All registered directions retained; not a coverage certificate.',
        }
    # Search traces are on disk; chosen actions are rechecked by the executor.
    hints = result.get('geometric_reorientation_hints', {})
    checked = hints.pop('checked_turns', None)
    if checked is not None:
        hints['checked_turn_count'] = len(checked) if isinstance(checked, list) else checked
    # Only round scores in proposed-view diagnostics, never motion coordinates,
    # measured poses, selected pixels, directions, or distance requests.
    def scores(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, float) and (key.endswith(('_score', '_fraction', '_cosine'))):
                    value[key] = round(item, 4)
                else:
                    scores(item)
        elif isinstance(value, list):
            for item in value:
                scores(item)
    scores(hints)
    scores(result.get('model_guided_reachable_views', {}))
    for row in result.get('previous_views', []):
        # Redundant poses are available in measured state and saved raw input.
        for key in ('hand_position', 'hand_quaternion_wxyz', 'optical_position'):
            row.pop(key, None)
    return result
