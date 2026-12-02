"""Bind a generator's source-photo hypothesis to the actual observations."""
import hashlib,json
from pathlib import Path


def part_plan_task(path,records):
    packet=json.loads(Path(path).read_text())
    identity=[dict(id=r['id'],rgb_sha256=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest()) for r in records]
    if packet.get('source_RGB_identity')!=identity or any(packet.get(k) is not False for k in
            ('mesh_shown_to_planner','independent_annotations_supplied','GT_supplied')):
        raise ValueError('Generator plan does not match source-only photo evidence')
    if packet.get('part_plan_is_generator_hypothesis') is not True:raise ValueError('Not a generator hypothesis')
    return (' Your earlier source-photo-only structure plan follows. It is a revisable generator hypothesis, '
        'not ground truth or an independent scoring annotation. Inspect distinct visible editing units in this plan; '
        'do not treat measurement mesh group names or a whole moving assembly as the definition of a part. '
        'Use measurements for scale and placement and build_parts for a coherent named Blender construction. '
        'Keep useful observed surface geometry, and mark inferred completion separately. A split can be attached '
        'and still independently editable. Revise a proposed boundary when source evidence contradicts it, and explain why. '
        'Review coverage and unwanted neighboring surfaces in each exported unit, not just its name.\n'+json.dumps(packet['plan']))
