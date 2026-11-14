"""Check that a manual quality decision still refers to the delivered artifacts."""
import hashlib
import json
from pathlib import Path


def current_visual_review(run):
    run = Path(run)
    path = run / 'visual_review.json'
    if not path.is_file():
        return {'quality_pass': None, 'reason': 'manual_review_absent'}
    try:
        review = json.loads(path.read_text())
        if not isinstance(review, dict):
            return {'quality_pass': None, 'reason': 'manual_review_unreadable'}
        hashes = review.get('artifacts_sha256', {})
        if not isinstance(hashes, dict) or not hashes.get('mesh.ply'):
            return {'quality_pass': None, 'reason': 'review_not_bound_to_mesh'}
        mismatched = []
        for name, expected in hashes.items():
            artifact = run / name
            if (not artifact.resolve().is_relative_to(run.resolve()) or not artifact.is_file()
                    or hashlib.sha256(artifact.read_bytes()).hexdigest() != expected):
                mismatched.append(name)
        if mismatched:
            return {'quality_pass': None, 'reason': 'review_artifacts_changed', 'mismatched': mismatched}
        decision = review.get('quality_pass')
        if type(decision) is not bool:
            return {'quality_pass': None, 'reason': 'manual_decision_absent'}
        # A recorded rejection can remain a rejection with partial evidence.
        # Positive acceptance must bind the delivered geometry, appearance and
        # independent comparisons; a matching mesh alone cannot certify texture.
        if decision:
            required = {'mesh.ply', 'geometry_comparison.png', 'asset_comparison.png'}
            required.update(name for name in ('mesh.glb', 'mesh.obj', 'mesh.mtl', 'scene.blend',
                                             'texture.png', 'metrics.json', 'lpips.json')
                            if (run / name).is_file())
            missing = sorted(required - hashes.keys())
            if missing:
                return {'quality_pass': None, 'reason': 'positive_review_missing_artifact_hashes', 'missing': missing}
        return {'quality_pass': decision, 'reason': 'recorded_review_artifacts_match',
                'visual_review': 'visual_review.json', 'checked_artifacts': len(hashes)}
    except (OSError, ValueError, TypeError):
        return {'quality_pass': None, 'reason': 'manual_review_unreadable'}
