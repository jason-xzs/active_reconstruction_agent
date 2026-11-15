"""Explicit image routing; legacy unlabelled recordings retain their provenance."""


def reconstruction_records(records):
    return [r for r in records if r.get('reconstruction_eligible', True) is not False
            and r.get('perception_context') != 'manipulation'
            and r.get('camera_role') != 'manipulation_only']


def assign_camera_roles(records, reconstruction_cameras):
    allowed = set(reconstruction_cameras)
    return [dict(r, reconstruction_eligible=r['camera'] in allowed,
                 camera_role='reconstruction_and_manipulation' if r['camera'] in allowed else 'manipulation_only')
            for r in records]
