"""Declared single-camera fixture poses, independent of reference geometry."""
import numpy as np


def orbit_offsets(views, elevations_deg=None, radius_m=.30):
    if type(views) is not int or views < 3:
        raise ValueError('At least three azimuths required')
    if not np.isfinite(radius_m) or not .15 <= radius_m <= .8:
        raise ValueError('Fixture radius must be 0.15–0.8 m')
    if elevations_deg is None:
        # Preserve the original fixture protocol exactly.
        rings = [(radius_m, .22, np.degrees(np.arctan2(.22, radius_m)))]
    else:
        elevations = np.asarray(elevations_deg, float)
        if (elevations.ndim != 1 or not len(elevations) or not np.isfinite(elevations).all()
                or (elevations < 5).any() or (elevations > 80).any()
                or len(set(elevations)) != len(elevations)):
            raise ValueError('Distinct above-table elevations in [5, 80] degrees required')
        rings = [(radius_m*np.cos(np.radians(e)), radius_m*np.sin(np.radians(e)), e) for e in elevations]
    rows = []
    for ring, (horizontal, height, elevation) in enumerate(rings):
        for index in range(views):
            azimuth = 2*np.pi*index/views
            rows.append(dict(ring=ring, azimuth_deg=float(np.degrees(azimuth)), elevation_deg=float(elevation),
                offset_m=[float(horizontal*np.cos(azimuth)), float(horizontal*np.sin(azimuth)), float(height)]))
    return rows
