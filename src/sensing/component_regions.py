"""Agent-drawn component regions in original photograph coordinates.

An explicit inclusion replaces SAM, never the measured object foreground.
This selects observed pixels; it neither invents geometry nor proves identity.
"""
import numpy as np
from PIL import Image, ImageDraw


REGION_FIELDS = ('include_polygons_xy_1000', 'exclude_polygons_xy_1000')


def validate_regions(seed):
    for key in REGION_FIELDS:
        polygons = seed.get(key, [])
        if not isinstance(polygons, list) or len(polygons) > 12:
            raise ValueError('Use at most 12 component polygons per field')
        for polygon in polygons:
            points = np.asarray(polygon, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 40
                    or not np.isfinite(points).all() or (points < 0).any() or (points > 1000).any()):
                raise ValueError('Component polygons require 3..40 finite full-image vertices in 0..1000')
            area = abs(np.dot(points[:, 0], np.roll(points[:, 1], 1))
                       - np.dot(points[:, 1], np.roll(points[:, 0], 1))) / 2
            if area <= 0:
                raise ValueError('Component polygon has zero area')


def component_region_mask(seed, foreground, sam_mask=None):
    validate_regions(seed)
    foreground = np.asarray(foreground, dtype=bool)
    if foreground.ndim != 2:
        raise ValueError('Component foreground must be a 2D mask')
    h, w = foreground.shape

    def raster(polygons):
        canvas = Image.new('1', (w, h))
        draw = ImageDraw.Draw(canvas)
        for polygon in polygons:
            draw.polygon([tuple(p) for p in np.asarray(polygon) / 1000 * [w, h]], fill=1)
        return np.asarray(canvas, dtype=bool)

    inclusions = seed.get(REGION_FIELDS[0], [])
    if inclusions:
        selected = raster(inclusions)
    else:
        if sam_mask is None or np.shape(sam_mask) != foreground.shape:
            raise ValueError('SAM mask required when no explicit inclusion is supplied')
        selected = np.asarray(sam_mask, dtype=bool)
    return selected & foreground & ~raster(seed.get(REGION_FIELDS[1], []))


def resolve_component_ownership(parts, masks):
    """Apply explicit agent exclusions simultaneously, never infer precedence."""
    names={part['name']:i for i,part in enumerate(parts)}
    if len(names)!=len(parts) or len(parts)!=len(masks):raise ValueError('Invalid component identities')
    exclusions={part['name']:part.get('exclude_component_names',[]) for part in parts}
    def visit(name,stack):
        if name in stack:raise ValueError('Cyclic component exclusions')
        for child in exclusions[name]:
            if child not in names:raise ValueError('Unknown excluded component')
            visit(child,stack|{name})
    for name in names:visit(name,set())
    result=[];audit=[]
    for index,part in enumerate(parts):
        group={}
        for view,original in masks[index].items():
            selected=original.copy()
            for name in exclusions[part['name']]:
                other=masks[names[name]].get(view)
                if other is not None:selected &= ~other
            group[view]=selected
            audit.append(dict(part=part['name'],view_id=view,before_pixels=int(original.sum()),
                after_pixels=int(selected.sum()),excluded_pixels=int(original.sum()-selected.sum()),
                excluded_components=exclusions[part['name']]))
        result.append(group)
    return result,audit
