"""Display rejected RGB pixel hypotheses without turning them into labels of truth."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def prompt_overlay(rgb, crop, grounding):
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = crop
    canvas = Image.fromarray(rgb).crop(crop).resize((512, 512), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas); font = ImageFont.load_default(size=15)
    evidence = []
    for field, prefix, color in [('positive_points_1000', 'P', '#00e05a'),
                                  ('negative_points_1000', 'N', '#ff3030')]:
        for i, point in enumerate(grounding.get(field, [])):
            full = np.asarray(point, float) * [w, h] / 1000
            if full.shape != (2,) or not np.isfinite(full).all():
                raise ValueError('Invalid preceding prompt coordinate')
            local = (full - [x0, y0]) * [512 / (x1-x0), 512 / (y1-y0)]
            inside = bool(np.all(local >= 0) and np.all(local < 512))
            label = prefix + str(i+1)
            evidence.append({'label': label, 'full_image_xy_pixels': full.tolist(),
                             'display_xy_pixels': local.tolist(), 'displayed': inside})
            if not inside:continue
            x, y = local
            draw.ellipse((x-5, y-5, x+5, y+5), outline='white', width=3)
            draw.line((x-5, y, x+5, y), fill=color, width=2)
            draw.line((x, y-5, x, y+5), fill=color, width=2)
            draw.text((min(x+7, 475), max(0, y-18)), label, fill=color,
                      stroke_width=1, stroke_fill='black', font=font)
    return canvas, evidence
