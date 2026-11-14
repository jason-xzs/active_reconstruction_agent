"""Show the calibrated object axes without treating view direction as surface normal."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def projected_axes(view, length=.01):
    eye = np.asarray(view['camera_position_object'], float)
    rotation = np.asarray(view['camera_rotation_ros_to_object'], float)
    intrinsics = np.asarray(view['intrinsics'], float)
    if eye.shape != (3,) or rotation.shape != (3, 3) or intrinsics.shape != (4,):
        raise ValueError('Invalid calibration shape')
    if not all(np.isfinite(x).all() for x in (eye, rotation, intrinsics)):
        raise ValueError('Nonfinite calibration')
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < .999:
        raise ValueError('Invalid optical rotation')
    if length <= 0 or min(intrinsics[:2]) <= 0 or np.linalg.norm(eye) < 1e-6:
        raise ValueError('Invalid axis length or camera')
    points = np.vstack([np.zeros(3), np.eye(3) * length])
    optical = (points - eye) @ rotation
    if np.any(optical[:, 2] <= .005):
        raise ValueError('Axis projection is behind or too close to camera')
    pixels = optical[:, :2] / optical[:, 2, None] * intrinsics[:2] + intrinsics[2:]
    direction = eye / np.linalg.norm(eye)
    return {'axis_length_m': length, 'origin_pixel': pixels[0].tolist(),
            'axis_endpoint_pixels': pixels[1:].tolist(),
            'projected_positive_axis_deltas_xy': (pixels[1:] - pixels[0]).tolist(),
            'camera_direction_from_visual_origin_object': direction.tolist(),
            'axis_toward_camera_cosines': direction.tolist()}


def write_coordinate_guides(output, calibration):
    output = Path(output)
    root = output / 'coordinate_guides'
    root.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=12)
    reports = []
    # Clean reference images retain their exact pixels. A separate lower panel
    # shows only camera/coordinate information, never a source-asset overlay.
    for view in [v for v in calibration['views'] if v.get('phase') == 'pregrasp'][:3]:
        report = projected_axes(view)
        image = Image.open(output / 'inputs' / view['image']).convert('RGB')
        if image.size != (view['width'], view['height']):
            raise ValueError('Image and calibrated projection dimensions differ')
        canvas = Image.new('RGB', (max(image.width, 512), image.height + 150), 'white')
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.line((0, image.height, canvas.width, image.height), fill='#999999')
        origin = np.array([77., image.height + 70.])
        deltas = np.asarray(report['projected_positive_axis_deltas_xy'])
        largest = np.linalg.norm(deltas, axis=1).max()
        scale = 40. / max(largest, 1e-8)
        colors = ('#bf2525', '#20813a', '#2654c7')
        draw.ellipse((*tuple(origin - 3), *tuple(origin + 3)), fill='black')
        for i, (axis, delta, color) in enumerate(zip('XYZ', deltas, colors)):
            vector = delta * scale
            end = origin + vector
            if np.linalg.norm(vector) >= 5:
                draw.line((*origin, *end), fill=color, width=3)
                unit = vector / np.linalg.norm(vector)
                side = np.array([-unit[1], unit[0]])
                draw.polygon([tuple(end), tuple(end - 8 * unit + 3 * side), tuple(end - 8 * unit - 3 * side)], fill=color)
                draw.text(tuple(end + 3), '+' + axis, fill=color, font=font)
                relation = 'arrow in image plane'
            else:
                relation = 'toward camera' if report['axis_toward_camera_cosines'][i] > 0 else 'away from camera'
            draw.text((157, image.height + 48 + 24 * i), '+' + axis + ': ' + relation, fill=color, font=font)
        draw.text((10, image.height + 8), f"View {view['id']} / {view['source_camera']} | calibrated object axes", fill='black', font=font)
        d = report['camera_direction_from_visual_origin_object']
        draw.text((10, image.height + 129), 'Camera direction XYZ: ' + ', '.join(f'{x:+.3f}' for x in d), fill='black', font=small)
        path = root / f"view_{view['id']}.png"
        canvas.save(path)
        report.update(view_id=view['id'], source_camera=view['source_camera'], image=str(path),
                      source_image_sha256=hashlib.sha256((output / 'inputs' / view['image']).read_bytes()).hexdigest())
        reports.append(report)
    result = {'views': reports, 'GT_read': False,
              'scope': 'The photo above is unchanged. The separate compass uses calibrated projection of positive object axes at the visual origin, with common display scaling. Camera direction is NOT a surface normal. Read plane equations and actual RGB to identify surfaces; never treat image-up or image-front as a fixed object axis.'}
    (root / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
