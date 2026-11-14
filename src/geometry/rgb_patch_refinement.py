"""Bounded image-warp refinement of an existing visible surface.

This is a conditional RGB hypothesis, not triangulated depth or a semantic
oracle. Cameras remain fixed. The first view's rays fix lateral position;
smooth depth controls are fitted against another acquired image. No GT input.
"""
import numpy as np


def native_crop(view, root):
    """Recover native RGB and intrinsics without treating upsampling as detail."""
    from PIL import Image
    from pathlib import Path
    root = Path(root)
    if view.get('pixel_center_convention')!='integer_center_half_pixel_resize':
        raise ValueError('Native recovery requires a declared pixel-center resize convention')
    box = np.asarray(view['raw_context_crop'], int)
    scale = np.asarray(view['resize_scale_xy'], float)
    image = np.asarray(Image.open(root / view['raw_context']).convert('RGB'))
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        raise ValueError('Native crop lies outside the recorded RGB')
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid recorded resize scale')
    v = dict(view)
    k = np.asarray(view['intrinsics'], float)
    v['intrinsics'] = np.r_[k[:2] / scale, (k[2:] + .5) / scale - .5].tolist()
    v.update(width=int(x1-x0), height=int(y1-y0))
    return image[y0:y1, x0:x1].copy(), v


def ray_points(view, uv, depth):
    fx, fy, cx, cy = view['intrinsics']
    rays = np.c_[(uv[:, 0]-cx)/fx, (uv[:, 1]-cy)/fy, np.ones(len(uv))]
    return (rays * np.asarray(depth)[:, None]) @ np.asarray(view['camera_rotation_ros_to_object']).T + view['camera_position_object']


def fit_depth_warp(mesh, reference_rgb, reference_view, target_rgb, target_view,
                   roi_xyxy, max_displacement_m=.004, iterations=240, device='cpu',
                   reference_mask=None, target_mask=None):
    """Fit a smooth 6x6 depth field and return a reusable mesh-bound field.

    Input ROI is explicitly selected from the acquired RGB. The cosine taper
    fixes its boundary. Every finite pixel contributes to the fit; checkerboard
    validation is only a held-out-pixel diagnostic, NOT an independent view.
    """
    import torch
    import torch.nn.functional as F
    from geometry.model_ray_visibility import ModelRayVisibility
    from geometry.local_surface import surface_signature
    if not 0 < max_displacement_m <= .006 or not 1 <= iterations <= 600:
        raise ValueError('Invalid bounded refinement budget')
    for image,view in ((reference_rgb,reference_view),(target_rgb,target_view)):
        if np.shape(image)!=(view['height'],view['width'],3):
            raise ValueError('RGB must match the calibrated native view dimensions')
    if reference_view.get('phase') != 'pregrasp' or target_view.get('phase') != 'pregrasp':
        raise ValueError('This refinement requires two clean static references')
    if np.linalg.norm(np.asarray(reference_view['camera_position_object'])-target_view['camera_position_object'])<.005:
        raise ValueError('Refinement needs distinct calibrated camera positions')
    box = np.asarray(roi_xyxy, int)
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= reference_view['width'] and 0 <= y0 < y1 <= reference_view['height']):
        raise ValueError('Invalid reference ROI')
    h, w = y1-y0, x1-x0
    if min(h, w) < 12 or max(h, w) > 256:
        raise ValueError('Local refinement needs a 12..256 pixel native ROI')
    y, x = np.mgrid[y0:y1, x0:x1]
    uv = np.c_[x.ravel(), y.ravel()]
    eye = np.asarray(reference_view['camera_position_object'])
    unit = ray_points(reference_view, uv, np.ones(len(uv))) - eye
    far = float(np.linalg.norm(np.asarray(mesh.bounds)-eye, axis=1).max()) + .1
    lengths = ModelRayVisibility(mesh.vertices, mesh.faces).first_hit_distance(eye, eye+unit, extra_distance_m=far)
    depth = lengths / np.linalg.norm(unit, axis=1)
    valid = np.isfinite(depth)
    if valid.sum() < len(depth)*.8:
        raise ValueError('ROI contains too much background or unsupported surface')
    depth[~valid] = np.median(depth[valid])
    rest = ray_points(reference_view, uv, depth)
    import cv2
    if reference_mask is None or target_mask is None:
        raise ValueError('Both aligned target masks are required for RGB refinement')
    if np.shape(reference_mask)!=np.shape(reference_rgb)[:2] or np.shape(target_mask)!=np.shape(target_rgb)[:2]:
        raise ValueError('RGB and target masks must share native dimensions')
    valid &= np.asarray(reference_mask,bool)[y.ravel(),x.ravel()]
    peer_eye=np.asarray(target_view['camera_position_object'])
    peer_pc=(rest-peer_eye)@np.asarray(target_view['camera_rotation_ros_to_object'])
    peer_k=np.asarray(target_view['intrinsics'])
    peer_uv=peer_pc[:,:2]/np.maximum(peer_pc[:,2:],1e-9)*peer_k[:2]+peer_k[2:]
    peer_ij=np.rint(peer_uv).astype(int)
    inside=(peer_pc[:,2]>.005)&(peer_ij[:,0]>=0)&(peer_ij[:,0]<target_view['width'])&(peer_ij[:,1]>=0)&(peer_ij[:,1]<target_view['height'])
    peer_allowed=np.zeros(len(rest),bool);ids=np.flatnonzero(inside)
    peer_mask=cv2.erode(np.asarray(target_mask,np.uint8),np.ones((5,5),np.uint8))>0
    peer_allowed[ids]=peer_mask[peer_ij[ids,1],peer_ij[ids,0]]
    peer_allowed &= ModelRayVisibility(mesh.vertices,mesh.faces).visible(peer_eye,rest,tolerance_m=.0005)
    valid &= peer_allowed
    if valid.sum()<60:
        raise ValueError('Insufficient mutually visible native RGB support')
    supported_pixels=int(valid.sum())
    training_pixels=valid & ((x.ravel()+y.ravel())%3!=0)
    if min(int(training_pixels.sum()),int((valid & ~training_pixels).sum()))<20:
        raise ValueError('Insufficient separate training and held-out pixel support')
    # Fix the whole ROI rim, even when image evidence is ambiguous.
    a = np.sin(np.linspace(0, np.pi, w))**2
    b = np.sin(np.linspace(0, np.pi, h))**2
    taper = np.outer(b, a).astype(np.float32)
    tensor = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
    base = tensor(rest).reshape(h, w, 3)
    directions = tensor(unit).reshape(h, w, 3)
    target = tensor(np.asarray(target_rgb)/255.).permute(2, 0, 1)[None]
    reference = tensor(np.asarray(reference_rgb)[y0:y1, x0:x1]/255.).permute(2, 0, 1)[None]
    rot = tensor(target_view['camera_rotation_ros_to_object'])
    center = tensor(target_view['camera_position_object'])
    k = tensor(target_view['intrinsics'])
    weight = tensor(taper)[None, None]
    valid = tensor(valid.reshape(h, w))[None, None]
    training = tensor(((x+y) % 3 != 0).astype(float))[None, None] * valid
    testing = valid - training
    controls = torch.zeros((1, 1, 6, 6), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([controls], lr=.035)
    def warp(field, with_support=False):
        points = base + directions * field[0, 0, :, :, None]
        pc = (points-center) @ rot
        pixels = pc[:, :, :2] / pc[:, :, 2:] * k[:2] + k[2:]
        size = tensor([target_view['width'], target_view['height']])
        grid = 2*(pixels+.5)/size-1
        image=F.grid_sample(target, grid[None], align_corners=False, padding_mode='border')
        if with_support:
            support=F.grid_sample(tensor(target_mask)[None,None],grid[None],align_corners=False,padding_mode='zeros')
            return image,support
        return image
    def errors(image):
        # Local contrast reduces exposure sensitivity while retaining markings.
        def normalized(t):
            gray = t.mean(1, keepdim=True)
            mean = F.avg_pool2d(gray, 7, stride=1, padding=3)
            variance = F.avg_pool2d(gray*gray, 7, stride=1, padding=3)-mean*mean
            return (gray-mean)/torch.sqrt(torch.clamp(variance, min=.0004))
        return torch.sqrt((normalized(image)-normalized(reference))**2+.01)
    history = []
    with torch.no_grad():
        initial = errors(warp(torch.zeros_like(weight)))
        before = [float((initial*m).sum()/m.sum()) for m in (training, testing)]
    for step in range(iterations):
        field = F.interpolate(torch.tanh(controls), size=(h, w), mode='bicubic', align_corners=True)
        field = torch.clamp(field, -1, 1)*max_displacement_m*weight
        e = errors(warp(field))
        # Smooth controls and small displacement select a bounded hypothesis.
        smooth = (controls[:, :, 1:]-controls[:, :, :-1]).square().mean() + (controls[:, :, :, 1:]-controls[:, :, :, :-1]).square().mean()
        loss = (e*training).sum()/training.sum()+.015*smooth+.02*controls.square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step % 40 == 0: history.append(float(loss.detach()))
    with torch.no_grad():
        field = torch.clamp(F.interpolate(torch.tanh(controls), size=(h, w), mode='bicubic', align_corners=True), -1, 1)*max_displacement_m*weight
        image,support = warp(field,with_support=True);e = errors(image)
        after = [float((e*m).sum()/m.sum()) for m in (training, testing)]
        support_fraction=float(((support>.95)*valid).sum()/valid.sum())
    accepted=bool(after[0]<before[0]-.001 and after[1]<before[1]-.001 and support_fraction>=.98)
    return {'field_m':field[0, 0].cpu().numpy(), 'reference_depth_m':depth.reshape(h, w),
        'rgb_hypothesis_accepted':np.array(accepted),
        'reference_view_json':np.array(__import__('json').dumps(reference_view)),
        'roi_xyxy':box, 'surface_signature':np.array(surface_signature(mesh.vertices, mesh.faces)),
        'report':{'GT_read':False, 'sensor_depth_used':False, 'iterations':iterations,
            'before_train_and_holdout_pixel_error':before, 'after_train_and_holdout_pixel_error':after,
            'loss_history':history, 'maximum_depth_adjustment_m':float(field.abs().max()),
            'initial_mutually_visible_pixels':supported_pixels,
            'final_target_mask_support_fraction':support_fraction,
            'accepted_RGB_hypothesis':accepted,
            'acceptance_scope':'Both training and held-out-pixel errors decrease by >0.001 and >=98% of fixed valid samples stay in the target mask. Engineering regression gate, not asset accuracy.',
            'independent_view_validation':False,
            'scope':'Conditional image-warp hypothesis from two fixed native RGB views. Held-out pixels share images; not independent depth evidence or a quality pass.'},
        'before_warp':warp(torch.zeros_like(weight)).detach()[0].permute(1, 2, 0).cpu().numpy(),
        'after_warp':image[0].permute(1, 2, 0).cpu().numpy()}


def apply_depth_warp(vertices, faces, plan, support_depth_m=.008):
    """Move the existing front surface, so no additive primitive stays buried."""
    import json
    from scipy.ndimage import map_coordinates
    from geometry.local_surface import surface_signature
    vertices = np.asarray(vertices, float)
    if not bool(plan.get('rgb_hypothesis_accepted',False)):
        raise ValueError('RGB refinement failed its held-out-pixel regression check')
    if not np.isfinite(plan['field_m']).all() or not np.isfinite(plan['reference_depth_m']).all():
        raise ValueError('Nonfinite refinement field')
    if surface_signature(vertices, faces) != str(plan['surface_signature']):
        raise ValueError('Refinement plan belongs to a different surface')
    view = json.loads(str(plan['reference_view_json']))
    eye = np.asarray(view['camera_position_object']);rot = np.asarray(view['camera_rotation_ros_to_object'])
    pc = (vertices-eye) @ rot;fx, fy, cx, cy = view['intrinsics']
    uv = pc[:, :2]/np.maximum(pc[:, 2:], 1e-9)*[fx, fy]+[cx, cy]
    x0, y0, x1, y1 = plan['roi_xyxy']
    selected = (uv[:, 0]>=x0)&(uv[:, 0]<=x1-1)&(uv[:, 1]>=y0)&(uv[:, 1]<=y1-1)&(pc[:, 2]>.005)
    if not .004 <= support_depth_m <= .02:
        raise ValueError('Invalid continuous surface support depth')
    max_field=float(np.max(np.abs(plan['field_m'])))
    if 1-1.5*max_field/support_depth_m <= .25:
        raise ValueError('Depth warp could reverse the ordering of points on a ray')
    ids = np.flatnonzero(selected)
    depth = map_coordinates(plan['field_m'], [uv[ids, 1]-y0, uv[ids, 0]-x0], order=1, mode='constant')
    front = map_coordinates(plan['reference_depth_m'], [uv[ids, 1]-y0, uv[ids, 0]-x0], order=1, mode='nearest')
    # A binary first-hit gate tears the displacement field along creases.
    # Extend smoothly behind the visible surface, and vanish before the back.
    weight=np.clip(1-np.maximum(pc[ids,2]-front,0)/support_depth_m,0,1)
    depth*=weight*weight*(3-2*weight)
    result = vertices.copy();result[ids] += (vertices[ids]-eye)/pc[ids, 2:] * depth[:, None]
    return result, {'changed_vertices':int((np.linalg.norm(result-vertices, axis=1)>1e-9).sum()),
        'max_displacement_m':float(np.linalg.norm(result-vertices, axis=1).max(initial=0)),
        'faces_unchanged':True, 'minimum_ray_order_derivative_bound':1-1.5*max_field/support_depth_m,
        'scope':'Continuous local surface deformation with fixed camera rays and topology; not an independent target-shape or triangle-intersection certificate.'}
