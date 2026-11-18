"""Compare the rendered asset with its source photographs, without ground truth."""
import numpy as np


def image_discrepancy(source,render,measured_depth,rendered_depth,scene_depth=None,occlusion_margin_m=.005):
    foreground=np.isfinite(measured_depth)&(measured_depth>0)
    rendered=np.isfinite(rendered_depth)&(rendered_depth>0)
    overlap=foreground&rendered
    color=np.abs(source.astype(float)-render.astype(float)).mean(axis=-1)
    result=dict(source_pixels=int(foreground.sum()),
        rendered_coverage=float(overlap.sum()/max(1,foreground.sum())),
        depth_median_mm=float(np.median(abs(rendered_depth[overlap]-measured_depth[overlap]))*1000) if overlap.any() else None,
        mean_RGB_error_255=float(color[overlap].mean()) if overlap.any() else None,
        rendered_outside_source_mask_fraction=float((rendered&~foreground).sum()/max(1,rendered.sum())),
        source='Source-image consistency at estimated poses, not independent accuracy. Outside-mask geometry may be occluded by a nearer measured surface, leakage, or a source-mask omission; inspect RGB and depth before changing it.')
    if scene_depth is not None:
        if scene_depth.shape!=measured_depth.shape:raise ValueError('Scene depth must use the same processed camera')
        outside=rendered&~foreground;known=np.isfinite(scene_depth)&(scene_depth>0)
        hidden=outside&known&(scene_depth+occlusion_margin_m<rendered_depth)
        denominator=max(1,rendered.sum())
        result.update(measured_occluded_outside_fraction=float(hidden.sum()/denominator),
            unexplained_outside_source_fraction=float((outside&known&~hidden).sum()/denominator),
            outside_without_scene_depth_fraction=float((outside&~known).sum()/denominator),
            occlusion_margin_m=occlusion_margin_m,
            occlusion_note='A nearer measured surface explains visibility only. It does not certify the hidden object surface or repair pose errors.')
    return result


def resample_scene_depth(native,native_k,processed_k,shape):
    yy,xx=np.indices(shape);fx,fy,cx,cy=processed_k;nfx,nfy,ncx,ncy=native_k
    x=np.rint((xx-cx)/fx*nfx+ncx).astype(int);y=np.rint((yy-cy)/fy*nfy+ncy).astype(int)
    valid=(x>=0)&(x<native.shape[1])&(y>=0)&(y<native.shape[0]);result=np.zeros(shape,dtype=float);result[valid]=native[y[valid],x[valid]];return result


def priority_views(views,limit=3):
    if not views or limit<=0:return []
    def severity(row):
        return (1-row.get('rendered_coverage',0)
            +row.get('unexplained_outside_source_fraction',row.get('rendered_outside_source_mask_fraction',0))
            +(row.get('mean_RGB_error_255') or 0)/255)
    selected=[]
    # Preserve one example of each failure type; many bad silhouettes must not
    # crowd the worst color mismatch out of the model's existing image budget.
    for key in (lambda r:r.get('mean_RGB_error_255') or 0,
                lambda r:r.get('unexplained_outside_source_fraction',r.get('rendered_outside_source_mask_fraction',0)),
                lambda r:1-r.get('rendered_coverage',0)):
        winner=max(views,key=key)['view_id']
        if winner not in selected:selected.append(winner)
        if len(selected)>=limit:return selected
    for row in sorted(views,key=lambda r:(-severity(r),r['view_id'])):
        if row['view_id'] not in selected:selected.append(row['view_id'])
        if len(selected)>=limit:break
    return selected
