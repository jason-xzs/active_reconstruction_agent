"""Fresh clean-RGB/gray-only veto, separate from the continuing VIGA verifier."""
import base64
import hashlib
import json
from pathlib import Path
from PIL import Image

PROMPT=('Independently compare the actual target RGB against the CURRENT texture-free gray mesh in identical calibrated views. '
    'There is no prior correctness verdict and no reference/ground-truth mesh. Do not infer that a geometry named measured is accurate. '
    'Each view includes predicted masked RGB, unmasked RGB context, and current gray geometry. The segmentation is an estimate, '
    'not a geometric reference: use unmasked RGB to distinguish physical shape from mask cutouts, background remnants, antialiasing and upscaled pixels. '
    'Small jagged mask edges or isolated protrusions count as ambiguous unless the original unmasked views establish a physical component. '
    'Identify the main visible body and distinctive components. Compare actual 3D relief, convex/concave/flat/aperture shape and silhouette, '
    'rather than color, shadow or a familiar object template. Color markings in RGB alone do not prove relief: use multiple oblique views, '
    'and mark ambiguous when evidence is insufficient. Do not mistake a hollow/dented/missing gray component for an existing convex part. '
    'Report at least three image-grounded features with view IDs and an evidence explanation. Explicitly separate visible mismatches, '
    'ambiguous relief and unseen regions. Assess coarse geometric fidelity, not fur/albedo reproduction. '
    'visible_geometry_acceptable is false if any clearly visible structural feature is geometrically mismatched. '
    'This is an independent diagnostic, not permission to claim a complete reconstruction. Call submit_geometry_review exactly once.')


def raw_context_crop(view,calibration):
    """Recover the RGB-only crop transform from the two calibrated intrinsics."""
    explicit=view.get('raw_context_crop')
    if explicit is not None:
        if (isinstance(explicit,list) and len(explicit)==4 and all(type(v) is int for v in explicit)
                and 0<explicit[2]-explicit[0]<=32768 and 0<explicit[3]-explicit[1]<=32768):
            return list(explicit)
        return None
    matches=[r for r in calibration.get('color_observations',[])
             if r.get('step')==view.get('capture_index') and r.get('camera')==view.get('source_camera')]
    if len(matches)!=1 or len(view.get('intrinsics',[]))!=4:return None
    original=matches[0].get('intrinsics',[])
    if len(original)!=4:return None
    fx,fy,cx,cy=original;vfx,vfy,vcx,vcy=view['intrinsics']
    if min(fx,fy,vfx,vfy)<=0:return None
    scale=vfx/fx
    if abs(vfy/fy-scale)>1e-6:return None
    width=view.get('width');height=view.get('height')
    if not width or not height:return None
    # prepare_views uses an integer square crop, then one isotropic resize.
    shift=.5 if view.get('pixel_center_convention')=='integer_center_half_pixel_resize' else 0.
    x=cx+shift-(vcx+shift)/scale;y=cy+shift-(vcy+shift)/scale;w=width/scale;h=height/scale
    values=[x,y,w,h]
    if any(abs(value-round(value))>1e-4 for value in values):return None
    x,y,w,h=map(round,values)
    if w<=0 or h<=0:return None
    return [x,y,x+w,y+h]


def schema():
    from policy.viga_adapter import tool_schema
    fields={'visible_geometry_acceptable':{'type':'boolean'},'features':{'type':'array','items':{'type':'object',
        'properties':{'part':{'type':'string'},'view_ids':{'type':'array','items':{'type':'integer'}},
            'RGB_shape_evidence':{'type':'string'},'current_gray_shape':{'type':'string'},
            'judgment':{'type':'string','enum':['matches','mismatch','ambiguous']},'explanation':{'type':'string'}},
        'required':['part','view_ids','RGB_shape_evidence','current_gray_shape','judgment','explanation'],'additionalProperties':False}},
        'unseen_regions':{'type':'array','items':{'type':'string'}},'suggested_RGB_evidence_or_local_repair':{'type':'string'}}
    return tool_schema('submit_geometry_review','Report independently observed geometric fidelity',fields)


def request_review(output,calibration,rendered_images,model,transport,client):
    output=Path(output);pairs=[];inputs=[]
    if len(rendered_images)!=len(calibration['views']):raise ValueError('Gray review requires paired current view IDs')
    for view,render in zip(calibration['views'],rendered_images):
        if view.get('phase')!='pregrasp':continue
        raw=output/'inputs'/view.get('raw_context','__missing_raw_context__')
        if not raw.is_file():continue
        crop=raw_context_crop(view,calibration)
        for role,suffix,path,box in [('Predicted masked target RGB','rgb',output/'inputs'/view['image'],None),
                          ('Unmasked RGB '+('at identical calibrated crop' if crop else 'full camera context'),'raw',raw,crop),
                          ('Current gray geometry only','gray',Path(render).parent/'geometry'/Path(render).name,None)]:
            size=[view.get('width',512),view.get('height',512)] if box else None
            pairs.append((view['id'],role,suffix,path,box,size))
            inputs.append({'view_id':view['id'],'role':role,'source':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                           'crop_box':box,'resize':size})
    if len({row['view_id'] for row in inputs})<2:
        return {'status':'unavailable','reason':'fewer_than_two_clean_views_with_unmasked_RGB','view_ids':[]}
    key=hashlib.sha256(json.dumps({'inputs':inputs,'prompt':PROMPT,'model':model},sort_keys=True).encode()).hexdigest()
    directory=output/'geometry_reviews'/key[:20];report_file=directory/'report.json'
    if report_file.exists():
        cached=json.loads(report_file.read_text())
        if cached.get('input_signature')!=key:raise ValueError('Gray review cache signature differs')
        return cached
    directory.mkdir(parents=True,exist_ok=True);(directory/'prompt.txt').write_text(PROMPT+'\n')
    content=[{'type':'text','text':PROMPT}]
    for row,(view_id,role,suffix,path,box,size) in zip(inputs,pairs):
        rgba=Image.open(path).convert('RGBA');white=Image.new('RGBA',rgba.size,'white');white.alpha_composite(rgba)
        if box:
            cropped=Image.new('RGBA',(box[2]-box[0],box[3]-box[1]),'white')
            cropped.paste(white,(-box[0],-box[1]));white=cropped.resize(tuple(size),Image.Resampling.LANCZOS)
        dest=directory/f'view_{view_id}_{suffix}.png';white.convert('RGB').save(dest)
        row.update(sent_image=str(dest),sent_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        content.extend([{'type':'text','text':f'View {view_id} / {role} / clean pregrasp'},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(dest.read_bytes()).decode()}}])
    (directory/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    response=transport.call('independent_gray_geometry_critic',client,{'model':model,
        'messages':[{'role':'user','content':content}],'tools':[schema()]},1)
    verdict=json.loads(response[0].choices[0].message.tool_calls[0].function.arguments)
    report={'status':'completed','input_signature':key,'view_ids':sorted({r['view_id'] for r in inputs}),
        'GT_read':False,'robot_executed':False,'generated_texture_supplied':False,'prior_verdict_supplied':False,
        'verdict':verdict,'report_path':str(report_file),
        'scope':'Fresh independent clean-view RGB/gray prompt/context. A veto can expose visible geometry errors; a pass cannot establish hidden-region accuracy or global completeness.'}
    report_file.write_text(json.dumps(report,indent=2)+'\n');return report


def apply_veto(feedback,review):
    result=dict(feedback);result['independent_gray_geometry_review']=review
    if review.get('status')!='completed':
        result.update(visible_geometry_acceptable=False,complete=False,quality_gate='Independent clean geometry audit unavailable.')
        return result
    verdict=review.get('verdict',{});features=verdict.get('features',[]);ids=set(review.get('view_ids',[]))
    valid=(type(verdict.get('visible_geometry_acceptable')) is bool and isinstance(features,list) and len(features)>=3
           and all(isinstance(f,dict) and f.get('view_ids') and all(type(i) is int and i in ids for i in f['view_ids'])
                   and f.get('judgment') in ('matches','mismatch','ambiguous') for f in features))
    if not valid:
        result.update(visible_geometry_acceptable=False,complete=False,quality_gate='Independent gray audit lacks valid image-grounded feature evidence.')
        return result
    mismatches=[f for f in features if f['judgment']=='mismatch']
    if mismatches or verdict['visible_geometry_acceptable'] is False:
        result.update(visible_geometry_acceptable=False,complete=False,quality_gate='Independent clean gray-geometry veto.')
        result['visible_part_checks']=[*feedback.get('visible_part_checks',[]),*[
            {'part':f['part'],'view_ids':f['view_ids'],'evidence_status':'visible',
             'observed_shape':f.get('RGB_shape_evidence',''),'generated_gray_shape':f.get('current_gray_shape',''),
             'matches_visible_evidence':False,'source':'independent_gray_geometry_critic'} for f in mismatches]]
        result['prior_verifier_edit_suggestion']=feedback.get('edit_suggestion','')
        result['visual_difference']='Independent gray review rejected visible geometry: '+json.dumps(mismatches)
        result['edit_suggestion']=('Visible geometry remains rejected. Any preceding instruction to ACCEPT or preserve a mismatched component is superseded by this image-grounded review. '
            +verdict.get('suggested_RGB_evidence_or_local_repair',''))
    # A clean-view pass never promotes a rejection or clears unseen-region flags.
    return result
