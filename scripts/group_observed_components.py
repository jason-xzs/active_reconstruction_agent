"""Infer component masks from acquired RGB and partition a measured mesh.

One bounded model call proposes consistent visible instances across views.
Local SAM and measured depth project those labels onto existing triangles.
No reference mesh, expected part count, or target labels enter generation.
"""
from _bootstrap import ROOT
import argparse,base64,hashlib,io,json,os,re
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from policy.agent_gateway import AgentConfig
from runtime.request_budget import RequestReservation
from runtime.response_protocol import normalize_response


def propose(inputs,views,out,records=None,crop_foreground=False):
    cfg=AgentConfig.from_env('perception')
    prompt=('Identify distinct physical components of ONE rigid assembly in these acquired images. '
        'Use the same component ID across views. Include visible repeated instances separately. '
        'A single plate has multiple faces: do not label its faces as separate parts. '
        'Do not merge a shaft, collar, plate or fastener merely because they touch or share a material. '
        'Only propose boundaries supported by visible seams, attachment interfaces or distinct geometry. '
        'Do not invent an expected component count or hidden internals. Omit a part from a view if invisible. '
        'For each component choose its clearest 2-4 views with complementary surfaces, not every available view. '
        'Supply a tight box and 1-3 positive interior points, plus optional negative points on neighboring components/background. '
        'Every supplied image is exactly 1000 by 1000 pixels. Coordinates are pixel positions 0..1000 in that full canvas, including its white margins. Return JSON via report_components. '
        'Record ambiguity as text; these are hypotheses requiring measured verification.')
    text={'type':'string'};point={'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
    def obj(properties):return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
    view_schema=obj({'view_id':{'type':'integer'},'box_xyxy_1000':{'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4},
                     'positive_points_1000':{'type':'array','items':point,'minItems':1,'maxItems':3},
                     'negative_points_1000':{'type':'array','items':point,'maxItems':5}})
    schema=obj({'parts':{'type':'array','maxItems':24,'items':obj({'name':text,'description':text,'views':{'type':'array','items':view_schema}})},'uncertainty':text})
    content=[{'type':'input_text','text':prompt}]
    crops={}
    for view in views:
        im=Image.open(inputs/view['image']).convert('RGB');width,height=im.size
        box=(0,0,width,height)
        if crop_foreground:
            mask=np.load(records[view['id']]['mask_npy']).astype(bool);y,x=np.where(mask)
            if not len(x):raise ValueError('No measured foreground to crop')
            box=(max(0,int(x.min())-24),max(0,int(y.min())-24),min(width,int(x.max())+25),min(height,int(y.max())+25))
            im=im.crop(box)
        im.thumbnail((1000,1000),Image.Resampling.LANCZOS)
        # Also enlarge small crops. A fixed canvas avoids mixed pixel and
        # normalized coordinates when native crops have different dimensions.
        scale=min(1000/im.width,1000/im.height)
        im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
        x0,y0=(1000-im.width)//2,(1000-im.height)//2
        canvas=Image.new('RGB',(1000,1000),'white');canvas.paste(im,(x0,y0))
        crops[view['id']]=dict(crop_xyxy=list(box),source_pixels=[width,height],
                              model_content_xyxy=[x0,y0,x0+im.width,y0+im.height])
        im=canvas
        buffer=io.BytesIO();im.save(buffer,format='PNG')
        content.extend([{'type':'input_text','text':f"view_id={view['id']}"},
            {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()}])
    (out/'model_view_crops.json').write_text(json.dumps(crops,indent=2))
    (out/'prompt.txt').write_text(prompt)
    body={'model':cfg.model,'reasoning':{'effort':cfg.reasoning_effort},'store':False,'max_output_tokens':7000,
          'input':[{'role':'user','content':content}],'tools':[{'type':'function','name':'report_components','description':'Visible component hypotheses and RGB segmentation seeds','parameters':schema}],
          'tool_choice':{'type':'function','name':'report_components'},'parallel_tool_calls':False}
    from openai import OpenAI
    from runtime.response_stream import terminal_response
    client=OpenAI(base_url=cfg.base_url,api_key=cfg.api_key,timeout=cfg.timeout_s,max_retries=0)
    with RequestReservation(out,'component_RGB_grounding',body) as reservation:
        raw=terminal_response(client,body)
        reservation.record(raw)
    payload=normalize_response(raw.model_dump(exclude_none=True))
    calls=[item for item in payload.get('output',[]) if item.get('type')=='function_call' and item.get('name')=='report_components']
    if len(calls)!=1:raise ValueError('One component proposal required')
    result=json.loads(calls[0]['arguments'])
    validate_proposal(result,views)
    (out/'model_proposal.json').write_text(json.dumps(result,indent=2))
    for part in result['parts']:
        for seed in part['views']:
            crop=crops[seed['view_id']]
            for key in ('positive_points_1000','negative_points_1000'):
                seed[key]=uncrop_points(seed[key],crop)
            seed['box_xyxy_1000']=np.asarray(uncrop_points(np.asarray(seed['box_xyxy_1000']).reshape(2,2),crop)).ravel().tolist()
    (out/'proposal.json').write_text(json.dumps(result,indent=2));return result


def uncrop_points(points,crop):
    if not len(points):return []
    box=np.asarray(crop['crop_xyxy']);size=np.asarray(crop['source_pixels'])
    canvas=np.asarray(crop.get('model_content_xyxy',[0,0,1000,1000]))
    local=np.clip((np.asarray(points)-canvas[:2])/(canvas[2:]-canvas[:2]),0,1)
    return ((local*(box[2:]-box[:2])+box[:2])/size*1000).tolist()


def validate_proposal(result,views):
    if not 1<=len(result['parts'])<=24:raise ValueError('No supported component proposal')
    ids={view['id'] for view in views}
    names=[part['name'].strip() for part in result['parts']]
    if len(set(names))!=len(names) or not all(names):raise ValueError('Component identities must be unique and nonempty')
    for part in result['parts']:
        if not part['views']:raise ValueError('Each component needs observed support')
        seen=set()
        for view in part['views']:
            if view['view_id'] not in ids or view['view_id'] in seen:raise ValueError('Invalid or duplicate proposal view')
            seen.add(view['view_id']);box=np.asarray(view['box_xyxy_1000'],float)
            points=np.asarray(view['positive_points_1000']+view['negative_points_1000'],float)
            if not 1<=len(view['positive_points_1000'])<=3:raise ValueError('Missing positive component evidence')
            if box.shape!=(4,) or points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(np.r_[box,points.ravel()]).all():raise ValueError('Invalid coordinates')
            if (box<0).any() or (box>1000).any() or (points<0).any() or (points>1000).any() or (box[2:]<=box[:2]).any():raise ValueError('Coordinates outside source image')


def match_records(views,records):
    """Join by calibrated pose and intrinsics, never by list order."""
    from sensing.vision_geometry import transform
    poses=[np.linalg.inv(transform(r['object_pos_xyz'],r['object_quat_wxyz']))@
           transform(r['camera_pos_xyz'],r['camera_quat_wxyz']) for r in records]
    result={}
    for v in views:
        matches=[r for r,p in zip(records,poses) if
                 ('source_step' not in v or 'source_camera' not in v or r['camera']==v['source_camera']) and
                 ('source_step' not in v or r['step']==v['source_step']) and
                 np.allclose(p[:3,3],v['camera_position_object'],atol=1e-7,rtol=0) and
                 np.allclose(p[:3,:3],v['camera_rotation_ros_to_object'],atol=1e-7,rtol=0) and
                 np.allclose(r['intrinsics'],v['intrinsics'],atol=1e-7,rtol=0)]
        if len(matches)!=1:raise ValueError('RGB/depth pose correspondence missing or ambiguous')
        result[v['id']]=matches[0]
    return result


def assign_faces(mesh,views,masks,depths,tolerance=.003):
    centers=mesh.triangles_center;votes=np.zeros((len(mesh.faces),len(masks)),np.float32)
    seen=np.zeros(len(mesh.faces),np.int32)
    for view in views:
        eye=np.asarray(view['camera_position_object']);rotation=np.asarray(view['camera_rotation_ros_to_object'])
        pc=(centers-eye)@rotation;z=pc[:,2];fx,fy,cx,cy=view['intrinsics']
        uv=np.rint(pc[:,:2]/np.maximum(z[:,None],1e-9)*[fx,fy]+[cx,cy]).astype(int)
        depth=depths[view['id']];height,width=depth.shape
        valid=(z>0)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
        indices=np.flatnonzero(valid);x,y=uv[indices].T
        supported=np.isfinite(depth[y,x])&(depth[y,x]>0)&(abs(depth[y,x]-z[indices])<=tolerance)
        indices=indices[supported];x,y=uv[indices].T
        direction=eye-centers[indices];direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-9)
        weight=np.maximum(.1,np.abs(np.sum(mesh.face_normals[indices]*direction,axis=1)))
        seen[indices]+=1
        for part_index,by_view in enumerate(masks):
            if view['id'] in by_view:votes[indices,part_index]+=by_view[view['id']][y,x]*weight
    labels=np.argmax(votes,axis=1);best=votes.max(axis=1)
    second=np.partition(votes,-2,axis=1)[:,-2] if votes.shape[1]>1 else np.zeros(len(votes))
    labels[(best<.15)|((best-second)<.15)]=-1
    return labels,{'observed_faces':int((seen>0).sum()),'assigned_faces':int((labels>=0).sum()),
                   'unresolved_faces':int((labels<0).sum()),'depth_tolerance_m':tolerance,
                   'scope':'Visible RGB masks projected only at measured depth; ambiguous faces remain unresolved, no shape or count prior'}


def projected_component_seeds(mesh,labels,view,depth):
    """Transfer supported identities to another measured view, without GT."""
    import cv2
    points=(mesh.triangles_center-np.asarray(view['camera_position_object']))@np.asarray(view['camera_rotation_ros_to_object'])
    z=points[:,2];fx,fy,cx,cy=view['intrinsics'];h,w=depth.shape
    uv=np.rint(points[:,:2]/np.maximum(z[:,None],1e-9)*[fx,fy]+[cx,cy]).astype(int)
    eligible=(labels>=0)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    ids=np.flatnonzero(eligible);x,y=uv[ids].T
    ids=ids[np.isfinite(depth[y,x])&(abs(depth[y,x]-z[ids])<.002)]
    output={};pixels={}
    for label in np.unique(labels[ids]):
        coords=np.unique(uv[ids[labels[ids]==label]],axis=0)
        if len(coords)<40:continue
        pixels[int(label)]=coords
    for label,coords in pixels.items():
        mask=np.zeros((h,w),np.uint8);mask[coords[:,1],coords[:,0]]=1
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        distance=cv2.distanceTransform(mask,cv2.DIST_L2,5);interior=distance[coords[:,1],coords[:,0]]
        valid=coords[interior>=max(2.,float(interior.max())*.35)]
        if len(valid)<3:continue
        choices=[int(np.argmin(np.linalg.norm(valid-np.median(valid,axis=0),axis=1)))]
        for _ in range(2):choices.append(int(np.argmax(np.min(np.linalg.norm(valid[:,None]-valid[choices][None],axis=2),axis=1))))
        negative=[]
        for other,xy in pixels.items():
            if other!=label:negative.append(xy[np.argmin(np.linalg.norm(xy-np.median(xy,axis=0),axis=1))])
        box=np.r_[coords.min(0)-4,coords.max(0)+4];box=np.clip(box,[0,0,0,0],[w,h,w,h])
        output[label]=dict(view_id=view['id'],box_xyxy_1000=(box/[w,h,w,h]*1000).tolist(),
            positive_points_1000=(valid[choices]/[w,h]*1000).tolist(),
            negative_points_1000=(np.asarray(negative[:5]).reshape(-1,2)/[w,h]*1000).tolist())
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--mesh',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--views',type=int,default=6)
    supplied=parser.add_mutually_exclusive_group()
    supplied.add_argument('--reuse-proposal',type=Path)
    supplied.add_argument('--proposal',type=Path,help='Codex-authored proposal in normalized full-source-image coordinates; no model subcall')
    parser.add_argument('--crop-foreground',action='store_true',help='Show native foreground crops; map model coordinates back to calibrated original pixels')
    parser.add_argument('--propagate-views',action='store_true',help='One local SAM pass over remaining acquired views using depth-checked projected component identities; no additional API')
    args=parser.parse_args();inputs=args.inputs.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    if not 1<=args.views<=18:raise ValueError('Select 1..18 bounded source views')
    calibration=json.loads((inputs/'cameras.json').read_text());all_views=calibration['views']
    external_proposal=json.loads(args.proposal.read_text()) if args.proposal else None
    if external_proposal:
        validate_proposal(external_proposal,all_views)
        seeded={v['view_id'] for part in external_proposal['parts'] for v in part['views']}
        selected=[v for v in all_views if v['id'] in seeded]
    else:selected=[all_views[i] for i in np.linspace(0,len(all_views)-1,min(args.views,len(all_views)),dtype=int)]
    calibration_files=['cameras.json']
    if (inputs/'rgbd_calibration.json').exists():calibration_files.append('rgbd_calibration.json')
    records=json.loads((inputs/calibration_files[-1]).read_text())['color_observations']
    by_id=match_records(selected,records)
    manifest={'mesh_sha256':hashlib.sha256(args.mesh.read_bytes()).hexdigest(),'views':[v['id'] for v in selected],
              'source_images':{str(v['id']):hashlib.sha256((inputs/v['image']).read_bytes()).hexdigest() for v in selected},
              'calibration_sha256':{n:hashlib.sha256((inputs/n).read_bytes()).hexdigest() for n in calibration_files},
              'foreground_crop_for_model':args.crop_foreground,
              'GT_read':False,'expected_part_count_supplied':False,'model':AgentConfig.from_env('perception').model}
    (out/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    if args.reuse_proposal:
        previous=json.loads((args.reuse_proposal.parent/'input_manifest.json').read_text())
        if any(previous.get(k)!=manifest[k] for k in ('mesh_sha256','source_images','calibration_sha256','views')):
            raise ValueError('Proposal reuse requires identical measured inputs')
    supplied_path=args.proposal or args.reuse_proposal
    proposal=json.loads(supplied_path.read_text()) if supplied_path else propose(inputs,selected,out,by_id,args.crop_foreground)
    validate_proposal(proposal,selected)
    if supplied_path:(out/'proposal.json').write_text(json.dumps(proposal,indent=2))
    from sensing.visual_perception import ImagePerception
    engine=ImagePerception(out,'rgb','physical component')
    masks=[];mask_dir=out/'part_masks';mask_dir.mkdir()
    for part_index,part in enumerate(proposal['parts']):
        group={}
        for seed in part['views']:
            view=next(v for v in selected if v['id']==seed['view_id']);rgb=np.asarray(Image.open(inputs/view['image']).convert('RGB'))
            prompt={**seed,'visible':True,'occluded_by_robot':False}
            mask,score=engine.segment({'camera':'component'},rgb,None,prompt)
            mask &= np.load(by_id[view['id']]['mask_npy']).astype(bool)
            if mask.sum()<20:continue
            group[view['id']]=mask
            np.save(mask_dir/f"part_{part_index:02d}_view_{view['id']:02d}.npy",mask)
            overlay=rgb.copy();overlay[~mask]=(overlay[~mask]*.15).astype(np.uint8)
            Image.fromarray(overlay).save(mask_dir/f"part_{part_index:02d}_view_{view['id']:02d}.png")
        masks.append(group)
    mesh=trimesh.load(args.mesh,force='mesh',process=False)
    depths={v['id']:np.load(by_id[v['id']]['depth_npy']) for v in selected}
    for v in selected:
        if depths[v['id']].shape!=(v['height'],v['width']):raise ValueError('Native RGB/depth dimensions differ')
    labels,report=assign_faces(mesh,selected,masks,depths)
    if args.propagate_views:
        additional=[v for v in all_views if v['id'] not in {s['id'] for s in selected}]
        extra_records=match_records(additional,records);transfers=[]
        for view in additional:
            record=extra_records[view['id']];depth=np.load(record['depth_npy']);depths[view['id']]=depth
            rgb=np.asarray(Image.open(inputs/view['image']).convert('RGB'))
            for label,seed in projected_component_seeds(mesh,labels,view,depth).items():
                mask,score=engine.segment({'camera':'component_transfer'},rgb,None,{**seed,'visible':True})
                mask &= np.load(record['mask_npy']).astype(bool)
                if mask.sum()<20:continue
                masks[label][view['id']]=mask
                np.save(mask_dir/f"transfer_part_{label:02d}_view_{view['id']:02d}.npy",mask)
                transfers.append(dict(part=label,**seed,accepted_pixels=int(mask.sum()),segmentation_score=float(score)))
        (out/'projected_identity_transfers.json').write_text(json.dumps(transfers,indent=2))
        labels,report=assign_faces(mesh,all_views,masks,depths)
        report['local_identity_transfer_views']=len(additional)
        report['local_identity_transfer_masks']=len(transfers)
    lines=['# Model-selected RGB components; measured surface unchanged']
    lines+=['v '+' '.join(format(float(x),'.17g') for x in vertex) for vertex in mesh.vertices]
    parts=[]
    for label in sorted(np.unique(labels)):
        faces=np.flatnonzero(labels==label)
        name='UnresolvedSurface' if label<0 else f"part_{label:02d}_"+re.sub('[^A-Za-z0-9_]','_',proposal['parts'][label]['name'])[:60]
        lines.append('o '+name)
        lines+=['f '+' '.join(str(int(v)+1) for v in face) for face in mesh.faces[faces]]
        component=mesh.submesh([faces],append=True,repair=False)
        parts.append({'name':name,'faces':len(faces),'area_m2':float(component.area),'local_origin_m':component.centroid.tolist(),
                      'semantic_status':'unresolved' if label<0 else 'RGB_supported_hypothesis'})
    (out/'mesh.obj').write_text('\n'.join(lines)+'\n');mesh.export(out/'mesh.ply')
    np.savez_compressed(out/'face_groups.npz',**{str(i):np.flatnonzero(labels==i) for i in np.unique(labels)})
    np.savez_compressed(out/'surface_labels.npz',vertices=mesh.vertices,faces=mesh.faces,labels=labels)
    report.update(parts=parts,source=str(args.mesh.resolve()),surface_preserved=True,GT_read=False,
                  expected_part_count_supplied=False,semantic_parts_verified=False,API_calls=0 if supplied_path else 1,
                  proposal_source='external_agent' if args.proposal else 'validated_reuse' if args.reuse_proposal else 'model_subcall')
    (out/'partition.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
