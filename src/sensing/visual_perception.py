"""SAM 2 image masks + calibrated multiview geometry and visual pose checks.

Only RGB, permitted top depth, camera calibration and measured hand pose enter
this process. It has no simulator object handle, semantic IDs, mesh or GT pose.
"""
import base64,json,os,sys,time,urllib.request,urllib.error
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from runtime.response_protocol import normalize_response, ResponseServiceError, wait_for_service_retry, service_attempts, service_retry_exhausted, is_transient_service_error
from sensing.measured_depth import depth_allowed,surface_packet,DepthSurfaceTracker,observer_landmarks
from sensing.vision_geometry import (transform,pose_fields,camera,project,ray_on_plane,
    unproject,initial_envelope,image_features,stereo_features,feature_pose,feature_translation,pose_visibility,mask_box_support)

ROOT=Path(__file__).resolve().parents[2]


class ImagePerception:
    def __init__(self,output,mode,target):
        self.output=Path(output);self.mode=mode;self.target=target
        (self.output/'vision').mkdir(parents=True,exist_ok=True)
        self.pose=None;self.origin=None;self.hand_object=None;self.cloud=None
        self.map_points=np.empty((0,3));self.map_descriptors=np.empty((0,128),np.float32)
        self.depth_tracker=None;self.calls=0;self.rgb_matcher=None;self.initial_packets=[];self.require_ground=False;self.shape_assessment=None
        self.episode_chain=None;self.map_bootstrap_records={};self.episode_map_attempted=False
        config=json.loads((ROOT/'configs/perception_models.json').read_text())
        sys.path.insert(0,os.getenv('SAM2_ROOT',config['sam2_root']))
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch=torch
        self.device=os.getenv('PERCEPTION_DEVICE','cuda:2')
        checkpoint=ROOT/config['checkpoint']
        self.temporal_masks=None
        if os.getenv('SAM_TEMPORAL_MASKS','0')=='1':
            from sam2.build_sam import build_sam2_video_predictor
            from sensing.temporal_masks import TemporalMasks
            model=build_sam2_video_predictor(config['config'],str(checkpoint),device=self.device,apply_postprocessing=False)
            self.temporal_masks=TemporalMasks(model)
        else:model=build_sam2(config['config'],str(checkpoint),device=self.device,apply_postprocessing=False)
        self.predictor=SAM2ImagePredictor(model)

    def pose_support(self,records,masks):
        # The initial tabletop cloud is a partial surface. After disocclusion,
        # use the anchored map from PREVIOUS independently accepted packets.
        # Current-frame points are committed only after this silhouette gate,
        # so they cannot certify their own pose or segmentation.
        tracker=getattr(self,'depth_tracker',None)
        historical=self.mode in ('rgbd','top_rgbd') and tracker is not None
        points=tracker.reference if historical else self.cloud
        return pose_visibility(points,self.pose,records,masks),('previously_registered_depth_map' if historical else 'initial_visual_cloud')

    def tracking_mask(self,record,rgb,prior,grounding=None):
        temporal=getattr(self,'temporal_masks',None)
        tracked=None
        if temporal is not None and grounding is None:
            with self.torch.inference_mode(),self.torch.autocast(device_type='cuda',dtype=self.torch.bfloat16):
                tracked=temporal.track(record['camera'],record['step'],rgb)
            if tracked is None:
                record.update(mask_tracking_method='awaiting_RGB_identity_seed',segmentation_score_type='unavailable',
                    mask_temporal_audit=temporal.audit(record['camera']))
                return np.zeros(rgb.shape[:2],bool),0.
        if tracked is not None:
            record.update(mask_tracking_method='causal_SAM2_video',segmentation_score_type='object_presence',
                mask_temporal_audit=temporal.audit(record['camera']))
            # Empty is evidence of tracking loss. Do not silently replace it
            # with a pose-projected box that can select the occluding robot.
            return tracked
        record.update(mask_tracking_method='SAM2_image_prompt',segmentation_score_type='predicted_mask_IoU')
        return self.segment(record,rgb,prior,grounding)

    def transfer_measured_identity(self,record,rgb,depth,prior):
        """Seed an uninitialized camera from already identified sensor points.

        Only before grasp, with current measured depth agreement. Lost temporal
        tracks are deliberately excluded; this is not a blind pose-box reset.
        """
        temporal=self.temporal_masks
        if (temporal is None or record['camera'] in temporal.states or self.mode not in ('rgbd','top_rgbd')
                or depth is None or prior is None or self.cloud is None or self.hand_object is not None):return
        from sensing.measured_depth import measured_identity_prompt,verify_measured_identity_mask
        world=self.cloud@prior[:3,:3].T+prior[:3,3]
        prompt=measured_identity_prompt(record,depth,world)
        if prompt is None:return
        mask,score=self.segment(record,rgb,None,prompt)
        audit=verify_measured_identity_mask(record,depth,mask,world)
        audit.update(step=record['step'],camera=record['camera'],SAM_score=score,API_calls=0)
        audit['accepted']&=score>=.9
        if audit['accepted']:
            with self.torch.inference_mode(),self.torch.autocast(device_type='cuda',dtype=self.torch.bfloat16):
                audit['seeded']=temporal.seed(record['camera'],record['step'],rgb,mask)
            record['identity_transfer']=audit
        with (self.output/'vision/measured_identity_transfer.jsonl').open('a') as stream:stream.write(json.dumps(audit)+'\n')

    def initialize_known_rgb_map(self,packet):
        """Explicit known-instance acquisition ablation, without API or GT input."""
        import hashlib
        from sensing.rgb_correspondence import initialize_static_map,RGBLandmarkChain
        from sensing.rgb_pose_guard import check_innovation
        if self.mode!='rgb' or self.temporal_masks is None:raise ValueError('Known map requires RGB-only causal masks')
        refs,extract,match,_,_,_,_,_=initialize_static_map(packet['mvs'],packet['observations'],self.output/'map_initialization')
        prior_path=Path(packet['prior']);prior=json.loads(prior_path.read_text())
        if prior.get('GT_read') is not False or prior.get('sensor_depth_used') is not False:raise ValueError('Prior lacks RGB-only provenance')
        self.known_hand_object=np.array(prior['hand_object_prior']);check_innovation(self.known_hand_object,self.known_hand_object)
        cloud_path=Path(packet['source'])/'vision/initial_visual_hull.npy';self.cloud=np.load(cloud_path)
        self.known_chain=RGBLandmarkChain(refs,extract,match,optimize_every=8,bridge_keyframes=16)
        self.known_seeded=set();self.known_world_pose=None;self.known_registration_valid=False
        manifest={'API_calls':0,'GT_read':False,'sensor_depth_used':False,'new_agent_episode':False,
            'prior_sha256':hashlib.sha256(prior_path.read_bytes()).hexdigest(),
            'visual_hull_sha256':hashlib.sha256(cloud_path.read_bytes()).hexdigest(),
            'static_views':len(refs),'static_landmarks':sum(len(r['landmarks']) for r in refs),
            'scope':'Known RGB instance map and measured hand prior from a previous episode; causal live tracking of newly rendered RGB, not fresh autonomous grounding.'}
        (self.output/'map_initialization/protocol.json').write_text(json.dumps(manifest,indent=2))
        return manifest

    def initialize_known_depth_map(self,packet):
        """Restore a measured instance map, never a CAD/true object transform.

        The hand/object transform is a previous independently registered
        estimate. New RGB masks and depth must validate it before any motion.
        This is explicitly a known-instance continuation, not fresh grounding.
        """
        import hashlib,trimesh
        if self.mode not in ('rgbd','top_rgbd') or self.temporal_masks is None:raise ValueError('Known depth map requires RGB-D and temporal RGB masks')
        model=Path(packet['model']);prior_path=Path(packet['prior']);prior=json.loads(prior_path.read_text())
        evidence=json.loads((model/'measurement_evidence.json').read_text())
        if evidence.get('GT_used') is not False or evidence.get('sensor_depth_used') is not True or prior.get('GT_read') is not False:
            raise ValueError('Known depth map/prior lacks measured-only provenance')
        mesh=trimesh.load(model/'mesh.ply',force='mesh',process=False)
        points,face=trimesh.sample.sample_surface(mesh,20000,seed=37);normals=mesh.face_normals[face]
        self.hand_object=np.asarray(prior['hand_object_prior'],float)
        from sensing.rgb_pose_guard import check_innovation
        check_innovation(self.hand_object,self.hand_object)
        self.pose=np.asarray(packet['hand_pose'])@self.hand_object;self.cloud=points
        calibration=json.loads((model/'inputs/cameras.json').read_text())
        self.origin=np.asarray(calibration['color_observations'][0]['object_pos_xyz'])
        world=points@self.pose[:3,:3].T+self.pose[:3,3]
        self.initial_surface=self.origin+np.r_[np.median(points[:,:2],axis=0),np.max(points[:,2])]
        self.envelope={'method':'restored_registered_RGBD_instance','estimated_extents_m':np.ptp(points,axis=0).tolist(),'GT_used':False}
        self.depth_tracker=DepthSurfaceTracker(world,normals@self.pose[:3,:3].T,self.pose)
        self.known_depth_instance=True
        self.require_ground=True
        report={'new_agent_episode':False,'GT_read':False,'sensor_depth_used':True,
            'model_sha256':hashlib.sha256((model/'mesh.ply').read_bytes()).hexdigest(),
            'prior_sha256':hashlib.sha256(prior_path.read_bytes()).hexdigest(),
            'scope':'Previous measured map and registered hand prior. Fresh RGB identity and independent current depth registration required before motion.'}
        (self.output/'vision/depth_map_initialization.json').write_text(json.dumps(report,indent=2))
        return report

    def initialize_episode_rgb_map(self):
        """Freeze the current run's static RGB anchors when the hand is locked."""
        import hashlib
        from sensing.rgb_correspondence import bootstrap_episode_rgb_map
        if self.mode!='rgb' or getattr(self,'episode_map_attempted',False):return
        self.episode_map_attempted=True
        records=list(getattr(self,'map_bootstrap_records',{}).values())
        if records:
            self.episode_chain,report=bootstrap_episode_rgb_map(records,transform(self.origin,[1,0,0,0]))
        else:report={'accepted':False,'reason':'no_current_episode_bootstrap_records','prior_instance_map_used':False}
        report['inputs']=[{'step':r['step'],'camera':r['camera'],
            'rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest()} for r in records]
        (self.output/'vision/episode_map_initialization.json').write_text(json.dumps(report,indent=2))
        self.episode_map_report={k:v for k,v in report.items() if k not in ('inputs','stationarity','stationary_steps')}

    def track_episode_rgb_map(self,records,masks,prior):
        """Authoritative held-view registration once this run has its own map."""
        import hashlib
        prepared=[]
        for original,mask in zip(records,masks):
            if original['camera'] not in ('wrist_left','wrist_right'):continue
            r=dict(original)
            suffix=f"_{r['observation_sequence']:06d}" if r.get('observation_sequence') is not None else ''
            path=self.output/'vision/masks'/f"{r['step']:06d}_{r['camera']}{suffix}.npy";path.parent.mkdir(exist_ok=True);np.save(path,mask)
            r.update(mask_npy=str(path),mask_source='SAM2.1_RGB_prediction',phase='held',sensor_mode='rgb');prepared.append(r)
        if not prepared:return None,{'accepted':False,'reason':'wrist_RGB_missing'}
        candidate,audit=self.episode_chain.track_object_packet(prepared,prior)
        r=next((r for r in prepared if r['camera']==audit.get('selected_camera')),prepared[0])
        camera_pose=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
        row={'step':r['step'],'accepted':candidate is not None,'audit':audit,'source_record':r,
            'T_object_camera':(np.linalg.inv(candidate)@camera_pose).tolist() if candidate is not None else None,
            'rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest(),
            'packet_inputs':[{'camera':x['camera'],'rgb_sha256':hashlib.sha256(Path(x['rgb']).read_bytes()).hexdigest(),
                             'mask_sha256':hashlib.sha256(Path(x['mask_npy']).read_bytes()).hexdigest()} for x in prepared],
            'prior_instance_map_used':False,'GT_read':False}
        with (self.output/'vision/episode_map_registration.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        (self.output/'vision/episode_map_optimizations.json').write_text(json.dumps(self.episode_chain.optimizations,indent=2))
        return candidate,audit

    def set_known_map_attachment(self,packet):
        if not self.known_registration_valid or packet['step']!=self.known_step:
            raise ValueError('Attachment change requires fresh RGB registration')
        self.known_hand_object=(np.linalg.inv(np.asarray(packet['hand_pose']))@self.known_world_pose
                                if packet['attached'] else None)
        return {'attached':bool(packet['attached']),'GT_read':False,'basis':'Fresh registered RGB pose'}

    def register_known_rgb_map(self,packet):
        """Current wrist RGB only; detached objects keep a visual world prior."""
        import hashlib
        pose=(np.asarray(packet['hand_pose'])@self.known_hand_object
              if self.known_hand_object is not None else self.known_world_pose)
        prepared=[]
        for original in packet.get('records',[packet.get('record')]):
            if original is None or original['camera'] not in ('wrist_left','wrist_right'):continue
            r=dict(original);rgb=np.array(Image.open(r['rgb']).convert('RGB'))
            if r['camera'] not in self.known_seeded:
                mask,score=self.segment(r,rgb,pose)
                with self.torch.inference_mode(),self.torch.autocast('cuda',dtype=self.torch.bfloat16):
                    seeded=self.temporal_masks.seed(r['camera'],r['step'],rgb,mask)
                if seeded:self.known_seeded.add(r['camera'])
                method='previous_RGB_instance_seed'
            else:mask,score=self.tracking_mask(r,rgb,pose);method='causal_SAM2_video'
            folder=self.output/'vision/masks';folder.mkdir(exist_ok=True)
            path=folder/f"{r['step']:06d}_{r['camera']}.npy";np.save(path,mask)
            r.update(**pose_fields(pose),mask_npy=str(path),mask_source='SAM2.1_RGB_prediction',
                phase='held' if self.known_hand_object is not None else 'placed',sensor_mode='rgb',
                mask_tracking_method=method,object_pose_source='recorded_RGB_prior_for_physical_replay',segmentation_score=score)
            prepared.append(r)
        if len(prepared)==1:
            r=prepared[0];cam=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
            candidate,audit=self.known_chain.track(r,np.linalg.inv(pose)@cam)
            world=cam@np.linalg.inv(candidate) if candidate is not None else None
        else:
            world,audit=self.known_chain.track_object_packet(prepared,pose)
            r=next((r for r in prepared if r['camera']==audit.get('selected_camera')),prepared[0])
            cam=transform(r['camera_pos_xyz'],r['camera_quat_wxyz'])
            candidate=np.linalg.inv(world)@cam if world is not None else None
        self.known_registration_valid=world is not None;self.known_step=r['step']
        if world is not None:self.known_world_pose=world
        result={'step':r['step'],'camera':r['camera'],'registration_valid':candidate is not None,'accepted':candidate is not None,
            'T_object_camera':candidate.tolist() if candidate is not None else None,
            'world_object_pose':world.tolist() if world is not None else None,
            'prior':(np.linalg.inv(pose)@cam).tolist(),'source_record':r,'audit':audit,
            'mask_pixels':int(np.load(r['mask_npy']).sum()),'API_calls':0,'GT_read':False,
            'rgb_sha256':hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest(),
            'mask_sha256':hashlib.sha256(Path(r['mask_npy']).read_bytes()).hexdigest()}
        with (self.output/'registration.jsonl').open('a') as stream:stream.write(json.dumps(result)+'\n')
        with (self.output/'observations.jsonl').open('a') as stream:
            stream.write(''.join(json.dumps(x)+'\n' for x in prepared))
        (self.output/'map_optimizations.json').write_text(json.dumps(self.known_chain.optimizations,indent=2))
        return result

    def seed_temporal_masks(self,records,images,masks):
        temporal=getattr(self,'temporal_masks',None)
        if temporal is None:return
        latest={}
        for record,image,mask in zip(records,images,masks):
            if record['camera'] not in latest or record['step']>=latest[record['camera']][0]['step']:
                latest[record['camera']]=(record,image,mask)
        with self.torch.inference_mode(),self.torch.autocast(device_type='cuda',dtype=self.torch.bfloat16):
            for record,image,mask in latest.values():
                temporal.seed(record['camera'],record['step'],image,mask)
                record['mask_temporal_audit']=temporal.audit(record['camera'])

    def ground(self,records,review_masks=None,crop_boxes=None,rejected_prompts=None):
        self.last_grounding_cached_review=False
        reference=os.getenv('PERCEPTION_GROUNDING_REFERENCE')
        if reference and review_masks is None:
            from sensing.grounding_contract import reuse_same_capture
            references=sorted(Path(reference).glob('grounding_*.json'),reverse=True) if Path(reference).is_dir() else [Path(reference)]
            for candidate in references:
                result,audit=reuse_same_capture(candidate,records,self.target)
                audit.update(reference=str(candidate),step=records[0]['step'],identity_labels_only=True,
                    prior_geometry_restored=bool(getattr(self,'known_depth_instance',False)))
                with (self.output/'vision/grounding_reuse.jsonl').open('a') as stream:stream.write(json.dumps(audit)+'\n')
                if result is not None:
                    self.last_grounding_cached_review=bool(json.loads(candidate.read_text()).get('review_crops_xywh_fullwh'))
                    audit['reviewed_full_image_labels_reused']=self.last_grounding_cached_review
                    (self.output/'vision/grounding_reuse.json').write_text(json.dumps(audit,indent=2))
                    return result['cameras']
        from policy.agent_gateway import AgentConfig,AgentAPIError,classify_http_error
        from sensing.grounding_contract import grounding_tool,parse_grounding
        cfg=AgentConfig.from_env('perception');self.calls+=1
        if not cfg.base_url or not cfg.api_key:
            raise AgentAPIError('RGB grounding requires a configured Responses endpoint and API key; load the runtime environment')
        prompt=(ROOT/'prompts/perception_grounding.txt').read_text()
        prompt+='\nTarget description: '+self.target+'\nCamera order: '+json.dumps([r['camera'] for r in records])
        identity=getattr(self,'target_identity',None)
        if identity:
            prompt+='\nA final image is the frozen BEFORE-GRASP TARGET IDENTITY reference, not another current camera. Ground the SAME COMPLETE rigid object/assembly, including its differently colored connected parts. Do not change the target into an isolated pin, fastener or color patch after the hand occludes it. Return coordinates ONLY for the current cameras, never for the identity reference.'
        if review_masks is not None:
            prompt+='\nSEGMENTATION REPAIR: The supplied images are zoomed target crops, each followed by its current predicted mask overlay: retained pixels are unchanged, rejected pixels are darkened. All returned coordinates are normalized 0..1000 within the SUPPLIED CROP; the wrapper converts them to full-image coordinates. Compare original RGB with dark excluded areas. Place a positive point directly INSIDE each visibly omitted target material patch, not merely in the nearby body or a contrasting nose/tip. Include the main body too. Never mark true openings, background or robot as target. A high SAM score does not establish a correct mask.'
            prompt+='\nAlso audit FALSE POSITIVES inside the existing mask: unchanged bright pixels can be background seen through holes, not target. When RGB and other views identify table/background through an opening, put a negative point in its interior. Preserve the surrounding object and actual recessed target surfaces. Do not infer an aperture from darkness alone.'
            prompt+='\nEach review crop is displayed as an exact 1000 by 1000 square. Return pixel x and y in this displayed square, each 0..1000; pixel coordinates and normalized coordinates are identical here. The wrapper restores the original aspect ratio and original full-image coordinates; do not infer 3D shape or dimensions from this display resize.'
            if crop_boxes is not None:
                prompt+='\nThe preceding localization produced an invalid segmentation. An empty mask overlay means rejection, NOT absence of the visible target. Empty-mask crops use the preceding predicted box only as a search region; correct the target identity from RGB. Put positive points well inside material and negative points well inside actual background; do not put opposite labels on the same pixel or adjacent ambiguous boundaries.'
            if rejected_prompts:
                prompt+='\nFor an empty rejected mask, the second image instead shows the PREVIOUS rejected pixel hypotheses on RGB: green P means proposed target, red N means proposed background. These marks are NOT verified labels. Inspect each against the unmarked first image; a red N may wrongly lie on target material or a pale target patch. Return corrected prompts, not a defense of the old marks. Place negatives only in clearly visible background/robot; omit an ambiguous negative rather than placing it on the target. All accepted masks still must satisfy every newly returned pixel label.'
        content=[{'type':'input_text','text':prompt}]
        review_crops={};review_prompt_points={}
        for index,r in enumerate(records):
            if review_masks is not None:
                array=np.array(Image.open(r['rgb']).convert('RGB'));mask=review_masks[index]
                h,w=mask.shape;y,x=np.where(mask)
                margin=max(32,int(.2*max(np.ptp(x),np.ptp(y)))) if len(x) else 0
                crop=(max(0,int(x.min())-margin),max(0,int(y.min())-margin),min(w,int(x.max())+margin+1),min(h,int(y.max())+margin+1)) if len(x) else (0,0,w,h)
                if not len(x) and crop_boxes is not None:
                    from sensing.mask_review_coordinates import rejected_mask_crop
                    crop=rejected_mask_crop(crop_boxes.get(r['camera']),w,h)
                x0,y0,x1,y1=crop;review_crops[r['camera']]=[x0,y0,x1-x0,y1-y0,w,h]
                original=self.output/'vision'/f'mask_review_{self.calls:02d}_{index:02d}_original.png'
                Image.fromarray(array).crop(crop).resize((1000,1000),Image.Resampling.LANCZOS).save(original)
                content.append({'type':'input_text','text':'Camera '+r['camera']+' original RGB CROP. Return coordinates within this supplied crop.'})
                content.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(original.read_bytes()).decode()})
                overlay=self.output/'vision'/f'mask_review_{self.calls:02d}_{index:02d}.png'
                previous=(rejected_prompts or {}).get(r['camera'])
                if not len(x) and previous:
                    from sensing.grounding_prompt_overlay import prompt_overlay
                    annotated,points=prompt_overlay(array,crop,previous)
                    annotated.resize((1000,1000),Image.Resampling.LANCZOS).save(overlay);review_prompt_points[r['camera']]=points
                    description='Rejected preceding prompts for '+r['camera']+'. Green P / red N are uncertain old target/background hypotheses, NOT accepted segmentation. Correct any mislabeled material using the unmarked RGB.'
                else:
                    array[~mask]=(array[~mask]*.12).astype(np.uint8)
                    Image.fromarray(array).crop(crop).resize((1000,1000),Image.Resampling.LANCZOS).save(overlay)
                    description='Current mask overlay for '+r['camera']+'. Check both wrongly excluded target parts AND wrongly retained background inside openings. Darkening encodes exclusion, not object material.'
                content.append({'type':'input_text','text':description})
                content.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(overlay.read_bytes()).decode()})
            else:
                content.append({'type':'input_text','text':'Camera '+r['camera']+' original RGB; coordinates relative to this full image.'})
                content.append({'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(Path(r['rgb']).read_bytes()).decode()})
        if identity:
            content.extend([{'type':'input_text','text':'Frozen before-grasp target identity only. No coordinates requested for this reference.'},
                {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(Path(identity['image']).read_bytes()).decode()}])
        camera_ids=list(dict.fromkeys(r['camera'] for r in records))
        body={'model':cfg.model,'reasoning':{'effort':cfg.reasoning_effort},'store':False,'input':[{'role':'user','content':content}],
            'tools':[grounding_tool(camera_ids)],'tool_choice':{'type':'function','name':'report_rgb_grounding'},'parallel_tool_calls':False}
        event={'call':self.calls,'role':'RGB_mask_review' if review_masks is not None else 'RGB_target_grounding','model':cfg.model,'reasoning_effort':cfg.reasoning_effort,'image_count':len(records)*(2 if review_masks is not None else 1),
            'output_contract':'strict_RGB_grounding_tool','transport_attempts':[],'target_identity_reference':identity}
        event['image_count']+=int(identity is not None)
        started=time.monotonic()
        invalid_responses=0
        try:
            for attempt in service_attempts():
                request=urllib.request.Request(cfg.base_url.rstrip('/')+'/responses',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+cfg.api_key,'User-Agent':'active-reconstruction-agent/0.1'},method='POST')
                try:
                    from runtime.request_budget import request_json
                    payload=normalize_response(request_json(self.output,event['role'],request.full_url,body,dict(request.header_items()),cfg.timeout_s))
                    event['response_model']=payload.get('model')
                    event['response_status']=payload.get('status')
                    event['output_types']=[item.get('type') for item in payload.get('output',[])]
                    result=parse_grounding(payload,camera_ids)
                    event['transport_attempts'].append({'status':'valid','attempt':attempt+1})
                    break
                except (urllib.error.URLError,TimeoutError,ConnectionError,ValueError,KeyError,TypeError) as exc:
                    retryable=not isinstance(exc,urllib.error.HTTPError) or exc.code in (429,500,502,503,504)
                    if isinstance(exc,ResponseServiceError):retryable=exc.retryable
                    event['transport_attempts'].append({'status':'failed','attempt':attempt+1,'error_type':type(exc).__name__,
                        'http_status':exc.code if isinstance(exc,urllib.error.HTTPError) else None})
                    if isinstance(exc,ResponseServiceError):event['transport_attempts'][-1].update(exc.diagnostic())
                    if isinstance(exc,ValueError):
                        # parse_grounding raises fixed validation messages, never provider error bodies.
                        event['transport_attempts'][-1]['validation_reason']=str(exc)[:180]
                    if is_transient_service_error(exc):
                        if service_retry_exhausted(attempt):raise
                        wait_for_service_retry(exc,attempt)
                        continue
                    invalid_responses+=1
                    if invalid_responses>=3 or not retryable:raise
                    if isinstance(exc,(ValueError,KeyError,TypeError)):
                        body['input'][0]['content'][0]['text']=prompt+'\nThe preceding response did not satisfy the RGB tool contract. Return exactly one report_rgb_grounding tool call, all supplied cameras, finite image coordinates and 1-3 positive points for visible targets. No other output.'
                    time.sleep(2)
            event.update(status='valid',response_model=payload.get('model'),response_id=payload.get('id'),usage=payload.get('usage'))
            crop_result=result if review_crops else None
            if review_crops:
                from sensing.mask_review_coordinates import restore_full_image_grounding
                result=restore_full_image_grounding(result,review_crops)
            (self.output/'vision'/f'grounding_{self.calls:02d}.json').write_text(json.dumps({'prompt':prompt,'camera_ids':[r['camera'] for r in records],'images':[r['rgb'] for r in records],'result':result,'crop_result':crop_result,'review_crops_xywh_fullwh':review_crops,
                'review_display_resize':'1000_square_pixel_xy_invert_to_original_crop' if review_crops else None,
                'rejected_prompt_overlay_points':review_prompt_points,'target_identity_reference':identity},indent=2))
            return result['cameras']
        except Exception as e:
            event.update(status='failed',error_type=type(e).__name__)
            if isinstance(e,urllib.error.HTTPError):event.update(classify_http_error(e))
            from runtime.request_budget import BudgetExceeded
            if isinstance(e,BudgetExceeded):raise
            raise AgentAPIError('RGB grounding failed: '+type(e).__name__) from None
        finally:
            event['elapsed_s']=time.monotonic()-started
            with (self.output/'perception_api.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')

    def segment(self,r,rgb,prediction,grounding=None):
        h,w=rgb.shape[:2];box=None;points=None;labels=None
        if grounding is not None:
            if not grounding.get('visible'):return np.zeros((h,w),bool),0.
            box=np.array(grounding['box_xyxy_1000'],float)*[w,h,w,h]/1000
            positive=grounding.get('positive_points_1000',[]);negative=grounding.get('negative_points_1000',[])
            if positive or negative:
                points=np.array(positive+negative,float)*[w,h]/1000;labels=np.array([1]*len(positive)+[0]*len(negative))
        elif prediction is not None and self.cloud is not None:
            uv,z=project(self.cloud@prediction[:3,:3].T+prediction[:3,3],r);uv=uv[z>.03]
            if len(uv)<10:return np.zeros((h,w),bool),0.
            box=np.r_[uv.min(0)-6,uv.max(0)+6]
        if box is None:return np.zeros((h,w),bool),0.
        box[[0,2]]=np.clip(box[[0,2]],0,w-1);box[[1,3]]=np.clip(box[[1,3]],0,h-1)
        if min(box[2:]-box[:2])<5:return np.zeros((h,w),bool),0.
        full=(0,0,w,h)
        margin=max(24.,.25*max(box[2:]-box[:2]))
        cropped=(max(0,int(np.floor(box[0]-margin))),max(0,int(np.floor(box[1]-margin))),
            min(w,int(np.ceil(box[2]+margin+1))),min(h,int(np.ceil(box[3]+margin+1))))
        # Keep every pixel hypothesis inside the inference image. Do not make a
        # conflicting positive/negative disappear by cropping it out.
        if points is not None:
            cropped=(min(cropped[0],max(0,int(np.floor(points[:,0].min())))),
                min(cropped[1],max(0,int(np.floor(points[:,1].min())))),
                max(cropped[2],min(w,int(np.ceil(points[:,0].max()))+1)),
                max(cropped[3],min(h,int(np.ceil(points[:,1].max()))+1)))
        forced_crop=os.getenv('SAM_TARGET_CROP','0')=='1'
        crops=[cropped] if forced_crop else [full]
        # A failed grounded full-frame mask gets one deterministic local retry,
        # using identical prompts and acceptance rules; no API or new labels.
        if grounding is not None and not forced_crop and cropped!=full:crops.append(cropped)
        from sensing.mask_prompt_validation import select_mask
        for attempt,crop in enumerate(crops):
            x0,y0,x1,y1=crop
            local_points=points-np.array([x0,y0]) if points is not None else None
            local_box=box-np.array([x0,y0,x0,y0])
            with self.torch.inference_mode(),self.torch.autocast(device_type='cuda',dtype=self.torch.bfloat16):
                self.predictor.set_image(np.ascontiguousarray(rgb[y0:y1,x0:x1]))
                local_masks,scores,_=self.predictor.predict(point_coords=local_points,point_labels=labels,box=local_box,multimask_output=True)
            masks=np.zeros((len(local_masks),h,w),dtype=bool);masks[:,y0:y1,x0:x1]=local_masks
            idx=select_mask(masks,scores,points,labels)
            mask=masks[idx].astype(bool) if idx is not None else np.zeros((h,w),bool)
            support=mask_box_support(mask,box) if idx is not None else 0.
            accepted=idx is not None and (grounding is None or support>=.75)
            if grounding is not None:
                evidence={'step':r.get('step'),'camera':r['camera'],'mask_inside_expanded_prompt_fraction':support,
                    'SAM_input_crop_xyxy':list(crop),'SAM_target_crop_enabled':crop!=full,
                    'local_retry':attempt>0,'same_pixel_prompts':True,'API_calls':0,
                    'minimum_fraction':.75,'box_margin_fraction':.2,'accepted':bool(accepted),
                    'rejection_reason':None if accepted else ('pixel_prompt_or_area_mismatch' if idx is None else 'mask_outside_prompt_region'),
                    'scope':'RGB prompt/segmentation agreement only; not object truth or shape accuracy.'}
                with (self.output/'vision/mask_validation.jsonl').open('a') as log:log.write(json.dumps(evidence)+'\n')
            if accepted:return mask,float(scores[idx])
        return np.zeros((h,w),bool),0.

    def repair_capture_grounding(self,records,rgb,prior,grounding,masks,scores):
        """Repair a failed capture-camera pixel prompt before requesting motion.

        Only the rejected camera is reviewed, at most twice, on the same RGB.
        Nonempty cropped/oversized silhouettes still require a different view.
        Other camera masks and the pose/map are not modified by this operation.
        """
        from sensing.capture_mask import rejection_reason
        for index,r in enumerate(records):
            if r['camera']!='wrist_right':continue
            if rejection_reason(masks[index])!='target_segmentation_empty_or_insufficient':continue
            for attempt in range(2):
                before=int(masks[index].sum())
                revised=self.ground([r],review_masks=[masks[index]],crop_boxes=grounding if attempt==0 else {},rejected_prompts=grounding)
                grounding.update(revised)
                masks[index],scores[index]=self.segment(r,rgb[index],prior,revised.get(r['camera']))
                reason=rejection_reason(masks[index])
                with (self.output/'vision/capture_grounding_recovery.jsonl').open('a') as log:
                    log.write(json.dumps({'step':r.get('step'),'camera':r['camera'],
                        'observation_sequence':r.get('observation_sequence'),'attempt':attempt+1,
                        'search_scope':'preceding_predicted_box' if attempt==0 else 'full_RGB',
                        'pixels_before':before,'pixels_after':int(masks[index].sum()),
                        'capture_mask_rejection':reason,'robot_moved':False,
                        'scope':'Same-frame RGB prompt repair with unchanged SAM pixel constraints. Not target truth or pose validation.'})+'\n')
                if reason!='target_segmentation_empty_or_insufficient':break
        return masks,scores

    def select_grounded_masks(self,records,rgb,masks,scores,prior,depths):
        """A new semantic prompt cannot erase a still registered causal target.

        Compare both masks against the existing RGB landmark map before reseed.
        Neither candidate is accepted on kinematic propagation alone.
        """
        if getattr(self,'temporal_masks',None) is None or self.rgb_matcher is None:
            return masks,scores,True
        causal=[self.tracking_mask(r,im,prior) for r,im in zip(records,rgb)]
        causal_masks=[x[0] for x in causal]
        changed=any((a|b).sum()>40 and (a^b).sum()/max(1,(a|b).sum())>.25 for a,b in zip(masks,causal_masks))
        if not changed:return masks,scores,True
        supported={'calibrated_multiview_RGB_registration','RGB_PnP_supported_3D_landmarks',
            'measured_top_RGBD_3D_registration','measured_RGBD_3D_registration','independently_grounded_multiview_RGB_relocalization'}
        def verified(candidate):
            if getattr(self,'depth_tracker',None) is not None:
                p,n,_=surface_packet(records,rgb,candidate,depths)
                pose,_=self.depth_tracker.track(p,n,prior)
                if pose is not None:return True
            result=self.rgb_matcher.track(records,rgb,candidate,prior,depths)
            return bool(result is not None and result[1]>=12 and self.rgb_matcher.last_method in supported)
        grounded_valid=verified(masks);causal_valid=False
        if not grounded_valid:causal_valid=verified(causal_masks)
        selected='grounded' if grounded_valid else 'causal' if causal_valid else 'neither_registered_keep_existing_tracker'
        audit={'step':records[0].get('step'),'selected':selected,'grounded_registered':grounded_valid,
            'causal_registered':causal_valid,'grounded_pixels':[int(m.sum()) for m in masks],
            'causal_pixels':[int(m.sum()) for m in causal_masks],'GT_read':False,'API_calls':0}
        with (self.output/'vision/identity_mask_gate.jsonl').open('a') as stream:stream.write(json.dumps(audit)+'\n')
        if causal_valid:return causal_masks,[x[1] for x in causal],True
        return masks,scores,grounded_valid

    def update(self,packet):
        records=packet['records'];hand=np.array(packet['hand_pose']);phase=packet['phase']
        motion_guard=self.mode=='rgb' and os.getenv('RGB_TRACKING_GUARD','0')=='1'
        for r in records:
            if r.get('depth_npy') and not depth_allowed(self.mode,r['camera']):raise ValueError('Forbidden depth entered vision process')
        rgb=[np.array(Image.open(r['rgb']).convert('RGB'),copy=True) for r in records]
        depths=[np.load(r['depth_npy']) if r.get('depth_npy') else None for r in records]
        prior=self.pose.copy() if self.pose is not None else None
        if self.hand_object is not None:prior=hand@self.hand_object
        independently_grounded=bool(packet.get('allow_grounding',True) and (packet.get('ground') or self.require_ground))
        grounding=self.ground(records) if independently_grounded else {}
        masks=[];scores=[]
        for r,im,depth in zip(records,rgb,depths):
            if phase=='pregrasp' and not independently_grounded:
                self.transfer_measured_identity(r,im,depth,prior)
            mask,score=self.tracking_mask(r,im,prior,grounding.get(r['camera']))
            masks.append(mask);scores.append(score)
        top=next(i for i,r in enumerate(records) if r['camera']=='top')
        reviewed_initialization=False
        if (packet.get('initialize') and phase=='pregrasp' and independently_grounded and masks[top].sum()>=30
                and not getattr(self,'last_grounding_cached_review',False)):
            grounding=self.ground(records,review_masks=masks)
            masks,scores=map(list,zip(*(self.segment(r,im,prior,grounding.get(r['camera'])) for r,im in zip(records,rgb))))
            reviewed_initialization=True
        if self.pose is not None and phase in ('pregrasp','held') and independently_grounded:
            # A rejected wrist mask can also occur in the clean parking view.
            # Repair after its quality review, before claiming camera motion
            # or registration failed. Preserve all other camera evidence.
            masks,scores=self.repair_capture_grounding(records,rgb,prior,grounding,masks,scores)
        recovered_grounding=False
        if self.pose is None and independently_grounded and masks[top].sum()<30:
            # A locally rejected pixel prompt is recoverable while the robot
            # stays still. No bad mask enters initialization history or motion.
            for attempt in range(2):
                before=int(masks[top].sum())
                # A nonempty SAM mask can itself select the wrong object or
                # table patch. If its crop review rejects the target, or the
                # first repair fails, search the FULL RGB instead of trapping
                # every subsequent review inside the same incorrect box.
                full_search=reviewed_initialization or attempt>0
                revised=self.ground(records,review_masks=masks,crop_boxes={} if full_search else grounding,rejected_prompts=grounding)
                grounding=revised
                masks,scores=map(list,zip(*(self.segment(r,im,prior,revised.get(r['camera'])) for r,im in zip(records,rgb))))
                recovered_grounding=bool(masks[top].sum()>=30)
                with (self.output/'vision/grounding_recovery.jsonl').open('a') as log:
                    log.write(json.dumps({'step':records[top].get('step'),'attempt':attempt+1,
                        'top_pixels_before':before,'top_pixels_after':int(masks[top].sum()),
                        'search_scope':'full_RGB' if full_search else 'preceding_predicted_box',
                        'accepted_pixel_constraints':recovered_grounding,'robot_moved':False,
                        'scope':'Bounded RGB prompt repair; not ground-truth mask validation.'})+'\n')
                if recovered_grounding:break
        # Seed once, from the final reviewed mask. Periodic packets never
        # reinitialize identity from a kinematically projected search box.
        seed_allowed=True
        if independently_grounded and prior is not None:
            masks,scores,seed_allowed=self.select_grounded_masks(records,rgb,masks,scores,prior,depths)
        if independently_grounded and seed_allowed:self.seed_temporal_masks(records,rgb,masks)
        if independently_grounded:
            for r in records:
                r['occluded_by_robot']=bool(grounding.get(r['camera'],{}).get('occluded_by_robot',False))
        current_packet=(records,rgb,masks,scores,depths)
        if self.pose is None:
            if masks[top].sum()<30:
                if packet.get('initialize'):
                    return {'initialized':False,'tracking_valid':False,'needs_additional_view':True,
                        'reason':'RGB localization and segmentation did not provide a consistent target silhouette. Packet rejected before history accumulation. Re-observe and ground again; normalize x by image WIDTH and y by image HEIGHT.',
                        'rejected_initialization_packet':True,'retained_initialization_packets':len(self.initial_packets)}
                raise ValueError('Target not localized in top RGB')
            if packet.get('initialize'):
                # The object is still stationary on the table. Accumulate
                # calibrated bootstrap views when one stereo pair is weak.
                self.initial_packets.append((records,rgb,masks,scores,depths))
                records,rgb,masks,scores,depths=[sum((part[i] for part in self.initial_packets),[]) for i in range(5)]
                top=next(i for i,r in enumerate(records) if r['camera']=='top')
                sparse_world=None;cuboid_initialization=None
                if self.mode=='rgb':
                    y,x=np.where(masks[top]);prior_origin=np.median(ray_on_plane(records[top],np.c_[x,y],.79),axis=0)
                    approximate=np.eye(4);approximate[:3,3]=prior_origin
                    initial_features=[image_features(im,m) for im,m in zip(rgb,masks)]
                    local,_=stereo_features(records,initial_features,approximate)
                    sparse_world=local+prior_origin
                    if len(local)<12:
                        from sensing.rgb_correspondence import RGBCorrespondence
                        if self.rgb_matcher is None:self.rgb_matcher=RGBCorrespondence(self.device)
                        learned,audit=self.rgb_matcher.triangulate(records,rgb,masks,prior_origin)
                        (self.output/'vision'/'stereo_initialization.json').write_text(json.dumps({'matcher':'SuperPoint_LightGlue','pairs':audit,'surface_points_world_m':learned.tolist()},indent=2))
                        if len(learned):sparse_world=np.concatenate((sparse_world,learned))
                    unique_stereo_points=len(np.unique(np.round(sparse_world/.0005),axis=0))
                    if unique_stereo_points<12:
                        # A low-texture rigid cuboid can be constrained by clean
                        # silhouettes, but only after an explicit API hypothesis.
                        from sensing.clean_reference_selection import clean_reference_keys
                        clean,_=clean_reference_keys([dict(r,phase='pregrasp') for r in records],self.output/'vision');clean=set(clean)
                        candidate=[(r,m) for r,m in zip(records,masks) if (r['step'],r['camera']) in clean and m.sum()>80]
                        distinct=[]
                        for r,m in candidate:
                            if not any(np.linalg.norm(np.array(r['camera_pos_xyz'])-np.array(v[0]['camera_pos_xyz']))<.003 for v in distinct):distinct.append((r,m))
                        if len(distinct)>=3:
                            if self.shape_assessment is None:
                                from geometry.rgb_shape_hypothesis import assess_cuboid
                                self.calls+=1;self.shape_assessment=assess_cuboid([r for r,m in distinct],[m for r,m in distinct],self.output,self.calls)
                            if self.shape_assessment['answer']['hypothesis']=='cuboid':
                                from geometry.rgb_cuboid_fit import fit_cuboid
                                excluded=set(self.shape_assessment['answer']['robot_occluded_views'])
                                clean_pairs=[(r,m) for r,m in distinct if str(r['step'])+'_'+r['camera'] not in excluded]
                                try:
                                    box,fit=fit_cuboid([r for r,m in clean_pairs],[m for r,m in clean_pairs])
                                    fit['API_shape_assessment']=self.shape_assessment
                                    (self.output/'vision'/f'cuboid_bootstrap_{len(self.initial_packets):02d}.json').write_text(json.dumps(fit,indent=2))
                                    if fit['accepted']:cuboid_initialization=(box,fit)
                                except ValueError:
                                    pass # Need more clean views; never invent a metric pose.
                        if cuboid_initialization is None:
                            return {'initialized':False,'tracking_valid':False,'needs_additional_view':True,
                                'reason':'Insufficient calibrated RGB stereo and no validated shape hypothesis. Acquire another clean overlapping view; an isolated match cannot bound object height. No grasp/metric pose is authorized yet.',
                                'reliable_RGB_points':int(unique_stereo_points),'bootstrap_attempts':len(self.initial_packets)}
                try:
                    if self.mode in ('rgbd','top_rgbd'):
                        world,normals,_=surface_packet(records,rgb,masks,depths)
                        if len(world)<200:raise ValueError('Insufficient measured target surface')
                        bounds=np.quantile(world,[.005,.995],axis=0);self.origin=bounds.mean(0)
                        surface=np.r_[self.origin[:2],bounds[1,2]]
                        self.envelope={'method':'calibrated_measured_RGBD_surface','bounds_world_m':bounds.tolist(),'estimated_extents_m':(bounds[1]-bounds[0]).tolist(),'measured_depth_views':sum(d is not None for d in depths),'GT_used':False,'limitations':'Observed surface bounds, not complete hidden shape.'}
                    elif cuboid_initialization is None:world,self.origin,surface,self.envelope=initial_envelope(records,masks,depths,sparse_world=sparse_world)
                    else:
                        import trimesh
                        box,fit=cuboid_initialization;bounds=np.asarray(fit['bounds_world_m']);self.origin=bounds.mean(0)
                        world=np.concatenate((box.vertices,trimesh.sample.sample_surface(box,2500,seed=23)[0]))
                        surface=np.r_[self.origin[:2],bounds[1,2]]
                        self.envelope={'method':fit['method'],'bounds_world_m':bounds.tolist(),'estimated_extents_m':(bounds[1]-bounds[0]).tolist(),
                            'views':len(fit['input_views']),'measured_depth_views':0,'cuboid_prior':fit,'limitations':fit['limitations']}
                except ValueError as exc:
                    return {'initialized':False,'tracking_valid':False,'needs_additional_view':True,
                        'reason':str(exc)+'; acquire another unobstructed overlapping view before grasp.',
                        'bootstrap_attempts':len(self.initial_packets)}
                self.envelope['stereo_surface_samples']=len(sparse_world) if sparse_world is not None else 0
                self.pose=np.eye(4);self.pose[:3,3]=self.origin;self.cloud=world-self.origin
                self.initial_surface=surface.copy()
                if self.mode in ('rgbd','top_rgbd'):self.depth_tracker=DepthSurfaceTracker(world,normals,self.pose)
                from sensing.rgb_correspondence import RGBCorrespondence
                if self.rgb_matcher is None:
                    self.rgb_matcher=RGBCorrespondence(self.device)
                    self.rgb_matcher.triangulate(records,rgb,masks,self.origin)
                self.rgb_matcher.add_depth_anchors(records,rgb,masks,depths)
                self.rgb_matcher.set_frame(self.pose)
                np.save(self.output/'vision'/'initial_visual_hull.npy',self.cloud)
                (self.output/'vision'/'initial_geometry.json').write_text(json.dumps(self.envelope,indent=2))
            else:
                y,x=np.where(masks[top]);points=unproject(records[top],depths[top],masks[top]) if depths[top] is not None else ray_on_plane(records[top],np.c_[x,y],.75)
                coarse=np.median(points,0)
                if depths[top] is None:coarse[2]=.79
                return {'initialized':False,'surface_center_xyz':coarse.tolist(),'localization_source':'top_RGBD' if depths[top] is not None else 'RGB_ray_table_plane_prior_for_camera_motion_only','tracking_valid':False,'grounding_calls':self.calls}
        # A static bootstrap may fit a map from earlier frames, but only the
        # current synchronized images may be published as this call's result.
        records,rgb,masks,scores,depths=current_packet
        top=next(i for i,r in enumerate(records) if r['camera']=='top')
        features=[image_features(im,m) for im,m in zip(rgb,masks)]
        depth_audit=None;depth_pose=None;depth_points=np.empty((0,3));depth_normals=np.empty((0,3));static_bootstrap=False
        if self.mode in ('rgbd','top_rgbd'):
            depth_points,depth_normals,_=surface_packet(records,rgb,masks,depths)
        source='calibrated_multiview_initialization' if prior is None else 'visually_validated_hand_prior'
        inliers=0;translation_update=None;episode_audit=None
        use_episode_map=self.mode=='rgb' and phase=='held' and getattr(self,'episode_chain',None) is not None
        if prior is not None:
            if (self.mode in ('rgbd','top_rgbd') and phase=='pregrasp' and packet.get('initialize')
                    and self.hand_object is None and self.initial_packets):
                from sensing.measured_depth import stationary_top_evidence
                static_audit=stationary_top_evidence(self.initial_packets[0],current_packet)
                with (self.output/'vision/static_depth_bootstrap.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step':records[0]['step'],**static_audit})+'\n')
                if static_audit['accepted']:
                    depth_pose=np.eye(4);depth_pose[:3,3]=self.origin
                    depth_audit=static_audit;static_bootstrap=True
            if depth_pose is None and getattr(self,'depth_tracker',None) is not None:
                anchor_check=None
                if independently_grounded and os.getenv('MEASURED_HISTORY_OVERLAP','0')=='1':
                    from sensing.measured_depth import registered_map_visibility
                    anchor_check=lambda pose:registered_map_visibility(self.depth_tracker.reference,pose,records,masks,depths)
                depth_pose,depth_audit=self.depth_tracker.track(depth_points,depth_normals,prior,
                    historical_visibility=anchor_check)
            if depth_pose is not None:
                solution=(depth_pose,depth_audit['correspondences'])
            elif use_episode_map:
                candidate,episode_audit=self.track_episode_rgb_map(records,masks,prior)
                solution=(candidate,episode_audit.get('train_inliers',0)) if candidate is not None else None
            else:solution=feature_pose(records,features,self.map_points,self.map_descriptors,prior)
            if depth_pose is None and self.rgb_matcher is not None and not use_episode_map:
                self.rgb_matcher.motion_guard=motion_guard
                self.rgb_matcher.allow_relocalization=(motion_guard and independently_grounded and phase=='held'
                    and os.getenv('RGB_RELOCALIZATION','0')=='1')
                learned=self.rgb_matcher.track(records,rgb,masks,prior,depths)
                if learned is not None:solution=learned
            if solution is not None:self.pose,inliers=solution;source='visual_tracking'
            else:
                self.pose=prior
                refined=None if use_episode_map else feature_translation(records,features,depths,self.map_points,self.map_descriptors,prior)
                if refined is not None and motion_guard:
                    from sensing.rgb_pose_guard import check_innovation
                    if not check_innovation(prior,refined[0])['accepted']:refined=None
                if refined is not None:self.pose,translation_update=refined
        support,visibility_reference=self.pose_support(records,masks)
        visual_ok=any(r['observed_mask_explained_fraction']>.6 and r['pixels']>60 for r in support)
        if (not visual_ok and independently_grounded and depth_pose is not None
                and depth_audit.get('accepted') is True and not static_bootstrap):
            from sensing.measured_depth import registered_map_visibility
            historical=registered_map_visibility(self.depth_tracker.reference,self.pose,records,masks,depths)
            depth_audit['historical_visible_map_check']=historical
            visual_ok=historical['accepted']
        # Independent RGB grounding must also agree with a fitted pose. A large
        # number of feature matches alone must not override failed silhouettes.
        confidence=min(.95,.55+.025*inliers) if visual_ok else 0.
        # New metric map points come only from measured top depth or calibrated
        # simultaneous RGB correspondences. No mesh-conditioned pseudo-depth.
        points,desc=stereo_features(records,features,self.pose)
        if depths[top] is not None:
            pixels,descriptors=features[top]
            if len(pixels):
                xy=np.rint(pixels).astype(int);z=depths[top][xy[:,1],xy[:,0]]
                good=np.isfinite(z)&(z>.03)
                t,k=camera(records[top]);uv=pixels[good];zz=z[good]
                pc=np.c_[(uv[:,0]-k[0,2])*zz/k[0,0],(uv[:,1]-k[1,2])*zz/k[1,1],zz]
                local=(pc@t[:3,:3].T+t[:3,3]-self.pose[:3,3])@self.pose[:3,:3]
                points=np.concatenate((points,local));desc=np.concatenate((desc,descriptors[good]))
        if independently_grounded:self.require_ground=not visual_ok
        if visual_ok and len(points) and (prior is None or (independently_grounded and inliers>=6)):
            self.map_points=np.concatenate((self.map_points,points))[-4000:]
            self.map_descriptors=np.concatenate((self.map_descriptors,desc))[-4000:]
        # A second clean oblique view, acquired before ANY holding-arm contact,
        # improves metric landmarks; tiny top/left image disparities are weak
        # evidence of depth. Keep the original visually defined object frame.
        if (packet.get('initialize') and prior is not None and self.hand_object is None
                and phase=='pregrasp' and independently_grounded and visual_ok and self.mode not in ('rgbd','top_rgbd')):
            self.initial_packets.append((records,rgb,masks,scores,depths))
            static_records,static_rgb,static_masks,_,static_depths=[sum((part[i] for part in self.initial_packets),[]) for i in range(5)]
            learned,audit=self.rgb_matcher.triangulate(static_records,static_rgb,static_masks,self.origin)
            self.rgb_matcher.add_depth_anchors(static_records,static_rgb,static_masks,static_depths)
            self.rgb_matcher.set_frame(transform(self.origin,[1,0,0,0]))
            static_features=[image_features(im,m) for im,m in zip(static_rgb,static_masks)]
            extra,descriptors=stereo_features(static_records,static_features,transform(self.origin,[1,0,0,0]))
            if len(extra):
                self.map_points=np.concatenate((self.map_points,extra))[-4000:]
                self.map_descriptors=np.concatenate((self.map_descriptors,descriptors))[-4000:]
            (self.output/'vision'/'static_multiview_refinement.json').write_text(json.dumps({
                'source':'Additional calibrated RGB views before holding-arm contact; fixed initial visual frame',
                'pairs':audit,'surface_points_world_m':learned.tolist()},indent=2))
        learned_method=self.rgb_matcher.last_method if self.rgb_matcher is not None else None
        if depth_pose is not None:learned_method=depth_audit['method']
        if use_episode_map:learned_method='anchored_current_episode_RGB_map' if episode_audit['accepted'] else None
        # Visibility and a hand-propagated pose cannot certify registration.
        registration_valid=bool(visual_ok and source=='visual_tracking' and inliers>=12 and learned_method in (
            'measured_top_RGBD_3D_registration','measured_RGBD_3D_registration','measured_multicamera_RGBD_surface_registration','calibrated_multiview_RGB_registration',
            'independently_grounded_multiview_RGB_relocalization','RGB_PnP_supported_3D_landmarks','measured_static_RGBD_bootstrap'))
        if use_episode_map:registration_valid=bool(visual_ok and episode_audit['accepted'])
        commit_prior=translation_update is not None or learned_method in ('measured_top_RGBD_3D_registration','measured_RGBD_3D_registration','measured_multicamera_RGBD_surface_registration','calibrated_multiview_RGB_registration','RGB_PnP_supported_3D_landmarks')
        if motion_guard:
            from sensing.rgb_pose_guard import may_update_hand_prior
            commit_prior=may_update_hand_prior(learned_method)
        if visual_ok and depth_pose is not None:
            if static_bootstrap:
                first_records,first_rgb,first_masks,_,first_depths=self.initial_packets[0]
                initial_points,initial_normals,_=surface_packet(first_records,first_rgb,first_masks,first_depths)
                self.depth_tracker=DepthSurfaceTracker(np.concatenate([initial_points,depth_points]),
                    np.concatenate([initial_normals,depth_normals]),self.pose)
                depth_audit['map_reinitialized_from_stationary_views']=True
                self.rgb_matcher.add_depth_anchors(records,rgb,masks,depths)
            else:self.depth_tracker.commit_registered(depth_points,depth_normals,self.pose,depth_audit)
        if self.mode in ('rgbd','top_rgbd') and depth_audit is not None:
            with (self.output/'vision/depth_registration.jsonl').open('a') as stream:stream.write(json.dumps({'step':records[0]['step'],**depth_audit})+'\n')
        if visual_ok and self.hand_object is not None and commit_prior:
            # Weak monocular depth must not accumulate into a drifting hand-
            # object transform. Update that transform only with metric/multiview
            # evidence; otherwise retain the original measured-hand motion prior.
            self.hand_object=np.linalg.inv(hand)@self.pose
        if phase=='pregrasp':surface=self.initial_surface
        else:
            local_surface=self.initial_surface-self.origin
            surface=self.pose[:3,:3]@local_surface+self.pose[:3,3]
        opening=packet.get('gripper_opening_m',0.)
        lift=float(self.pose[2,3]-self.origin[2])
        held=visual_ok and lift>.055 and .003<opening<.079 and np.linalg.norm(self.pose[:3,3]-hand[:3,3])<.19
        for r,m,score in zip(records,masks,scores):
            suffix=f"_{r['observation_sequence']:06d}" if r.get('observation_sequence') is not None else ''
            path=self.output/'vision'/'masks'/f"{r['step']:06d}_{r['camera']}{suffix}.npy";path.parent.mkdir(exist_ok=True);np.save(path,m)
            r.update(**pose_fields(self.pose),mask_npy=str(path),mask_source='SAM2.1_RGB_prediction',
                segmentation_score=score,target_visible=bool(m.sum()>40),object_pose_source=source,
                tracking_valid=visual_ok,registration_valid=registration_valid,tracking_confidence=confidence,phase=phase,sensor_mode=self.mode)
            if depth_audit is not None:
                r['RGBD_pose_validation']={**depth_audit,
                    'independent_holdout_pass':bool(not static_bootstrap and registration_valid and depth_audit.get('accepted')),
                    'stationary_bootstrap_pass':bool(static_bootstrap and registration_valid),
                    'validation_scope':'precontact_fixed_camera_consistency' if static_bootstrap else 'measured_surface_registration'}
            if use_episode_map:
                r.update(pose_registration_verified=registration_valid,RGB_pose_validation={
                    'status':'current_episode_anchored_map' if registration_valid else 'registration_rejected',
                    'independent_holdout_pass':registration_valid,'correlated_incremental_map':True})
        if self.mode in ('rgb','rgbd','top_rgbd') and phase=='pregrasp' and self.hand_object is None and visual_ok:
            if getattr(self,'target_identity',None) is None:
                clean=[i for i,(r,m) in enumerate(zip(records,masks)) if not r.get('occluded_by_robot') and m.sum()>80]
                if clean:
                    import hashlib
                    i=max(clean,key=lambda j:masks[j].sum());y,x=np.where(masks[i]);im=Image.fromarray(rgb[i])
                    crop=(max(0,int(x.min())-16),max(0,int(y.min())-16),min(im.width,int(x.max())+17),min(im.height,int(y.max())+17))
                    im=im.crop(crop);im.thumbnail((512,512));path=self.output/'vision/target_identity.png';im.save(path)
                    self.target_identity={'image':str(path),'source_rgb':records[i]['rgb'],'step':records[i]['step'],
                        'camera':records[i]['camera'],'crop_xyxy':crop,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'scope':'Frozen current-episode pre-contact RGB identity; no CAD or truth pose.'}
                    (self.output/'vision/target_identity.json').write_text(json.dumps(self.target_identity,indent=2))
            if not hasattr(self,'map_bootstrap_records'):self.map_bootstrap_records={}
            for r in records:self.map_bootstrap_records[(r['step'],r['camera'])]=dict(r)
            # Keep a bounded time-diverse prefix, including the first frame.
            steps=sorted({key[0] for key in self.map_bootstrap_records})
            if len(steps)>80:
                keep={steps[i] for i in np.linspace(0,len(steps)-1,80).round().astype(int)}
                self.map_bootstrap_records={k:v for k,v in self.map_bootstrap_records.items() if k[0] in keep}
        landmarks=getattr(self.rgb_matcher,'last_registered_object_points',np.empty((0,3)))
        if depth_pose is not None and registration_valid:
            landmarks=observer_landmarks(records,rgb,masks,depths,self.pose,reference=self.depth_tracker.reference)
        return {'initialized':True,'records':records,'surface_center_xyz':surface.tolist(),
            'measured_depth_registration':depth_audit,
            'registration_landmarks_object_m':landmarks.tolist() if registration_valid and not use_episode_map else [],
            'visibility_landmark_camera':'wrist_right' if depth_pose is not None else 'RGB_matched_cameras',
            'object_center_xyz':self.pose[:3,3].tolist(),'estimated_object_pose':self.pose.tolist(),
            'tracking_valid':visual_ok,'tracking_source':source,'tracking_confidence':confidence,
            'registration_valid':registration_valid,'registration_basis':learned_method if registration_valid else 'insufficient_independent_RGB_registration',
            'current_episode_map':getattr(self,'episode_map_report',None),'episode_map_tracking':episode_audit,
            'feature_inliers':inliers,'map_points':len(self.map_points),'visibility_check':support,
            'visibility_reference':visibility_reference,
            'grounding_deferred':bool(self.require_ground and not packet.get('allow_grounding',True)),
            'visual_translation_update':translation_update,
            'learned_tracking_method':learned_method,
            'RGB_motion_guard':{'enabled':motion_guard,'candidate_checks':getattr(self.rgb_matcher,'last_pose_checks',[]) if motion_guard else [],
                'persistent_hand_prior_updated':bool(visual_ok and self.hand_object is not None and commit_prior)},
            'learned_anchor_landmarks':sum(len(a['world_points']) for a in self.rgb_matcher.anchors) if self.rgb_matcher is not None else 0,
            'held':bool(held),'lift_m':lift,'estimated_geometry':self.envelope,'grounding_calls':self.calls}

    def lock(self,hand_pose):
        if self.pose is None:raise ValueError('Cannot attach a kinematic prior without visual initialization')
        self.initialize_episode_rgb_map()
        self.hand_object=np.linalg.inv(np.array(hand_pose))@self.pose
        return {'hand_prior':'Initialized from visually estimated object pose and measured hand pose; validated against subsequent RGB',
            'current_episode_map':getattr(self,'episode_map_report',None)}
