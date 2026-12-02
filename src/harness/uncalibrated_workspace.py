"""Sensor-only acquisition/modeling tools for the unknown-extrinsic episode."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PYTHON='/share/personal/xiangzishang/omnisugar/envs/viga/bin/python'
BLENDER='/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'


class UncalibratedWorkspace:
    tool_names={'capture_views','revise_capture_mask','inspect_capture_mask','exclude_capture_region','inspect_capture_depth','filter_capture_depth','exclude_background_plane','inspect_correspondence','reconstruct','build_parts','inspect_asset','compare_asset_versions','restore_asset_version','inspect_view','inspect_components','group_components','edit_asset','record_review','finish'}

    def __init__(self,output,capture,limit=12,max_versions=4,fixed_input=False):
        self.output=Path(output);self.capture=capture;self.limit=min(limit,12);self.max_versions=max_versions
        self.records=[];self.latest=None;self.versions=0;self.inspected=None;self.last_review=None
        self.reviews=[];self.build_fingerprints=set();self.corrective_rounds=0
        self.capture_attempts=0;self.mask_inspections={};self.depth_inspections={}
        self.mask_attempt_limit=12
        self.pending_candidate_comparison=None
        self.fixed_input=fixed_input
        self.root=self.output/'unknown_workspace';self.root.mkdir(exist_ok=True)

    def run(self,command,log):
        # Blender otherwise returns 0 after an uncaught Python exception. Report
        # the edit failure itself, before a missing export becomes a misleading
        # downstream "empty reconstruction" diagnosis.
        command=list(command)
        if command and command[0]==BLENDER and '--python-exit-code' not in command:
            command[1:1]=['--python-exit-code','1']
        env=dict(os.environ,AGENT_OFFLINE_ONLY='1',PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
            LD_LIBRARY_PATH='/share/personal/xiangzishang/omnisugar/envs/isaac/lib',OMP_NUM_THREADS='4')
        with Path(log).open('w') as stream:
            result=subprocess.run(command,stdout=stream,stderr=stream,env=env,cwd=ROOT,timeout=900)
        if result.returncode:
            tail=Path(log).read_text(errors='replace')[-1600:]
            lines=[line.strip() for line in tail.splitlines() if line.strip()]
            exceptions=[line for line in lines if ': ' in line and
                line.split(': ',1)[0] not in ('Error','Exception') and
                line.split(': ',1)[0].endswith(('Error','Exception'))]
            reason=exceptions[-1] if exceptions else (lines[-1] if lines else 'exit code '+str(result.returncode))
            raise ValueError('Local tool failed; previous asset preserved: '+reason+'; log: '+str(log))

    def status(self):
        from sensing.uncalibrated_input import reconstruction_camera_counts
        counts=reconstruction_camera_counts(self.records)
        from sensing.uncalibrated_input import verified_mask_source
        return dict(capture_count=len(self.records),capture_limit=self.limit,asset_versions=self.versions,asset_version_limit=self.max_versions,
            quality_status='unresolved' if self.last_review and self.last_review.get('defects') else 'not_independently_assessed',
            asset_uses_latest_inputs=self.inputs_current(),
            asset_available=self.latest is not None,corrective_rounds=self.corrective_rounds,last_review=self.last_review,
            mask_attempt_limit=self.mask_attempt_limit,
            previous_review_pending_recheck=self.reviews[-1] if self.reviews and self.last_review is None else None,
            captured_sensor_views=counts,unsegmented_view_ids=[r.get('id') for r in self.records if not verified_mask_source(r.get('mask_source'))],
            missing_required_camera_measurements=[] if self.fixed_input else [name for name,n in counts.items() if n==0])

    def inputs_current(self):
        source=self.root/'inputs.json'
        if self.latest is None or not source.exists():return None
        report=self.latest/'report.json'
        if not report.exists():return False
        return json.loads(report.read_text()).get('input_manifest_sha256')==hashlib.sha256(source.read_bytes()).hexdigest()

    def capture_mask_images(self,records):
        from harness.capture_masks import mask_review
        from harness.codex_agent import image_data
        images=[]
        for record in records:
            path=self.root/f'capture_mask_review_{record["id"]:02d}.png'
            mask_review(record,path)
            images.append(image_data(path,maximum=(1008,528)))
        return images

    def available_assets(self):
        """Completed exports only; failed and half-built versions are excluded."""
        rows=[]
        for path in sorted(self.root.iterdir()):
            if not path.is_dir() or not all((path/f).is_file() for f in ('candidate.ply','mesh.obj','scene.blend','report.json','inspection.json','components.json')):continue
            rows.append(dict(version=path.name,current=path==self.latest,
                mesh_sha256=hashlib.sha256((path/'candidate.ply').read_bytes()).hexdigest(),
                input_manifest_sha256=json.loads((path/'report.json').read_text()).get('input_manifest_sha256'),
                mask_snapshot_available=(path/'source_inputs.json').is_file()))
        return rows

    def handle(self,name,args,agent):
        from harness.codex_agent import image_data,review_indices
        if name=='compare_asset_versions':
            available={r['version'] for r in self.available_assets()};versions=[args['first'],args['second']]
            if len(set(versions))!=2 or not set(versions)<=available:raise ValueError('Choose two distinct completed versions listed by inspect_asset')
            parent=self.root/'candidate_comparisons';parent.mkdir(exist_ok=True)
            # Evidence only: comparing never promotes a candidate.
            out=parent/f'comparison_{len(list(parent.glob("comparison_*.log"))):03d}'
            self.run([PYTHON,str(ROOT/'scripts/compare_unknown_candidates.py'),'--first',str(self.root/versions[0]),
                '--second',str(self.root/versions[1]),'--inputs',str(self.root/'inputs.json'),'--output',str(out)],parent/(out.name+'.log'))
            result=json.loads((out/'comparison.json').read_text())
            if self.pending_candidate_comparison and set(versions)==set(self.pending_candidate_comparison):
                self.pending_candidate_comparison=None
            return dict(**result,_images=[image_data(out/p,maximum=None) for p in result['review_images']])
        if name=='restore_asset_version':
            if args['version'] not in {r['version'] for r in self.available_assets()}:raise ValueError('Choose a completed version listed by inspect_asset')
            if not args['reason'].strip():raise ValueError('Explain why the prior version is preferable')
            target=self.root/args['version'];previous=self.latest
            if target==previous:raise ValueError('This version is already current')
            restore_masks=args.get('restore_masks',False)
            if restore_masks:
                snapshot=target/'source_inputs.json'
                if not snapshot.exists():raise ValueError('This version has no retained input manifest')
                expected=json.loads((target/'report.json').read_text()).get('input_manifest_sha256')
                if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=expected:raise ValueError('Retained input manifest does not match this asset')
                old=json.loads(snapshot.read_text())['records']
                identity=lambda rows:[{k:v for k,v in r.items() if k not in ('mask_npy','mask_source')} for r in rows]
                if identity(old)!=identity(self.records):raise ValueError('Cannot discard or replace acquired photos while restoring masks; rebuild from the current captures')
                if any(not Path(r['mask_npy']).is_file() for r in old):raise ValueError('Prior mask evidence is missing')
                (self.root/'inputs.json').write_bytes(snapshot.read_bytes());self.records=old
                self.mask_inspections={}
            self.latest=target;self.inspected=None;self.last_review=None;agent.latest_asset=target
            for src,dst in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:shutil.copy2(target/src,self.output/dst)
            with (self.root/'restorations.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(previous=previous.name if previous else None,restored=target.name,reason=args['reason'],
                    asset_versions_consumed=self.versions,inputs_unchanged=not restore_masks,raw_RGBD_unchanged=True,
                    mask_manifest_restored=restore_masks))+'\n')
            return dict(**self.status(),restored_version=target.name,mask_manifest_restored=restore_masks,
                instruction='Inspect the restored asset before reviewing or finishing. Saved photos/masks and version budget are unchanged; an older input manifest may still require rebuilding.')
        if name=='inspect_components':
            if self.latest is None:raise ValueError('Group components before inspecting component identities')
            folder=self.latest/'component_review';path=folder/'manifest.json'
            if not path.exists():raise ValueError('No component evidence packet on this asset; group components first')
            packet=json.loads(path.read_text())
            if packet['source_mesh_sha256']!=hashlib.sha256((self.latest/'mesh.obj').read_bytes()).hexdigest():
                raise ValueError('Component review packet is stale after an edit; regenerate grouping evidence')
            requested=args['component_names'];rows=[r for r in packet['parts'] if r['name'] in requested]
            if len(rows)!=len(requested) or not 1<=len(rows)<=4:
                raise ValueError('Choose one to four unique exported component names. Available: '+json.dumps([r['name'] for r in packet['parts']]))
            return dict(parts=rows,unresolved_surface_area_fraction=packet.get('unresolved_surface_area_fraction'),
                instruction=('Red is the actual authored component, grey the other geometry, in independently framed views. Compare identity and completeness against original inspect_view photos. No image-mask assignment or independent acceptance is implied.'
                    if packet.get('evidence_layout')=='independent_geometry_turntable' else
                    'For each component images are full-frame overview followed by local native-pixel crop when available. Compare source photo, hypothesis mask and actual exported red group. The mask/name is not truth. Use overview for distant leakage and local crop for shaft/body coverage. Display resizing adds no measured detail. Coordinates for new seeds come only from inspect_view, not this sheet.'),
                _images=[image_data(folder/r[key],maximum=None) for r in rows for key in ('review_image','detail_review_image') if r.get(key)])
        if name=='finish' and args.get('incomplete') is True:
            if not args.get('reason','').strip():raise ValueError('Explain the observed failure before ending incomplete')
            agent.finished=True;agent.proxy.handoff=True
            agent.submitted=dict(tool='finish_episode',reason=args['reason'],incomplete=True,
                asset_available=self.latest is not None,corrective_rounds=self.corrective_rounds)
            (self.root/'completion.json').write_text(json.dumps(dict(**self.status(),
                agent_requested_finish=True,explicitly_incomplete=True,reason=args['reason'],
                full_asset_accepted=None,acceptance_status='not_assessed'),indent=2))
            return dict(status='reported_incomplete',end_turn_now=True,asset_available=self.latest is not None)
        if name=='inspect_view':
            matching=[r for r in self.records if r['id']==args['view_id']]
            if len(matching)!=1:raise ValueError('Unknown acquired view ID')
            return dict(view_id=args['view_id'],coordinates='0..1000 in this full source image',
                _images=[image_data(matching[0]['rgb'],maximum=None)])
        if name=='inspect_correspondence':
            if self.latest is None or not self.inputs_current():
                raise ValueError('Reconstruct the current observations before inspecting estimated correspondences')
            from harness.capture_correspondence import correspondence_review
            folder=self.root/'correspondences';folder.mkdir(exist_ok=True)
            serial=len(list(folder.glob('query_*.json')))+1;path=folder/f'query_{serial:03d}'
            details=correspondence_review(self.records,self.latest/'report.json',args['view_id'],
                args['pixel_xy_1000'],path.with_suffix('.png'))
            details['input_manifest_sha256']=hashlib.sha256((self.root/'inputs.json').read_bytes()).hexdigest()
            path.with_suffix('.json').write_text(json.dumps(details,indent=2))
            return dict(**details,_images=[image_data(path.with_suffix('.png'),maximum=None)])
        if name in ('inspect_capture_depth','filter_capture_depth','exclude_background_plane'):
            from harness.capture_depth import inspect_depth,filter_depth,evidence_identity,exclude_background_plane
            from sensing.uncalibrated_input import verified_mask_source
            import numpy as np
            matching=[r for r in self.records if r['id']==args['view_id']]
            if len(matching)!=1:raise ValueError('Unknown acquired view ID')
            record=matching[0];folder=self.root/'depth_mask_edits';folder.mkdir(exist_ok=True)
            if name in ('filter_capture_depth','exclude_background_plane'):
                if not verified_mask_source(record.get('mask_source')):
                    raise ValueError('Segment the object from RGB before filtering its retained depth')
                if self.depth_inspections.get(record['id'])!=evidence_identity(record):
                    raise ValueError('Inspect the current capture depth before choosing a depth interval')
                if not args['reason'].strip():raise ValueError('Identify observed background and justify the chosen depth interval')
                previous=record['mask_npy'];before=evidence_identity(record)
                plane=None
                if name=='filter_capture_depth':mask,removed=filter_depth(record,args['near_m'],args['far_m'],args.get('polygon_xy_1000'))
                else:
                    mask,plane=exclude_background_plane(record,args['background_points_xy_1000'],args['tolerance_m'])
                    removed=plane['removed_pixels']
                serial=len(list(folder.glob('edit_*.json')))+1
                target=folder/f'view_{record["id"]:02d}_edit_{serial:02d}.npy';np.save(target,mask)
                evidence=dict(view_id=record['id'],operation=('subtract_agent_selected_background_plane' if plane else 'retain_agent_selected_camera_Z_interval'),
                    near_m=args.get('near_m'),far_m=args.get('far_m'),polygon_xy_1000=args.get('polygon_xy_1000'),
                    background_points_xy_1000=args.get('background_points_xy_1000'),plane_fit=plane,
                    reason=args['reason'],previous_mask=previous,previous_evidence_sha256=before,
                    new_mask=str(target),removed_pixels=removed,GT_used=False,raw_RGBD_unchanged=True)
                (folder/f'edit_{serial:02d}.json').write_text(json.dumps(evidence,indent=2))
                record['mask_npy']=str(target);record['mask_source']='agent_RGB_depth_plane' if plane else 'agent_RGB_camera_Z_interval'
                (self.root/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=self.records),indent=2))
            review=folder/f'review_{record["id"]:02d}.png'
            details=inspect_depth(record,review,args.get('samples_xy_1000',()))
            self.depth_inspections[record['id']]=details['evidence_sha256']
            result=dict(**self.status(),**details,_images=[image_data(review,maximum=None)])
            if name in ('filter_capture_depth','exclude_background_plane'):
                result.update(removed_pixels=removed,rebuild_required=True)
                if plane:result['plane_fit']=plane
            return result
        if name in ('inspect_capture_mask','exclude_capture_region'):
            from harness.capture_masks import mask_review,exclude_polygon
            import numpy as np
            from PIL import Image
            matching=[r for r in self.records if r['id']==args['view_id']]
            if len(matching)!=1:raise ValueError('Unknown acquired view ID')
            record=matching[0];folder=self.root/'exact_mask_edits';folder.mkdir(exist_ok=True)
            if name=='exclude_capture_region':
                current_hash=hashlib.sha256(Path(record['mask_npy']).read_bytes()).hexdigest()
                if self.mask_inspections.get(record['id'])!=current_hash:
                    raise ValueError('Inspect the current capture mask before selecting an exclusion polygon')
                previous=record['mask_npy'];mask,removed=exclude_polygon(np.load(previous),args['polygon_xy_1000'])
                serial=len(list(folder.glob('edit_*.json')))+1
                target=folder/f'view_{record["id"]:02d}_edit_{serial:02d}.npy';np.save(target,mask)
                Image.fromarray(np.where(mask[...,None],np.array(Image.open(record['rgb']).convert('RGB')),255).astype('uint8')).save(target.with_suffix('.png'))
                evidence=dict(view_id=record['id'],operation='subtract_agent_selected_polygon',
                    polygon_xy_1000=args['polygon_xy_1000'],reason=args['reason'],previous_mask=previous,
                    previous_mask_sha256=hashlib.sha256(Path(previous).read_bytes()).hexdigest(),
                    new_mask=str(target),removed_pixels=removed,GT_used=False,raw_RGBD_unchanged=True)
                (folder/f'edit_{serial:02d}.json').write_text(json.dumps(evidence,indent=2))
                record['mask_npy']=str(target);record['mask_source']='agent_RGB_polygon_exclusion'
                (self.root/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=self.records),indent=2))
            review=folder/f'review_{record["id"]:02d}.png';details=mask_review(record,review)
            self.mask_inspections[record['id']]=details['mask_sha256']
            return dict(**self.status(),**details,instruction='Inspect the retained pixels; after a mask edit rebuild and inspect the asset.',
                        _images=[image_data(review,maximum=None)])
        if name=='revise_capture_mask':
            matching=[r for r in self.records if r['id']==args['view_id']]
            if len(matching)!=1:raise ValueError('Unknown acquired view ID')
            record=matching[0]
            from PIL import Image
            from sensing.pixel_prompts import validate_capture_prompt
            with Image.open(record['rgb']) as image:
                validate_capture_prompt(args,image.width,image.height)
            folder=self.root/'mask_revisions';folder.mkdir(exist_ok=True)
            attempts=[int(p.stem.removeprefix('request_')) for p in folder.glob('request_*.json')
                      if p.stem.removeprefix('request_').isdigit()]
            if len(attempts)>=self.mask_attempt_limit:raise ValueError('Mask revision limit reached; use new evidence or report unresolved segmentation')
            number=max(attempts,default=0)+1
            prompt={k:args[k] for k in ('box_xyxy_1000','positive_points_1000','negative_points_1000')}
            replacement=dict(record,mask_npy=str(folder/f'view_{record["id"]:02d}_revision_{number:02d}_mask.npy'),prompt=prompt)
            request=folder/f'request_{number:02d}.json'
            request.write_text(json.dumps(dict(views=[replacement],previous_mask=record['mask_npy'],reason=args['reason']),indent=2))
            self.run([PYTHON,str(ROOT/'scripts/segment_unknown_views.py'),'--request',str(request)],request.with_suffix('.log'))
            segmentation=json.loads(request.with_name(request.stem+'_result.json').read_text())[0]
            from harness.capture_masks import mask_review
            preview=folder/f'revision_{number:02d}_review.png';mask_evidence=mask_review(replacement,preview)
            record['mask_npy']=replacement['mask_npy']
            record['mask_source']='agent_RGB_prompts_SAM2'
            (self.root/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=self.records),indent=2))
            return dict(**self.status(),view_id=record['id'],raw_photo_unchanged=True,
                mask_evidence=mask_evidence,segmentation_diagnostics=segmentation,
                instruction='Inspect this revised mask. Rebuild before judging its effect on the asset. Original RGB-D and masks remain archived.',
                _images=[image_data(preview,maximum=(1008,528))])
        if name=='group_components':
            if self.latest is None:raise ValueError('Build before grouping')
            if self.versions>=self.max_versions:raise ValueError('Asset version limit reached')
            previous=self.latest;out=self.root/f'asset_{self.versions:02d}';self.versions+=1
            package=self.root/f'group_inputs_{self.versions:02d}'
            self.run([PYTHON,str(ROOT/'scripts/prepare_estimated_pose_package.py'),'--asset',str(previous),
                '--output',str(package),'--native-inputs',str(self.root/'inputs.json')],self.root/f'group_prepare_{self.versions:02d}.log')
            proposal=self.root/f'group_proposal_{self.versions:02d}.json';proposal.write_text(json.dumps(args,indent=2))
            self.run([PYTHON,str(ROOT/'scripts/group_observed_components.py'),'--inputs',str(package),
                '--mesh',str(previous/'candidate.ply'),'--output',str(out),'--proposal',str(proposal)],self.root/f'group_{self.versions:02d}.log')
            for f in previous.iterdir():
                if f.name in ('report.json','processed_depths.npz','candidate.ply') or f.name.startswith('input_'):shutil.copy2(f,out/f.name)
            self.run([BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),
                '--','--directory',str(out),'--partition'],out/'blender.log')
            self.run([PYTHON,str(ROOT/'scripts/package_semantic_part_review.py'),'--partition',str(out),
                '--inputs',str(package),'--output',str(out/'component_review')],out/'component_review.log')
            self.run([PYTHON,str(ROOT/'scripts/inspect_unknown_asset.py'),'--asset',str(out)],out/'inspect.log')
            expected=json.loads((out/'report.json').read_text()).get('input_manifest_sha256')
            candidates=[self.root/'inputs.json']+([previous/'source_inputs.json'] if previous else [])
            for manifest in candidates:
                if manifest.exists() and hashlib.sha256(manifest.read_bytes()).hexdigest()==expected:
                    shutil.copy2(manifest,out/'source_inputs.json');break
            if self.last_review is not None:self.corrective_rounds+=1
            self.latest=out;self.inspected=None;self.last_review=None;agent.latest_asset=out;agent.asset_rounds=self.versions
            for src,dst in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:shutil.copy2(out/src,self.output/dst)
            packet=json.loads((out/'component_review/manifest.json').read_text());unassigned=packet.get('unassigned_surface')
            return dict(**self.status(),parts=json.loads((out/'components.json').read_text()),
                component_coverage={k:v for k,v in json.loads((out/'partition.json').read_text()).items() if k in
                    ('observed_faces','assigned_faces','unresolved_faces','unresolved_reasons','unresolved_by_view','diagnostic_note','component_seed_view_ids','coverage_view_ids')},
                mask_ownership=json.loads((out/'mask_ownership.json').read_text()) if (out/'mask_ownership.json').exists() else [],
                component_review_available=True,
                reviewable_component_names=[r['name'] for r in packet['parts']],
                unassigned_surface=unassigned,
                _images=[image_data(out/'component_review'/unassigned['review_image'],maximum=None)] if unassigned and unassigned.get('review_image') else [],
                instruction='Use inspect_components on the returned names to compare each actual exported group with its source photos, then inspect_asset. The attached red unassigned-surface diagnostic includes existing views without part masks. UnresolvedSurface is NOT background and cannot be assigned wholesale to the largest named group. Inspect source pixels and correct supported ownership; retain unresolved status where ambiguous. Conflicting masks need ownership correction. These are editable hypotheses, not independently verified physical parts.')
        if name=='capture_views':
            if self.fixed_input:raise ValueError('Fixed-input comparison cannot acquire additional observations')
            views=args['views']
            if len(self.records)+len(views)>self.limit:raise ValueError('View budget exhausted; inspect the asset')
            if len({r['camera'] for r in views})!=len(views):raise ValueError('Do not duplicate a camera in one capture')
            missing=set(self.status()['missing_required_camera_measurements'])-{r['camera'] for r in views}
            if self.limit-len(self.records)-len(views)<len(missing):
                raise ValueError('Reserve capture capacity for missing required cameras: '+', '.join(sorted(missing))+'. Frame and capture them before spending the remaining slots.')
            next_id=max((r['id'] for r in self.records),default=-1)+1
            rows=self.capture(views,next_id)
            if any(r.get('source_camera') not in (None,'top','wrist_right') or r.get('camera_purpose','reconstruction')!='reconstruction' for r in rows):
                raise ValueError('Grasp-only measurements cannot be saved for reconstruction')
            self.capture_attempts+=1
            request=self.root/f'capture_{self.capture_attempts:02d}.json';request.write_text(json.dumps(dict(views=rows),indent=2))
            self.run([PYTHON,str(ROOT/'scripts/segment_unknown_views.py'),'--request',str(request)],request.with_suffix('.log'))
            segmentation=json.loads(request.with_name(request.stem+'_result.json').read_text())
            from sensing.view_novelty import repeated_target_view
            accepted=[];duplicates=[]
            for r in rows:
                if any(repeated_target_view(r,old) for old in self.records):
                    duplicates.append(r['id']);continue
                r['id']=len(self.records)
                self.records.append({k:r[k] for k in ('id','rgb','depth_npy','mask_npy','intrinsics','intrinsics_source')})
                self.records[-1]['mask_source']='agent_RGB_prompts_SAM2'
                for key in ('source_camera','camera_purpose'):
                    if key in r:self.records[-1][key]=r[key]
                accepted.append(r)
            manifest=dict(camera_extrinsics='unknown',records=self.records)
            (self.root/'inputs.json').write_text(json.dumps(manifest,indent=2))
            agent.observation['capture_count']=len(self.records)
            if getattr(agent,'acquisition_capture',None):agent.acquisition_capture(accepted)
            import numpy as np
            from harness.capture_masks import capture_framing
            quality=[]
            for r in rows:
                quality.append(dict(view_id=r['id'],**capture_framing(np.load(r['mask_npy']))))
            return dict(**self.status(),new_view_ids=[r['id'] for r in accepted],duplicate_views_not_counted=duplicates,
                acquisition_protocol=agent.acquisition_provider() if getattr(agent,'acquisition_provider',None) else None,
                image_quality=quality,segmentation_diagnostics=segmentation,
                source='agent-selected RGB masks + raw RGB-D; no poses supplied',
                instruction='A new timestamp is not a new target view. Move the observing wrist or expose a different object side if duplicate evidence was rejected.',
                _images=self.capture_mask_images(rows))
        if name in ('reconstruct','edit_asset','build_parts'):
            if self.versions>=self.max_versions:raise ValueError('Asset version limit reached; inspect and report remaining defects')
            previous=self.latest;out=self.root/f'asset_{self.versions:02d}'
            fingerprint=None;comparison_base=previous
            if name=='reconstruct':
                if len(self.records)<2:raise ValueError('Acquire at least two views before reconstruction')
                pending=[r.get('id') for r in self.records if r.get('mask_source')=='pending_agent_segmentation']
                if pending:raise ValueError('Segment raw views with revise_capture_mask before reconstruction: '+str(pending))
                source=self.root/'inputs.json'
                from harness.pose_reuse import reconstruction_key
                from geometry.fusion_resolution import fusion_parameters
                previous_report=json.loads((previous/'report.json').read_text()) if previous is not None and (previous/'report.json').is_file() else {}
                parameters=fusion_parameters(args.get('voxel_m'),previous_report)
                reuse,fingerprint=reconstruction_key(previous,source,args.get('reestimate_poses',False),args.get('voxel_m'))
                if fingerprint in self.build_fingerprints:raise ValueError('Unchanged evidence already reconstructed with this pose policy and resolution; use a supported change')
                self.versions+=1
                if reuse:
                    self.run([PYTHON,str(ROOT/'scripts/refuse_unknown_masks.py'),'--previous',str(previous),'--inputs',str(source),
                        '--output',str(out),'--voxel-m',str(parameters['voxel_m'])],self.root/f'build_{self.versions:02d}.log')
                else:
                    self.run([PYTHON,str(ROOT/'scripts/reconstruct_unknown_extrinsics.py'),'--inputs',str(source),
                        '--output',str(out),'--voxel-m',str(parameters['voxel_m']),
                        '--sdf-trunc-m',str(parameters['sdf_trunc_m']),
                        '--refine-measured-overlap','--device',os.getenv('PERCEPTION_DEVICE','cuda:2')],self.root/f'build_{self.versions:02d}.log')
                report=json.loads((out/'report.json').read_text())
                joint=None
                if not reuse:
                    from harness.registration_candidate import joint_candidate
                    joint=joint_candidate(self,out,source,previous)
                    if joint is not None:comparison_base=out;out=joint
                if not reuse and joint is None and len(report['fused_view_ids'])<.6*len(self.records):
                    recovery=out.with_name(out.name+'_pose_recovery')
                    self.run([PYTHON,str(ROOT/'scripts/repair_unknown_registration.py'),'--source',str(out),
                        '--output',str(recovery)],self.root/f'registration_{self.versions:02d}.log')
                    repaired=json.loads((recovery/'report.json').read_text())
                    if len(repaired['fused_view_ids'])>len(report['fused_view_ids']):
                        # Keep the pre-recovery hypothesis fully reviewable.
                        # More fused views only nominates a candidate; Codex
                        # must compare both before calling the workflow done.
                        self.run([BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),
                            '--','--directory',str(out)],out/'blender.log')
                        self.run([PYTHON,str(ROOT/'scripts/inspect_unknown_asset.py'),'--asset',str(out)],out/'inspect.log')
                        from harness.pose_reuse import retain_source_manifest
                        retain_source_manifest(out,source,previous)
                        comparison_base=out;out=recovery
                command=[BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),'--','--directory',str(out)]
            else:
                if previous is None:raise ValueError('Call reconstruct for a measurement reference before building or editing parts')
                from policy.viga_adapter import validate_scene_code
                validate_scene_code(args['code']);out.mkdir();self.versions+=1
                for f in previous.iterdir():
                    if f.name in ('report.json','processed_depths.npz') or f.name.startswith('input_'):shutil.copy2(f,out/f.name)
                code=out/('build_parts.py' if name=='build_parts' else 'edit.py');code.write_text(args['code'])
                command=[BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),
                    '--','--directory',str(out),'--previous',str(previous),'--code',str(code)]
                if name=='build_parts':command.append('--author-parts')
            self.run(command,out/'blender.log')
            authored=name=='build_parts' or (name=='edit_asset' and (previous/'construction.json').exists())
            if authored:
                if name=='edit_asset':
                    origin=json.loads((previous/'construction.json').read_text())
                    origin.update(latest_edit_sha256=hashlib.sha256(code.read_bytes()).hexdigest())
                    # The construction diagnostic described the pre-edit export.
                    # Its original file remains in the previous asset version.
                    origin.pop('surface_retention',None)
                    (out/'construction.json').write_text(json.dumps(origin,indent=2))
                    components=json.loads((out/'components.json').read_text())
                    (out/'partition.json').write_text(json.dumps(dict(parts=[dict(name=c['name'],description=c['name']) for c in components],GT_read=False),indent=2))
                self.run([PYTHON,str(ROOT/'scripts/package_group_turntables.py'),'--partition',str(out),
                    '--output',str(out/'component_review')],out/'component_review.log')
            elif name=='edit_asset' and (previous/'proposal.json').exists():
                # Retain the input hypotheses, never the stale rendered review.
                # The packet is regenerated against the actual edited mesh.
                for filename in ('proposal.json','partition.json'):
                    shutil.copy2(previous/filename,out/filename)
                if (previous/'part_masks').exists():shutil.copytree(previous/'part_masks',out/'part_masks')
                package=self.root/f'edit_group_inputs_{self.versions:02d}'
                self.run([PYTHON,str(ROOT/'scripts/prepare_estimated_pose_package.py'),'--asset',str(out),
                    '--output',str(package),'--native-inputs',str(self.root/'inputs.json')],out/'prepare_component_review.log')
                self.run([PYTHON,str(ROOT/'scripts/package_semantic_part_review.py'),'--partition',str(out),
                    '--inputs',str(package),'--output',str(out/'component_review')],out/'component_review.log')
            self.run([PYTHON,str(ROOT/'scripts/inspect_unknown_asset.py'),'--asset',str(out)],out/'inspect.log')
            from harness.pose_reuse import retain_source_manifest
            retain_source_manifest(out,self.root/'inputs.json',previous)
            if fingerprint:self.build_fingerprints.add(fingerprint)
            if previous is not None and self.last_review is not None:self.corrective_rounds+=1
            self.latest=out;self.inspected=None;self.last_review=None
            if comparison_base is not None and comparison_base.name in {r['version'] for r in self.available_assets()}:
                self.pending_candidate_comparison=[comparison_base.name,out.name]
            agent.latest_asset=out;agent.asset_rounds=self.versions
            for source,target in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:shutil.copy2(out/source,self.output/target)
            return dict(**self.status(),comparison_required=self.pending_candidate_comparison,
                construction_surface_retention=(json.loads((out/'construction.json').read_text()).get('surface_retention') if name=='build_parts' else None),
                instruction='Inspect the new acquired-photo/render pairs. If comparison_required is present, compare those two completed candidates before finishing, then retain or restore the photo-supported choice.')
        if self.latest is None:raise ValueError('No reconstructed asset yet')
        fingerprint=hashlib.sha256((self.latest/'candidate.ply').read_bytes()).hexdigest()
        if name=='inspect_asset':
            data=json.loads((self.latest/'inspection.json').read_text());self.inspected=fingerprint
            pairs=data['review_pairs'];selected=data.get('priority_view_ids') or review_indices(len(pairs),3)
            shown=[pairs[i] for i in selected]
            if data.get('detail_review_pairs'):
                shown=[shown[0]]+[data['detail_review_pairs'][i] for i in selected]
            report=json.loads((self.latest/'report.json').read_text())
            component_packet=self.latest/'component_review/manifest.json'
            return dict(**data,**self.status(),fused_view_ids=report['fused_view_ids'],
                surface_fusion_parameters=report.get('surface_fusion_parameters',dict(voxel_m=.001,sdf_trunc_m=.004)),
                available_asset_versions=self.available_assets(),
                registration_diagnostics=report['measured_overlap_refinement'],
                registration_recovery=report.get('recovery_diagnostics',[]),
                editable_components=json.loads((self.latest/'components.json').read_text()),
                construction=json.loads((self.latest/'construction.json').read_text()) if (self.latest/'construction.json').exists() else None,
                component_review_available=component_packet.exists(),
                reviewable_component_names=[r['name'] for r in json.loads(component_packet.read_text())['parts']] if component_packet.exists() else [],
                component_review_summary={k:v for k,v in json.loads(component_packet.read_text()).items() if k in ('proposal_count','unresolved_surface_area_fraction','uncertainty')} if component_packet.exists() else None,
                _images=[image_data(self.latest/p,maximum=(1008,528)) for p in shown])
        if self.inspected!=fingerprint:raise ValueError('Inspect the current asset before review or finish')
        finishing=name=='finish' or (name=='record_review' and args.get('next_action')=='finish')
        if finishing and self.pending_candidate_comparison and self.latest.name in self.pending_candidate_comparison:
            raise ValueError('Compare the completed candidates before finishing: '+', '.join(self.pending_candidate_comparison)+'. More fused views or a successful export cannot choose the better asset.')
        missing=self.status()['missing_required_camera_measurements']
        if finishing and missing and len(self.records)<self.limit:
            raise ValueError('Required reconstruction measurements are missing: '+', '.join(missing)+'. Viewing RGB is not capture. Continue with image-guided framing and capture_views, then rebuild and inspect before finishing.')
        if finishing and self.inputs_current() is False and self.versions<self.max_versions:
            raise ValueError('Current asset predates saved captures or revised masks. Reconstruct from the latest inputs, inspect, and review before finishing.')
        if name=='record_review':
            if args['next_action'] not in ('acquire','edit','finish'):raise ValueError('Choose acquire, edit or finish')
            if self.fixed_input and args['next_action']=='acquire':raise ValueError('Fixed observations: edit or finish with remaining defects')
            self.last_review={**args,'asset_sha256':fingerprint,'source':'Codex image review','independent_acceptance':False}
            self.reviews.append(self.last_review);agent.reviews=self.reviews
            (self.root/'reviews.json').write_text(json.dumps(self.reviews,indent=2))
            if args['next_action']!='finish':return dict(**self.status(),instruction='Choose the correction yourself; no robot motion was added.')
        expected='fixed_reconstruction' if self.fixed_input else 'held_inspection'
        if agent.observation.get('task_stage')!=expected:raise ValueError('Complete grasp and held inspection before finishing the full workflow')
        if name=='finish' and (not self.last_review or self.last_review['asset_sha256']!=fingerprint):
            raise ValueError('Record an explicit current asset review before finishing')
        agent.finished=True;agent.proxy.handoff=True;agent.submitted=dict(tool='finish_episode',reason=args['reason'],
            asset_available=True,review=self.last_review,corrective_rounds=self.corrective_rounds)
        (self.root/'completion.json').write_text(json.dumps(dict(**self.status(),
            agent_requested_finish=True,full_asset_accepted=None,acceptance_status='not_assessed',
            robot_acquisition=not self.fixed_input),indent=2))
        missing=self.status()['missing_required_camera_measurements']
        return dict(status='protocol_incomplete' if missing or self.inputs_current() is False else 'workflow_finished',
            asset_uses_latest_inputs=self.inputs_current(),
            missing_required_camera_measurements=missing,end_turn_now=True,
            full_asset_accepted=None,acceptance_status='not_assessed')
