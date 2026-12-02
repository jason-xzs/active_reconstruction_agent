"""Controlled raw-observation variant whose geometry is built in Blender.

Shares acquisition evidence, tool execution, budgets and review/restore semantics.
It exposes no fused mesh. An explicit optional measurement tool estimates poses
to constrain authored dimensions; these measurements never become output geometry.
"""
import hashlib,json,os,shutil
from pathlib import Path
from harness.uncalibrated_workspace import UncalibratedWorkspace,ROOT,PYTHON,BLENDER


class ProgramWorkspace(UncalibratedWorkspace):
    excluded_tools={'reconstruct','group_components','inspect_correspondence'}
    tool_names=(UncalibratedWorkspace.tool_names-excluded_tools)|{'fit_program_dimensions'}

    def source_depth_comparison(self,versions):
        """Compare both unchanged candidates against the same selected observations."""
        evidence=getattr(self,'last_program_measurement',None)
        if evidence is None:return dict(available=False,reason='No completed source-depth check in this task')
        from harness.capture_depth import evidence_identity
        selected=[r for r in self.records if r['id'] in evidence['source_view_ids']]
        identity=dict(inputs=dict(camera_extrinsics='unknown',records=selected),evidence=[evidence_identity(r) for r in selected])
        signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
        if signature!=evidence['signature']:
            return dict(available=False,reason='Selected photographs or masks changed; request a fresh depth check')
        measurement=evidence['measurement'];rows=[]
        for version in versions:
            asset=self.root/version;mesh=asset/'candidate.ply';output=asset/('depth_comparison_'+signature)
            original=asset/('depth_dimensions_'+signature)
            if (original/'fit.json').exists():output=original
            if not output.exists():
                self.run([PYTHON,str(ROOT/'scripts/fit_program_depth.py'),'--mesh',str(mesh),
                    '--measurement',str(measurement),'--output',str(output)],asset/('depth_comparison_'+signature+'.log'))
            result=json.loads((output/'fit.json').read_text())
            if Path(result['source_mesh']).resolve()!=mesh.resolve():
                raise ValueError('Cached source-depth comparison belongs to a different candidate')
            for name,digest in result['input_sha256'].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
                    raise ValueError('Cached source-depth comparison does not match its frozen inputs')
            rows.append(dict(version=version,asset_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest(),
                unscaled_observation_error_mm=result['before']['check'],
                proposed_scale_is_not_applied=True,
                local_depth_errors=[{k:v for k,v in row.items() if k!='image'} for row in result.get('source_residuals',{}).get('views',[])],
                source_report=str(output/'fit.json')))
        common=None
        if os.getenv('HARNESS_FIXED_LOCAL_COMPARISON','0')=='1' and len(versions)==2:
            destination=self.root/'local_comparisons'/('_'.join(versions)+'_'+signature)
            destination.parent.mkdir(exist_ok=True)
            if not (destination/'report.json').exists():
                self.run([PYTHON,str(ROOT/'scripts/compare_program_candidates.py'),
                    '--first',str(self.root/versions[0]/'candidate.ply'),
                    '--second',str(self.root/versions[1]/'candidate.ply'),
                    '--fit',rows[0]['source_report'],'--output',str(destination)],
                    destination.parent/(destination.name+'.log'))
            common=json.loads((destination/'report.json').read_text())
            for name,digest in common['files_sha256'].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Local comparison cache changed')
            common['report_path']=str(destination/'report.json')
        return dict(available=True,source_view_ids=evidence['source_view_ids'],versions=rows,asset_modified=False,
            fixed_pose_local_comparison=common,
            GT_used=False,automatic_winner=None,
            scope='Both current meshes rigidly aligned to identical recorded depth. Compare before-fit error, not the hypothetical optimized result. Occlusion, masks and estimated poses can still bias this diagnostic.',
            instruction='Check whether your edit improved agreement with the measured surfaces as well as visible structure. If an edit worsens this evidence, inspect or repair it and state the concrete reason before selecting it; visual plausibility alone does not verify size.')

    def handle(self,name,args,agent):
        from harness.codex_agent import image_data
        if name in self.excluded_tools:
            raise ValueError('Program-geometry comparison exposes photographs and depth measurements, not a measured mesh')
        if name=='fit_program_dimensions':
            if self.latest is None:raise ValueError('Construct a named-part program model first')
            ids=args['view_ids']
            if len(set(ids))!=len(ids) or not 2<=len(ids)<=12:raise ValueError('Choose 2..12 distinct acquired views')
            selected=[r for r in self.records if r['id'] in ids]
            from sensing.uncalibrated_input import verified_mask_source
            if len(selected)!=len(ids) or any(not verified_mask_source(r.get('mask_source')) for r in selected):
                raise ValueError('First segment and inspect each chosen view; raw background depth cannot fit object dimensions')
            inputs=dict(camera_extrinsics='unknown',records=selected)
            from harness.capture_depth import evidence_identity
            identity=dict(inputs=inputs,evidence=[evidence_identity(r) for r in selected])
            signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
            measurement=self.root/('depth_measurement_'+signature)
            source=self.root/('depth_measurement_'+signature+'.json')
            if not measurement.exists():
                source.write_text(json.dumps(inputs,indent=2))
                self.run([PYTHON,str(ROOT/'scripts/reconstruct_unknown_extrinsics.py'),'--inputs',str(source),
                    '--output',str(measurement),'--measurement-only','--refine-measured-overlap',
                    '--surface-metric-init','--crop-foreground'],self.root/('depth_measurement_'+signature+'.log'))
            if not (measurement/'report.json').exists():raise ValueError('Previous measurement attempt failed; inspect the saved log before selecting new evidence')
            report=json.loads((measurement/'report.json').read_text())
            accepted=report.get('accepted_view_ids',report.get('fused_view_ids',[]))
            if any(not isinstance(i,int) or i<0 or i>=len(selected) for i in accepted):
                raise ValueError('Measurement contains an invalid local photo index')
            source_ids=[r['id'] for r in selected]
            if report.get('input_view_ids',source_ids)!=source_ids:
                raise ValueError('Measurement photo order differs from the requested evidence')
            if len(accepted)<2:
                self.last_program_measurement=None
                return dict(status='needs_additional_registered_views',accepted=False,
                    depth_feedback_available=False,asset_modified=False,asset_version=self.latest.name,
                    source_view_ids=source_ids,accepted_source_view_ids=[source_ids[i] for i in accepted],
                    rejected_source_view_ids=[v for i,v in enumerate(source_ids) if i not in accepted],
                    measurement=str(measurement),required_registered_views=2,
                    instruction='Insufficient mutually registered views for an overall size fit or aligned error images. '
                        'The photo IDs above identify which poses failed; rejection does not mean the source RGB/depth is invalid. '
                        'Inspect those photographs and masks, choose additional views sharing visible structure with an accepted view, segment them, then retry. '
                        'Alternatively use inspect_capture_depth for same-camera metric point distances and keep the unverified dimensions explicit. '
                        'Do not rescale from one partial face or claim that this tool verified the model.')
            output=self.latest/('depth_dimensions_'+signature)
            if not output.exists():
                self.run([PYTHON,str(ROOT/'scripts/fit_program_depth.py'),'--mesh',str(self.latest/'candidate.ply'),
                    '--measurement',str(measurement),'--output',str(output)],self.latest/('depth_dimensions_'+signature+'.log'))
            if not (output/'fit.json').exists():
                raise ValueError('The saved fit attempt did not finish; inspect '+str(self.latest/('depth_dimensions_'+signature+'.log'))+' before choosing new evidence')
            result=json.loads((output/'fit.json').read_text())
            self.last_program_measurement=dict(signature=signature,measurement=measurement,source_view_ids=source_ids)
            result.update(asset_version=self.latest.name,source_view_ids=[r['id'] for r in selected],
                depth_feedback_available=bool(result.get('source_residuals',{}).get('views')),
                accepted_source_view_ids=[selected[i]['id'] for i in result['accepted_view_ids']],
                proposal_code=(output/'apply_depth_fit.py').read_text(),asset_modified=False,
                instruction='This is a source-depth dimension proposal, not a correctness score. Review the scale and registration limitations. If supported, pass proposal_code to edit_asset, then inspect and compare. Names and authored topology are preserved; missing holes or wrong profiles require program edits.')
            if result.get('source_residuals'):
                result['_images']=[image_data(output/'source_residuals'/v['image'],maximum=None) for v in result['source_residuals']['views']]
                result['instruction']+=' The paired images show CURRENT unscaled geometry from each estimated source camera and local depth error. First check camera alignment and masks; then use supported residual regions to change the relevant profile, thickness, opening or connection in your Blender program. A global scale suggestion cannot repair those local structures.'
            return result
        if name in ('build_parts','edit_asset'):
            if self.versions>=self.max_versions:raise ValueError('Asset version limit reached; inspect and report limitations')
            if name=='edit_asset' and self.latest is None:raise ValueError('Construct parts before editing')
            from policy.viga_adapter import validate_scene_code
            validate_scene_code(args['code']);previous=self.latest;out=self.root/f'asset_{self.versions:02d}'
            out.mkdir();self.versions+=1;code=out/('build_parts.py' if name=='build_parts' else 'edit.py');code.write_text(args['code'])
            command=[BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),
                '--','--directory',str(out),'--code',str(code)]
            if name=='build_parts':command+=['--author-parts','--empty-scene']
            else:command+=['--previous',str(previous)]
            self.run(command,out/'blender.log')
            if name=='edit_asset':
                construction=json.loads((previous/'construction.json').read_text())
                construction.update(latest_edit_sha256=hashlib.sha256(code.read_bytes()).hexdigest())
                (out/'construction.json').write_text(json.dumps(construction,indent=2))
                components=json.loads((out/'components.json').read_text())
                construction['authored_object_names']=[c['name'] for c in components]
                (out/'construction.json').write_text(json.dumps(construction,indent=2))
                (out/'partition.json').write_text(json.dumps(dict(parts=[dict(name=c['name'],description=c['name']) for c in components],GT_read=False),indent=2))
            source=self.root/'inputs.json';shutil.copy2(source,out/'source_inputs.json')
            report=dict(input_manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                mesh_origin='agent_program_from_photos',camera_extrinsics='unknown',
                input_preprocessing_verified=False,fused_view_ids=[],GT_read=False)
            (out/'report.json').write_text(json.dumps(report,indent=2))
            self.run([PYTHON,str(ROOT/'scripts/package_group_turntables.py'),'--partition',str(out),'--output',str(out/'component_review')],out/'component_review.log')
            self.run([PYTHON,str(ROOT/'scripts/inspect_program_asset.py'),'--asset',str(out)],out/'inspect.log')
            if previous is not None and self.last_review is not None:self.corrective_rounds+=1
            self.latest=out;self.inspected=None;self.last_review=None
            self.pending_candidate_comparison=[previous.name,out.name] if previous else None
            agent.latest_asset=out;agent.asset_rounds=self.versions
            for src,dst in [('candidate.ply','mesh.ply'),('mesh.obj','mesh.obj'),('scene.blend','scene.blend')]:shutil.copy2(out/src,self.output/dst)
            packet=json.loads((out/'component_review/manifest.json').read_text())
            return dict(**self.status(),mesh_origin='agent_program_from_photos',comparison_required=self.pending_candidate_comparison,
                reviewable_component_names=[p['name'] for p in packet['parts']],
                instruction='Inspect generated geometry and every named part against original photos and your depth measurements. No TSDF or inherited surface was supplied.')
        if name=='inspect_asset':
            if self.latest is None:raise ValueError('Call build_parts to construct geometry first')
            data=json.loads((self.latest/'inspection.json').read_text());self.inspected=hashlib.sha256((self.latest/'candidate.ply').read_bytes()).hexdigest()
            return dict(**data,**self.status(),available_asset_versions=self.available_assets(),
                editable_components=json.loads((self.latest/'components.json').read_text()),
                construction=json.loads((self.latest/'construction.json').read_text()),
                _images=[image_data(self.latest/p,maximum=None) for p in data['review_images']])
        if name=='compare_asset_versions':
            versions=[args['first'],args['second']];available={r['version'] for r in self.available_assets()}
            if len(set(versions))!=2 or not set(versions)<=available:raise ValueError('Choose two completed distinct versions')
            data=[json.loads((self.root/v/'inspection.json').read_text()) for v in versions]
            if self.pending_candidate_comparison and set(versions)==set(self.pending_candidate_comparison):self.pending_candidate_comparison=None
            try:depth_comparison=self.source_depth_comparison(versions)
            except Exception as error:
                depth_comparison=dict(available=False,reason=f'{type(error).__name__}: {error}',asset_modified=False,
                    instruction='The source-depth comparison did not complete; do not report it as passed. Previous candidates remain unchanged.')
            return dict(versions=[dict(version=v,extents_m=d['whole_mesh_extents_m']) for v,d in zip(versions,data)],
                pixel_alignment=False,automatic_winner=None,
                source_depth_comparison=depth_comparison,
                instruction='First and second images are the two named candidates, independently framed. Judge against the same original photographs and recorded metric measurements; no pixel-alignment score or automatic winner.',
                _images=[image_data(self.root/v/'program_overview.jpg',maximum=None) for v in versions]+
                    [image_data(Path(depth_comparison['fixed_pose_local_comparison']['report_path']).parent/r['image'],maximum=(1200,1200))
                     for r in (depth_comparison.get('fixed_pose_local_comparison') or {}).get('views',[])[:2]])
        return super().handle(name,args,agent)
