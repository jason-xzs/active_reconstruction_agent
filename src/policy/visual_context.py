"""Keep fixed RGB references and current renders, without resending older renders."""
import copy
import json


def acquired_inspection_context(memory, maximum_crops=4):
    """Recover recent measured-photo tool images before render-history pruning.

    Upstream puts tool images in the following user message, not the tool
    reply. These crops are fixed sensor evidence, not obsolete scene renders.
    Read the complete in-memory history so execution-cycle/sliding-window
    compaction cannot silently erase a photo that was just requested. Keep a
    bounded set of distinct crops; full records remain available to the tool.
    The returned content belongs in the CURRENT message alongside new renders,
    which also survives transport-level visual-history compaction.
    """
    if type(maximum_crops) is not int or maximum_crops < 1:
        raise ValueError('Expected a positive acquired-crop budget')
    packets=[];seen=set()
    for i in range(len(memory)-1, 0, -1):
        message=memory[i];previous=memory[i-1]
        if (message.get('role')!='user' or previous.get('role')!='tool'
                or previous.get('name')!='inspect_acquired_image'
                or not isinstance(message.get('content'),list)):
            continue
        parts=message['content']
        images=[p for p in parts if p.get('type')=='image_url']
        # The native-photo tool returns exactly one crop and its measured
        # coordinate/provenance report. Do not mislabel generic tool renders.
        if len(images)!=1:continue
        url=images[0]['image_url']['url']
        if url in seen:continue
        seen.add(url);packets.append(copy.deepcopy(parts))
        if len(packets)==maximum_crops:break
    if not packets:return []
    content=[{'type':'text','text':
        'RECENTLY INSPECTED ACQUIRED PHOTOGRAPHS. These are native-detail crops '
        'returned by inspect_acquired_image, retained separately from old renders. '
        'Their raw-frame coordinates, observation indices and depth samples follow. '
        'They remain observed evidence after an edit; they are not generated views '
        'or new physical acquisition. Up to the four most recent distinct crops '
        'are shown; older originals remain retrievable.'}]
    for packet in reversed(packets):content.extend(packet)
    return content


def appearance_pair_context(memory, current_scene_sha256, maximum_pairs=2):
    """Keep only local render pairs bound to the CURRENT accepted scene."""
    if not current_scene_sha256:return []
    packets=[];seen=set()
    for i in range(len(memory)-1,0,-1):
        message=memory[i];previous=memory[i-1]
        if (message.get('role')!='user' or previous.get('role')!='tool'
                or previous.get('name')!='inspect_appearance_pair'
                or not isinstance(message.get('content'),list)):continue
        parts=message['content'];report=None
        for part in parts:
            if part.get('type')!='text':continue
            try:value=json.loads(part.get('text',''))
            except (ValueError,TypeError):continue
            if isinstance(value,dict) and value.get('accepted_scene_sha256'):report=value
        if not report or report['accepted_scene_sha256']!=current_scene_sha256:continue
        images=[p for p in parts if p.get('type')=='image_url']
        if len(images)!=1:continue
        url=images[0]['image_url']['url']
        if url in seen:continue
        seen.add(url);packets.append(copy.deepcopy(parts))
        if len(packets)>=maximum_pairs:break
    if not packets:return []
    content=[{'type':'text','text':'CURRENT LOCAL APPEARANCE PAIRS: LEFT is acquired RGB; RIGHT is the current accepted asset at the identical estimated camera and native crop. These are inspection, not quality acceptance. Pairs from superseded scenes are excluded.'}]
    for packet in reversed(packets):content.extend(packet)
    return content


def archive_initial_checkpoint_context(messages):
    """Retire prior-run context only after a fresh execution review exists.

    The generator's first user message persists through every cycle. Imported
    feedback, seed code and seed mask diagnostics otherwise grow alongside the
    current scene and review. Keep original observations and task constraints;
    archive only superseded text in a copy of the outbound messages. Disk memory
    and the latest complete tool reply are never modified.
    """
    import hashlib
    first=next((i for i,m in enumerate(messages) if m.get('role')=='assistant'),len(messages))
    reviewed=False
    for message in messages[first:]:
        if message.get('role')!='tool':continue
        content=message.get('content',[])
        for part in content if isinstance(content,list) else [{'type':'text','text':content}]:
            if part.get('type')!='text':continue
            try:report=json.loads(part.get('text',''))
            except (ValueError,TypeError):continue
            if isinstance(report,dict) and isinstance(report.get('visible_part_checks'),list):reviewed=True
    if not reviewed:return messages

    def historical_feedback(report):
        if not isinstance(report,dict):return report
        # Retain all negative/unknown rows verbatim, including view citations.
        # Positive findings on an old mesh are not current acceptance evidence.
        checks={'visible_part_checks':('matches_visible_evidence',True),
            'appearance_checks':('matches_visible_evidence',True),
            'candidate_geometry_checks':('requires_repair',False),
            'grouping_checks':('status','supported'),
            'inventory_checks':('judgment','matches_visible_evidence')}
        summary={k:copy.deepcopy(v) for k,v in report.items() if k in (
            'visual_difference','missing_views','edit_suggestion','next_edit_domain',
            'completion_assessment','unresolved_parts','complete','artifact_ready',
            'visible_geometry_acceptable','visible_appearance_acceptable',
            'candidate_geometry_acceptable','feature_membership_checks','quality_gate',
            'appearance_gate','grouping_review','inventory_audit','evidence_binding',
            'verification_conflict','observation_review','completion_scope')}
        for key,(status,positive) in checks.items():
            if isinstance(report.get(key),list):
                summary[key]=[copy.deepcopy(row) for row in report[key]
                    if not isinstance(row,dict) or row.get(status)!=positive]
        if report.get('prior_rejection'):
            summary['prior_rejection']=historical_feedback(report['prior_rejection'])
        summary['history_scope']='Prior checkpoint only; current full review and CURRENT ACCEPTED ASSET supersede it. Negative/unknown evidence is retained, not certified as repaired. Full original feedback remains in generator_memory.json.'
        return summary

    result=[copy.deepcopy(m) for m in messages]
    for message in result[:first]:
        if not isinstance(message.get('content'),list):continue
        for part in message['content']:
            if part.get('type')!='text':continue
            text=part.get('text','')
            if text.startswith('Online cycle: '):
                try:context=json.loads(text[len('Online cycle: '):])
                except (ValueError,TypeError):continue
                if not isinstance(context,dict):continue
                for key in ('previous_model_feedback','last_completed_source_feedback'):
                    if key in context:context[key]=historical_feedback(context[key])
                part['text']='Online cycle: '+json.dumps(context,ensure_ascii=False,separators=(',',':'))
            elif text.startswith(('Previous agent-generated checkpoint from earlier observations',
                                  'Retained checkpoint fit to clean RGB masks: ')):
                part['text']=('Prior checkpoint text archived after fresh execution review; SHA256 '+
                    hashlib.sha256(text.encode()).hexdigest()+'. Original remains in generator_memory.json. '
                    'Use current accepted scene, latest full review and current numerical fit; do not replay old code.')
    return result


def compact_generator_text(messages):
    """Archive superseded render plumbing and summarize older verifier reports.

    Full history remains on disk. Fixed input, generated code, latest verifier
    report, latest render measurements, and current executable contract survive.
    Historical per-part shape findings and completion/evidence decisions remain.
    """
    # Independently copy each message: caller memory can reuse the same object
    # for a historical and current rendering entry.
    result=[copy.deepcopy(message) for message in messages];reviews=[];render_messages=[]
    for i,message in enumerate(result):
        if not isinstance(message.get('content'),list):continue
        for j,part in enumerate(message['content']):
            if part.get('type')!='text':continue
            value=part.get('text','')
            if ('Observed clean-view fit (no GT):' in value
                    and ('Next execution loads' in value or value.startswith('Edit rejected'))):
                render_messages.append((i,j))
            if message.get('role')=='tool':
                try:report=json.loads(value)
                except (ValueError,TypeError):continue
                if isinstance(report,dict) and 'visible_part_checks' in report:reviews.append((i,j,report))
    # prepare_chat_args appends a complete CURRENT ACCEPTED ASSET message.
    # Rejected renders carry the same large checkpoint/contract tail as
    # accepted renders. Keeping those tails exceeded the per-request bound.
    for i,j in render_messages:
        text=result[i]['content'][j]['text']
        fit=[line for line in text.splitlines() if line.startswith('Observed clean-view fit (no GT):')]
        rejection=[text.splitlines()[0]] if text.startswith('Edit rejected') else []
        result[i]['content'][j]['text']='Superseded render metadata omitted; use CURRENT ACCEPTED ASSET. Original metadata remains in generator_memory.json.\n'+'\n'.join(rejection+fit)
    retain=('visual_difference','missing_views','visible_part_checks','visible_geometry_acceptable',
        'complete','completion_assessment','next_view','quality_gate','unresolved_parts',
        'visible_appearance_acceptable','appearance_gate','inventory_audit','observation_review',
        'observation_review_required','evidence_binding','artifact_ready','completion_scope',
        'candidate_geometry_acceptable','candidate_geometry_checks','candidate_review_required',
        'candidate_unaudited_view_tags','grouping_checks','grouping_review','feature_membership_checks')
    for i,j,report in reviews[:-1]:
        summary={k:report[k] for k in retain if k in report}
        # Current review contains the full checklist. Historical positives are
        # not sticky proof; retain explicit failures/unknowns and their evidence.
        if isinstance(summary.get('visible_part_checks'),list):
            summary['visible_part_checks']=[r for r in summary['visible_part_checks'] if r.get('matches_visible_evidence') is not True]
        if isinstance(summary.get('candidate_geometry_checks'),list):
            summary['candidate_geometry_checks']=[r for r in summary['candidate_geometry_checks'] if r.get('requires_repair') is not False]
        if isinstance(summary.get('grouping_checks'),list):
            summary['grouping_checks']=[r for r in summary['grouping_checks'] if r.get('status')!='supported']
        summary['history_scope']='Older review summary: latest review retains full inventory, appearance and edit detail; full historical report remains in generator_memory.json.'
        result[i]['content'][j]['text']=json.dumps(summary,ensure_ascii=False,separators=(',',':'))
    return result


def archive_completed_cycles(messages):
    """Keep the latest execution intact and summarize older completed cycles.

    Incremental programs load the complete accepted Blender state. Replaying
    every old program/report is redundant and eventually exceeds request limits.
    Preserve every named negative/unknown finding (latest per region), rejected
    execution reasons, and code hashes. Original memory on disk is untouched.
    """
    import hashlib
    starts=[i for i,m in enumerate(messages) if m.get('role')=='assistant' and
        any(c.get('function',{}).get('name')=='execute_and_evaluate' for c in m.get('tool_calls',[]))]
    if len(starts)<2:return messages
    first=next((i for i,m in enumerate(messages) if m.get('role')=='assistant'),len(messages))
    cut=starts[-1];old=messages[first:cut];findings={};rejections=[];programs=[]
    for m in old:
        for call in m.get('tool_calls',[]):
            f=call.get('function',{})
            programs.append(dict(tool=f.get('name'),arguments_sha256=hashlib.sha256(f.get('arguments','').encode()).hexdigest()))
        content=m.get('content',[])
        for part in content if isinstance(content,list) else [{'type':'text','text':content}]:
            if part.get('type')!='text':continue
            text=part.get('text','')
            if text.startswith('Edit rejected'):rejections.append(text.splitlines()[0])
            try:report=json.loads(text)
            except (ValueError,TypeError):continue
            if not isinstance(report,dict):continue
            for field,key,okay in [('visible_part_checks','part','matches_visible_evidence'),
                ('candidate_geometry_checks','region','requires_repair'),('grouping_checks','object_name','status')]:
                for row in report.get(field,[]):
                    negative=(row.get(okay) is not True if okay=='matches_visible_evidence' else
                        row.get(okay) is not False if okay=='requires_repair' else row.get(okay)!='supported')
                    if negative:
                        findings[field+':'+str(row.get(key))]={k:v for k,v in row.items() if k in (
                            key,okay,'view_ids','view_tags','current_shape','issue','boundary_evidence','suggested_grouping_edit')}
    summary={'archived_tool_calls':programs,'historical_negative_or_unknown_findings':findings,
        'rejected_execution_reasons':list(dict.fromkeys(rejections)),
        'scope':'Historical findings on older checkpoints, not fresh verdicts on the current mesh. Original complete programs/reports remain in generator_memory.json. Load only CURRENT ACCEPTED ASSET and apply a new incremental edit. Latest execution and verifier report below are intact; do not claim old failures fixed without current evidence.'}
    return messages[:first]+[{'role':'user','content':[{'type':'text','text':json.dumps(summary,ensure_ascii=False,separators=(',',':'))}]}]+messages[cut:]


def checkpoint_for_model(state):
    """Losslessly group repeated named-object metadata in model text only.

    Spoked assemblies contain many objects with identical material/UV lists
    or identical edit restrictions. Preserve every name and metadata value;
    the full local checkpoint and Blender scene remain unchanged.
    """
    import json
    result=copy.deepcopy(state)
    for field in ('objects','surface_partition_objects'):
        rows=result.get(field)
        if not isinstance(rows,list) or any(not isinstance(r,dict) or 'name' not in r for r in rows):continue
        grouped={}
        for row in rows:
            body={k:v for k,v in row.items() if k!='name'}
            key=json.dumps(body,sort_keys=True,separators=(',',':'))
            grouped.setdefault(key,{'names':[],**body})['names'].append(row['name'])
        result.pop(field)
        result[field+'_grouped']=list(grouped.values())
    result['grouping_scope']='Each names entry denotes separate editable objects with identical metadata; no geometry or semantic parts were merged.'
    return result


def calibration_for_model(calibration):
    """Keep metric camera/evidence fields; leave repeated FK and file plumbing local.

    This changes only the model prompt, never renderer, registration or collision
    inputs. Do not truncate intrinsic/extrinsic matrices or edit contracts.
    """
    result={k:copy.deepcopy(v) for k,v in calibration.items()
        if k not in ('color_observations','measured_completion_observations','base_prompts') and not k.startswith('_')}
    fields=('id','phase','source_camera','capture_index','width','height','intrinsics',
        'camera_position_object','camera_rotation_ros_to_object','object_rotation_to_world',
        'has_measured_depth','object_pose_source','registration_valid','tracking_confidence',
        'measured_rgbd_surface_samples','pixel_center_convention','robot_state_step','robot_action_phase','gripper_closed')
    result['views']=[{k:copy.deepcopy(v[k]) for k in fields if k in v} for v in calibration['views']]
    result['local_evidence_scope']='Full robot FK, masks and original image paths remain in local calibration for visibility and execution checks. Raw RGB context is supplied as images; no missing surface is certified by this compact summary.'
    return result


def current_render_panels(views, rendered_images):
    """One image per view with current color AND shape, preserving pixel scale.

    Upstream sends one image per tool-result text item. A paired panel avoids
    doubling its image count and keeps the latest gray render in that memory.
    Source renders and calibration remain unchanged.
    """
    from pathlib import Path
    from PIL import Image, ImageDraw
    if len(views)!=len(rendered_images):raise ValueError('Current render/view count mismatch')
    panels=[]
    for view, filename in zip(views,rendered_images):
        source=Path(filename);gray=source.parent/'geometry'/source.name
        with Image.open(source) as color,Image.open(gray) as shape:
            if color.size!=shape.size:raise ValueError('Color/geometry render sizes differ')
            width,height=color.size
            canvas=Image.new('RGB',(2*width,height+24),'white')
            # Render PNGs have transparent backgrounds. Dropping alpha reveals
            # their stored black RGB and changes the visual comparison context.
            color=color.convert('RGBA');shape=shape.convert('RGBA')
            canvas.paste(color,(0,24),color.getchannel('A'))
            canvas.paste(shape,(width,24),shape.getchannel('A'))
        draw=ImageDraw.Draw(canvas)
        draw.text((6,5),f"view {view['id']} / current appearance",fill='black')
        draw.text((width+6,5),f"view {view['id']} / current geometry",fill='black')
        destination=source.with_name('paired_'+source.name);canvas.save(destination)
        panels.append(str(destination))
    return panels


def geometry_membership_panel(geometry, membership, destination, view_id):
    """Preserve native pixels while sharing one API image for two diagnostics.

    Eight separate membership images exhausted the 48-image request bound
    before a verifier could use inspect_view. No observed image is discarded.
    """
    from pathlib import Path
    from PIL import Image,ImageDraw
    with Image.open(geometry) as left,Image.open(membership) as right:
        if left.size!=right.size:raise ValueError('Geometry/membership cameras differ in image size')
        width,height=left.size
        panel=Image.new('RGB',(width*2,height+24),'white')
        for i,im in enumerate((left,right)):
            im=im.convert('RGBA');panel.paste(im,(i*width,24),im.getchannel('A'))
    draw=ImageDraw.Draw(panel)
    draw.text((5,5),f'view {view_id}: GEOMETRY ONLY',fill='black')
    draw.text((width+5,5),f'view {view_id}: COMPONENT MEMBERSHIP',fill='black')
    destination=Path(destination);panel.save(destination)
    return destination


def model_context_image(output,view,calibration):
    """Send unmasked target context at the same calibrated crop as target RGB.

    Keep the complete raw image on disk. Full-frame robot/background pixels
    otherwise dominate vision tokens while the target occupies a small patch.
    """
    from pathlib import Path
    import hashlib,json
    from PIL import Image
    from policy.independent_geometry_review import raw_context_crop
    output=Path(output);source=output/'inputs'/view['raw_context']
    box=raw_context_crop(view,calibration)
    if box is None:return source
    target=output/'inputs'/f"context_model_{view['id']}.png"
    with Image.open(source) as image:
        canvas=Image.new('RGB',(box[2]-box[0],box[3]-box[1]),'white')
        canvas.paste(image.convert('RGB'),(-box[0],-box[1]))
        canvas.resize((view['width'],view['height']),Image.Resampling.LANCZOS).save(target)
    manifest=output/'inputs/context_crops.json'
    rows=json.loads(manifest.read_text()) if manifest.exists() else {}
    rows[str(view['id'])]={'source':view['raw_context'],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'crop_box':box,'resolution':[view['width'],view['height']],
        'sent_image':target.name,'sent_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'scope':'Unmasked acquired RGB at the calibrated target crop, with white padding outside the source frame; no generated object content, reference asset, or new observation.'}
    manifest.write_text(json.dumps(rows,indent=2))
    return target


def robot_observation_images(current,reference_records,phase=None,allowed_cameras=None):
    """Current camera triplet plus one latest clean reference per camera.

    Dense acquisition history belongs to reconstruction. Re-sending every
    historical RGB to each short motion program causes growing request cost.
    Original files, calibration and reconstruction records remain untouched.
    """
    from pathlib import Path
    # No contact yet: the current triplet already shows the unobstructed target.
    # Keep older clean RGB for grasp/inspection/held motion, when the hand can
    # conceal the object. Do not use image similarity to discard changed views.
    if current and phase in ('bootstrap','park_observer'):
        return [Path(p) for p in current]
    latest={}
    for record in reference_records:
        if allowed_cameras is not None and record.get('camera') not in allowed_cameras:
            continue
        if record.get('phase')=='pregrasp' and record.get('camera') in ('top','wrist_left','wrist_right'):
            latest[record['camera']]=Path(record['rgb'])
    result=[Path(p) for p in current]
    for camera in ('top','wrist_left','wrist_right'):
        if camera in latest and latest[camera] not in result:result.append(latest[camera])
    return result


def compact_visual_history(messages):
    result=copy.deepcopy(messages)
    multimodal=[i for i,m in enumerate(result) if isinstance(m.get('content'),list)
                and any(x.get('type')=='image_url' for x in m['content'])]
    keep=set(multimodal[:1]+multimodal[-1:]);removed=0
    for i in multimodal:
        if i in keep or result[i]['role']=='system':continue
        content=[]
        for part in result[i]['content']:
            if part.get('type')=='image_url':removed+=1
            else:content.append(part)
        content.append({'type':'text','text':'Historical render images omitted from this request; use fixed RGB references and the latest render. Historical numerical feedback is retained.'})
        result[i]['content']=content
    # A fixture may use the exact same RGB for both target and raw context.
    # Preserve all labels and all distinct crops; sending identical bytes twice
    # adds image tokens without another observation. Deduplicate within each
    # message only, so the latest rendered evidence remains explicitly current.
    for message in result:
        if not isinstance(message.get('content'),list):continue
        seen=set();content=[]
        for part in message['content']:
            if part.get('type')=='image_url':
                url=part['image_url']['url']
                if url in seen:
                    removed+=1
                    content.append({'type':'text','text':'Identical RGB already shown in this message; reuse that image.'})
                    continue
                seen.add(url)
            content.append(part)
        message['content']=content
    return result,removed
