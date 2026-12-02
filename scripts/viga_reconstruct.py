"""Run the pinned VIGA framework on saved calibrated observations."""
from _bootstrap import ROOT
import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
import trimesh
from sensing.viga_observations import prepare_views
from policy.viga_adapter import run_viga, PINNED_COMMIT,configure_appearance
from reconstruction import save_report
from runtime.credentials import astra_key
from policy.agent_gateway import AgentConfig


def make_comparison(output: Path, calibration: dict, images: list[str]):
    width=320*len(images);sheet=Image.new('RGB',(width,680),'white');draw=ImageDraw.Draw(sheet)
    for i,(view,path) in enumerate(zip(calibration['views'],images)):
        x=i*320
        draw.text((x+5,5),f"Observation {view['id']}",fill='black')
        target=Image.open(output/'inputs'/view['image']).convert('RGB');target.thumbnail((320,320))
        sheet.paste(target,(x,20))
        draw.text((x+5,345),f"{calibration.get('renderer_label','VIGA')} render {view['id']}",fill='black')
        render=Image.open(path).convert('RGB');render.thumbnail((320,320));sheet.paste(render,(x,360))
    sheet.save(output/'comparison.png')
    with imageio.get_writer(output/'iterations.mp4',fps=1,codec='libx264') as writer:
        directories=sorted([p for p in (output/'renders').iterdir() if p.is_dir() and p.name.isdigit()],key=lambda p:int(p.name))
        for directory in directories or [output/'renders']:
            frames=sorted(directory.glob('view_*.png'))
            if not frames:continue
            canvas=Image.new('RGB',(320*len(frames),344),'white')
            for i,frame in enumerate(frames):
                image=Image.open(frame).convert('RGB');image.thumbnail((320,320));canvas.paste(image,(i*320,24))
            ImageDraw.Draw(canvas).text((5,6),f'Blender execution {directory.name}',fill='black')
            writer.append_data(np.asarray(canvas))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--max-rounds',type=int,default=6)
    parser.add_argument('--views',type=int,default=8)
    parser.add_argument('--calibrated-inputs',action='store_true',help='Explicit frozen calibrated-image fixture; no robot-observation stream or CAD is supplied')
    parser.add_argument('--estimated-inputs',action='store_true',help='Shared RGB with observation-estimated relative poses and scale; no known extrinsics')
    parser.add_argument('--part-audit',action='store_true',help='Use an independent observed-feature inventory and mandatory per-feature gray review; one additional budgeted API request')
    parser.add_argument('--resume-measurements',action='store_true',help='Continue completed read-only measurements from this failed output, without repeating their API call')
    parser.add_argument('--resume-checkpoint',action='store_true',help='Resume a saved checkpoint whose next decision failed only on extra JSON fields; retain original total round limit')
    parser.add_argument('--resume-transport',action='store_true',help='Continue verified checkpoints after a connection failure before the next generator decision; preserve total rounds')
    parser.add_argument('--recover-rendered',action='store_true',help='Replay a saved initial construction after an adapter failure, then verify; no new generator call')
    parser.add_argument('--input-mode',choices=('segmented','raw_wrist','processed_wrist'),default='segmented')
    parser.add_argument('--prompt-reference-run',type=Path,help='Use the same base VIGA prompts as a paired frozen-input run')
    parser.add_argument('--seed-code',type=Path,help='Previous agent-generated checkpoint to repair using new RGB evidence')
    parser.add_argument('--wait-source',action='store_true',help='Wait for the named capture job to finish before loading its observations')
    args=parser.parse_args()
    if args.estimated_inputs and args.calibrated_inputs:parser.error('Choose estimated or known poses, never both')
    if args.estimated_inputs:args.calibrated_inputs=True  # Shared frozen-input loader; provenance checked below.
    source=args.source.resolve();output=args.output_dir.resolve()
    if args.wait_source:
        print('[capture] waiting for the source robot job to complete',flush=True)
        deadline=time.monotonic()+3600
        while True:
            status=json.loads((source/'status.json').read_text())
            if status['state']=='completed':break
            if status['state'] in ('failed','stopped','interrupted') or time.monotonic()>deadline:
                (output/'failure.json').write_text(json.dumps({'reason':'source_capture_not_completed'}))
                return 3
            time.sleep(2)
    if (source/'status.json').exists() and json.loads((source/'status.json').read_text()).get('state') in ('running','queued','waiting_key','waiting_retry'):
        raise ValueError('Freeze the source capture before an independent reconstruction comparison')
    if not args.calibrated_inputs and not (source/'observations.jsonl').exists():raise ValueError('Source has no saved observations')
    resume_memory=None;replay_code=None;resume_session=None;checkpoint_calibration=None;checkpoint_decision=None;rounds=args.max_rounds
    if args.resume_checkpoint or args.resume_transport:
        if args.resume_checkpoint and args.resume_transport:raise ValueError('Choose one recorded recovery cause')
        if not args.calibrated_inputs or args.resume_measurements or args.recover_rendered or args.seed_code or args.part_audit:raise ValueError('Checkpoint continuation requires an otherwise unchanged frozen fixture')
        from runtime.viga_checkpoint_resume import load_checkpoint
        checkpoint_calibration,resume_memory,resume_session,checkpoint_decision,rounds=load_checkpoint(output,source,args.max_rounds,transport_failure=args.resume_transport)
    if args.recover_rendered:
        if not args.calibrated_inputs or args.resume_measurements or args.seed_code:raise ValueError('Rendered recovery requires a frozen fixture initial construction')
        from runtime.interrupted_model import rendered_initial_code
        replay_code=rendered_initial_code(output,source/'inputs/cameras.json')
    if args.resume_measurements:
        if not args.calibrated_inputs:raise ValueError('Measurement continuation currently requires frozen calibrated inputs')
        from runtime.interrupted_model import measurement_only_memory
        resume_memory=measurement_only_memory(output,source/'inputs/cameras.json')
    elif not (args.resume_checkpoint or args.resume_transport) and replay_code is None and (output/'metadata.json').exists():raise ValueError('Output already contains a run; use explicit recovery')
    from harness.authentication import authentication_mode,harness_config
    auth_mode=authentication_mode()
    key=astra_key() if auth_mode=='api-key' else ''
    config=harness_config(auth_mode,'reconstruction')
    output.mkdir(parents=True,exist_ok=True)
    meta={'framework':'VIGA','upstream_commit':PINNED_COMMIT,'source':str(source),
          'model':config.model,'reasoning_effort':config.reasoning_effort,'episode_status':'running',
          'robot_reexecuted':False,'reconstruction':'generated_blender_code','api_used':auth_mode=='api-key',
          'authentication':auth_mode,'local_account_transport':auth_mode=='chatgpt'}
    from runtime.baseline_adaptation import adaptation_manifest
    meta['local_adaptation']=adaptation_manifest('viga',ROOT)
    try:
        if args.calibrated_inputs:
            import shutil
            if args.input_mode!='segmented' or args.seed_code:raise ValueError('Calibrated fixture bootstrap has no prior model or wrist-only protocol')
            calibration=json.loads((source/'inputs/cameras.json').read_text())
            protocol=calibration.get('input_protocol',{})
            pose_contract=(protocol.get('estimated_relative_poses') is True and protocol.get('known_camera_extrinsics_supplied') is False
                           if args.estimated_inputs else protocol.get('static_fixture_calibration') is True)
            if not isinstance(protocol,dict) or protocol.get('GT_mesh_input') is not False or not pose_contract:
                raise ValueError('Calibrated inputs require an explicit static fixture / no-CAD contract')
            if resume_memory is None and replay_code is None:shutil.copytree(source/'inputs',output/'inputs')
            meta['heldout_view_ids']=[v['id'] for v in calibration['views'][args.views:]]
            calibration['views']=calibration['views'][:args.views]
            if checkpoint_calibration is not None:
                if checkpoint_calibration['views']!=calibration['views']:raise ValueError('Continuation changed selected views')
                calibration=checkpoint_calibration
            meta['acquisition']='Unknown-extrinsic shared-photo diagnostic with estimated poses' if args.estimated_inputs else 'Calibrated static-image reconstruction diagnostic, not robot acquisition'
        elif args.input_mode in ('raw_wrist','processed_wrist'):
            if args.seed_code:raise ValueError('Raw-wrist ablation cannot reuse a model generated from other cameras')
            from sensing.raw_wrist_observations import prepare_raw_wrist_views,prepare_processed_wrist_views
            prepare=prepare_raw_wrist_views if args.input_mode=='raw_wrist' else prepare_processed_wrist_views
            calibration=prepare(source,output,args.views)
        else:
            calibration=prepare_views(source,output,args.views)
        # Processed/raw wrist protocols preserve their declared appearance
        # ablation; segmented online/static entry points share the new default.
        configure_appearance(calibration)
        if args.part_audit:calibration.update(observation_inventory=True,geometry_diagnostics=True)
        meta.update(appearance_mode=calibration['appearance_mode'],appearance_contract=calibration['appearance_contract'])
        if args.prompt_reference_run:
            calibration['base_prompts']={role:(args.prompt_reference_run/f'{role}_prompt.txt').read_text().split('\nInput-specific contract:',1)[0]
                for role in ('generator','verifier')}
            meta['prompt_reference_run']=str(args.prompt_reference_run.resolve())
        (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
        meta['input_protocol']=calibration['input_protocol'];meta['view_count']=len(calibration['views']);meta['input_mode']=args.input_mode
        meta.update(sensor_mode='rgb' if not any(v['has_measured_depth'] for v in calibration['views']) else 'rgbd',
            source_observations_sha256=hashlib.sha256((source/('inputs/cameras.json' if args.calibrated_inputs else 'observations.jsonl')).read_bytes()).hexdigest(),
            input_files_sha256={str(path.relative_to(output)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((output/'inputs').iterdir()) if path.is_file()},
            gt_mesh_read_for_generation=False)
        (output/'metadata.json').write_text(json.dumps(meta,indent=2))
        transport=None
        if checkpoint_decision is not None or args.resume_transport:
            from policy.account_tool_transport import CodexToolTransport
            transport=CodexToolTransport(output,reasoning_effort=config.reasoning_effort,replay_decision=checkpoint_decision,resume_calls=args.resume_transport)
            meta.update(checkpoint_continuation=True,original_max_rounds=args.max_rounds,remaining_rounds=rounds)
        result=asyncio.run(run_viga(output,calibration,key=key,
                         model=config.model,reasoning_effort=config.reasoning_effort,
                         endpoint=os.environ.get('GPT6_ASTRA_BASE_URL','https://ai2robcowork.site/openai/v1'),
                         rounds=rounds,seed_code=args.seed_code.read_text() if args.seed_code else None,
                         resume_memory=resume_memory,replay_code=replay_code,resume_session=resume_session,transport=transport,
                         online_context={'mode':'frozen_part_audit','round':0,'robot_reexecuted':False} if args.part_audit else None))
        make_comparison(output,calibration,result['latest_images'])
        # Ground-truth frame is available only after all generation has ended.
        evaluation_source=source
        if args.input_mode in ('raw_wrist','processed_wrist'):
            # All generation has finished. Convert the reference to the fixed
            # calibrated TABLE frame for evaluation; never align the prediction.
            import shutil
            from sensing.vision_geometry import transform
            original=json.loads((source/'evaluation/reference_frame.json').read_text())
            trajectory=[json.loads(line) for line in (source/'evaluation/object_trajectory.jsonl').read_text().splitlines()]
            first=calibration['views'][0]['capture_index'];actual=min(trajectory,key=lambda row:abs(row['step']-first))
            table_from_world=np.eye(4);table_from_world[:3,3]=-np.array(calibration['table_frame_origin_world_m'])
            reference_to_table=table_from_world@np.array(actual['T_world_object'])
            canonical_to_table=reference_to_table@np.linalg.inv(np.array(original['reference_to_reconstruction']))
            evaluation_source=output/'evaluation/reference_source';(evaluation_source/'evaluation').mkdir(parents=True)
            truth=trimesh.load(source/'gt_mesh.ply',force='mesh',process=False);truth.apply_transform(canonical_to_table);truth.export(evaluation_source/'gt_mesh.ply')
            shutil.copy2(source/'metadata.json',evaluation_source/'metadata.json')
            (evaluation_source/'evaluation/reference_frame.json').write_text(json.dumps({'reference_to_reconstruction':reference_to_table.tolist(),
                'scope':'Offline reference-to-fixed-table conversion; prediction is never fitted to GT.'},indent=2))
        if (evaluation_source/'evaluation/reference_frame.json').exists():
            import shutil
            (output/'evaluation').mkdir(parents=True,exist_ok=True)
            shutil.copy2(evaluation_source/'evaluation/reference_frame.json',output/'evaluation/reference_frame.json')
        mesh=trimesh.load(output/'mesh.ply',force='mesh',process=False)
        gt=evaluation_source/'gt_mesh.ply';gt=gt if gt.exists() else None
        metrics=save_report(mesh,output/'mesh.ply',gt,export_mesh=False)
        metrics['ground_truth_available']=gt is not None
        (output/'metrics.json').write_text(json.dumps(metrics,indent=2))
        meta.update(episode_status='completed',agent_calls=result['api_calls'],
                    verified_executions=len(result['verifications']),
                    accepted_execution=result['accepted_execution'],
                    checkpoint_selection=('last verified execution; no mask score or GT selection' if args.input_mode=='raw_wrist'
                                          else 'clean pregrasp RGB silhouette regression guard; no GT mesh used'),
                    completion_reason='agent_end' if result['ended'] else 'iteration_budget',
                    metrics=metrics,quality_status='requires_geometry_and_visual_review')
        # Numerical part fitting needs a complete replayable construction,
        # not just a rendered scene. Export the actually retained execution.
        if result['accepted_execution'] is not None:
            (output/'accepted.py').write_text((output/'scripts'/f"{result['accepted_execution']}.py").read_text())
        if args.seed_code:
            meta['seed_code']={'path':str(args.seed_code),'sha256':hashlib.sha256(args.seed_code.read_bytes()).hexdigest()}
            (output/'seed.py').write_text(args.seed_code.read_text())
        iteration_metrics=[]
        for directory in sorted((output/'renders').iterdir(),key=lambda p:int(p.name)):
            if not (directory/'mesh.ply').exists():continue
            candidate=trimesh.load(directory/'mesh.ply',force='mesh',process=False)
            iteration_metrics.append({'iteration':int(directory.name),**save_report(candidate,directory/'mesh.ply',gt,export_mesh=False)})
        (output/'iteration_metrics.json').write_text(json.dumps(iteration_metrics,indent=2))
        meta['source_hashes']={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (ROOT/'vendor/VIGA/agents').glob('*.py')}
        (output/'metadata.json').write_text(json.dumps(meta,indent=2))
        if (output/'failure.json').exists():(output/'failure.json').unlink()
        import subprocess,sys
        if gt is not None and (source/'metadata.json').exists():
            if args.input_mode in ('raw_wrist','processed_wrist'):
                from evaluate_canonical import evaluate
                evaluate(output,evaluation_source)
                subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_lpips.py'),'--runs',str(output)],check=True)
            else:subprocess.run([sys.executable,str(ROOT/'scripts/compare_viga.py'),'--run',str(output),'--reference',str(source)],check=True)
        print(f'[done] VIGA artifacts saved: {output}',flush=True)
        return 0
    except Exception as exc:
        import traceback
        locations=[{'file':str(Path(f.filename).relative_to(ROOT)),'line':f.lineno,'function':f.name}
            for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).is_relative_to(ROOT)]
        meta.update(episode_status='failed',error_type=type(exc).__name__)
        (output/'metadata.json').write_text(json.dumps(meta,indent=2))
        (output/'failure.json').write_text(json.dumps({'reason':'viga_failed','error_type':type(exc).__name__,'source_locations':locations}))
        print(f'[failed] VIGA: {type(exc).__name__}',flush=True)
        return 2


if __name__=='__main__':raise SystemExit(main())
