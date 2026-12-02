"""Run the official Procedura API pipeline on acquired RGB, independently of robot control.

The input montage and metric-coordinate brief are local adapters. No GT mesh,
simulator pose, depth, or generated reference image enters the official pipeline.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image, ImageDraw
from harness.authentication import authentication_mode, harness_config, cli_environment
from evaluation.procedura_assets import export_metric_mesh
from sensing.viga_observations import prepare_views

UPSTREAM = WORKSPACE/'code/upstream/Procedura'
PINNED_COMMIT = '2bbbbccb891a4c53a96de24750b7b366eebee574'
SOFTWARE = WORKSPACE / 'omnisugar/software'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--views', type=int, default=8)
    p.add_argument('--max-rounds', type=int, default=4)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--resume', action='store_true', help='Resume a failed/prepared official run after verifying frozen inputs, model and protocol')
    p.add_argument('--frozen-package',action='store_true',help='Explicit verified calibrated RGB package; keeps full resolution and known fixture calibration provenance')
    p.add_argument('--assembly-design', action='store_true',
        help='Explicit design ablation: invent manufacturing mates. Off for observed-asset reconstruction.')
    p.add_argument('--reference-input',choices=('native_rgb','masked_montage'),default='native_rgb',
        help='native_rgb also supplies the same masked crops and original RGB context used by VIGA; masked_montage is an occlusion-input ablation')
    a = p.parse_args()
    source, output = a.source.resolve(), a.output_dir.resolve()
    if (output/'metadata.json').exists() and not a.resume:
        raise ValueError('Output already contains a prepared or executed comparison; preserve its provenance')
    output.mkdir(parents=True, exist_ok=True)
    state_path = source/'status.json'
    if state_path.exists() and json.loads(state_path.read_text()).get('state') in ('queued','running','waiting_key','waiting_retry'):
        raise ValueError('Use a finished capture; an independent comparison freezes its observations')
    mode = authentication_mode()
    cfg = harness_config(mode, 'reconstruction')
    if a.resume:
        from evaluation.procedura_resume import verify_resume
        meta=verify_resume(output,source,cfg.model,cfg.reasoning_effort,
            a.max_rounds,a.frozen_package,a.reference_input,a.assembly_design,PINNED_COMMIT)
        reference=output/'reference.png'
        n=meta['view_count']
    else:
        if a.frozen_package:
            from evaluation.procedura_inputs import prepare_package
            calibration,package_brief,package_hashes=prepare_package(source,output)
        else:calibration = prepare_views(source, output, a.views)
        if any(v['has_measured_depth'] for v in calibration['views']):
            raise ValueError('This comparison requires RGB-only observations')
        n = len(calibration['views'])
        from evaluation.procedura_inputs import reference_montage
        sheet=reference_montage(calibration['views'],output/'inputs')
        reference = output/'reference.png'
        if not a.frozen_package:sheet.save(reference)
        # Strip file paths from the model brief; preserve the measured camera model.
        context = {k:v for k,v in calibration.items() if k != 'color_observations'}
        brief = (
            'Reconstruct ONE unknown physical object from the supplied calibrated RGB observation montage. '
            'Every tile shows the SAME object from a different acquired view, not an assembly of different objects. '
            'The input uses predicted foreground masks; white missing pixels and robot occlusion are not holes or white material. '
            'Do not model the grippers, table, cameras or background. Preserve the observed shape, proportions and colour. '
            'Use OpenSCAD MILLIMETRES: all calibration translations below are in METRES, so multiply by 1000. '
            'Keep the stated reconstruction frame and Z-up axes. Infer metric size from the calibrated views; '
            'Anchor your authored vertex positions to observed_initial_envelope.estimated_bounds_object_m and '
            'calibrated_initial_table_plane_object_z_m when supplied, converting them to millimetres. '
            'The reconstruction origin is the estimated object centre; placing the object bottom at Z=0 changes its calibrated position. '
            'do not normalize to a generic 100 mm size or invent hidden features. The object is rigid; no articulation is needed. '
            'Use smooth geometry for organic surfaces and sharp planar geometry only where supported by images. '
            + ('This explicitly requested assembly-design ablation may add manufacturing mates; identify them as inferred design rather than measured reconstruction.\n'
               if a.assembly_design else 'Named semantic parts do not imply manufactured joints: do not add pegs, sockets, bolt holes or mounting channels absent from the RGB evidence.\n')
            + json.dumps(context, ensure_ascii=False)
        )
        if a.frozen_package:brief=package_brief
        (output/'brief.txt').write_text(brief)
        (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
        if a.reference_input=='native_rgb':
            (output/'inputs/native_reference.json').write_text(json.dumps({
                'instruction':('Same frozen full-resolution RGB images for a single rigid fixture. Calibration refers to these individual images; montage is only an index. No reference CAD or true part list is supplied.' if a.frozen_package else 'Fixed acquired sensor evidence for the SAME rigid target. Calibration, image dimensions and intrinsics refer to the individual native crops in the task brief; the montage is only a thumbnail index. Raw camera images are context for occlusion, not calibrated crops. Do not reconstruct robot parts.'),
                'views':[{k:v[k] for k in ('id','image','raw_context')} for v in calibration['views']]},indent=2))
        source_hashes = package_hashes if a.frozen_package else {'observations.jsonl':hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest()}
        meta = {'framework':'Procedura','upstream_commit':PINNED_COMMIT,'model':cfg.model,
            'reasoning_effort':cfg.reasoning_effort,'source':str(source),'source_hashes':source_hashes,
            'sensor_mode':'rgb','view_count':n,'reference_input':a.reference_input,
            'input_adapter':'calibrated montage plus native masked crops and raw RGB context' if a.reference_input=='native_rgb' else 'masked montage only; occlusion-input ablation',
            'reference_canvas_pixels':list(sheet.size),'native_calibrated_tile_pixels':[[v['width'],v['height']] for v in calibration['views']],
            'upstream_reference_resize':'Official pipeline may resize the index montage to 1024 pixels; calibration refers to unchanged individual native crops attached by the adapter',
            'input_files_sha256':{str(path.relative_to(output)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((output/'inputs').iterdir()) if path.is_file()},
            'assembly_design':a.assembly_design,
            'scope':'Independent rigid-asset reconstruction; official incremental generation, visual refinement and paint; optional manufacturing-mate design; no motion stage',
            'robot_reexecuted':False,'gt_mesh_read_for_generation':False,'episode_status':'prepared'}
        (output/'metadata.json').write_text(json.dumps(meta,indent=2))
        if a.frozen_package:
            from evaluation.procedura_inputs import fixture_pose_provenance
            estimated=calibration.get('input_protocol',{}).get('estimated_relative_poses') is True
            meta.update(framework='Procedura-MV',frozen_package=True,known_static_fixture_calibration=not estimated,
                estimated_relative_poses=estimated,
                **fixture_pose_provenance(calibration),GT_geometry_used_for_generation=False,
                input_adapter=f'{n} RGB images plus '+('observation-estimated pose/scale brief' if estimated else 'calibrated metric brief')+'; montage index only',
                native_calibrated_tile_pixels=[[v['width'],v['height']] for v in calibration['views']],
                reference_canvas_pixels=list(Image.open(reference).size),
                upstream_reference_resize=f'Montage may be resized by upstream; {n} individually attached calibrated RGB images are unchanged',
                source_protocol='Explicit multiview adapter, not the paper native single-image benchmark')
            (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    meta.update(authentication=mode, API_key_used=mode == 'api-key')
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    if a.prepare_only:
        print(f'[procedura] prepared {n} RGB views; no API calls',flush=True)
        return 0
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=UPSTREAM,text=True).strip()
    if revision != PINNED_COMMIT:
        raise ValueError('Procedura revision differs from the reviewed version')
    if mode == 'api-key' and not cfg.api_key:
        raise ValueError('Missing API credential')
    env=cli_environment(mode) if mode == 'chatgpt' else os.environ.copy()
    env.update(HARNESS_AUTH_MODE=mode, AGENT_MODEL=cfg.model, AGENT_REASONING_EFFORT=cfg.reasoning_effort,
        AGENT_RECONSTRUCTION_MODEL=cfg.model, AGENT_RECONSTRUCTION_REASONING_EFFORT=cfg.reasoning_effort,
        PROCEDURA_MODEL=cfg.model,PROCEDURA_REASONING_EFFORT=cfg.reasoning_effort,
        PROCEDURA_BLENDER_PATH=str(SOFTWARE/'blender-4.5.3-linux-x64/blender'),
        OPENSCAD_PATH=str(ROOT/'scripts/openscad_local.sh'),QT_QPA_PLATFORM='offscreen')
    if mode == 'chatgpt':
        # Non-secret placeholder for upstream's bearer configuration. The local
        # fetch adapter intercepts the request; no credential is read or sent.
        env.update(OPENAI_API_KEY='codex-account-local-transport',
            OPENAI_BASE_URL='http://127.0.0.1/procedura-account',
            PROCEDURA_OPENAI_API_STYLE='account', PROCEDURA_ACCOUNT_PYTHON=sys.executable,
            PROCEDURA_ACCOUNT_OUTPUT=str(output))
    else:
        env.setdefault('AGENT_BUDGET_FILE',str(ROOT/'outputs/_control/api_budget.json'))
        env.update(OPENAI_API_KEY=cfg.api_key,OPENAI_BASE_URL=cfg.base_url or 'https://ai2robcowork.site/openai/v1',
            PROCEDURA_OPENAI_API_STYLE='responses',PROCEDURA_API_AUDIT=str(output/'procedura_api.jsonl'),
            PROCEDURA_BUDGET_PYTHON=sys.executable,PROCEDURA_BUDGET_OUTPUT=str(output))
    env.pop('PROCEDURA_SENSOR_CONTEXT',None)
    env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
    env.setdefault('PROCEDURA_LLM_DEADLINE_MS','1200000' if mode == 'chatgpt' else '600000')
    env.setdefault('PROCEDURA_LLM_TIMEOUT_MS','1200000' if mode == 'chatgpt' else '300000')
    env.setdefault('PROCEDURA_LLM_MAX_ATTEMPTS','2')
    if a.reference_input=='native_rgb':env['PROCEDURA_SENSOR_CONTEXT']=str(output/'inputs/native_reference.json')
    library=os.getenv('BLENDER_LIBRARY_PATH',str(SOFTWARE.parent/'envs/isaac/lib'))
    if library:env['LD_LIBRARY_PATH']=library+os.pathsep+env.get('LD_LIBRARY_PATH','')
    if os.getenv('PROCEDURA_CUDA_VISIBLE_DEVICES'):
        env['CUDA_VISIBLE_DEVICES']=os.environ['PROCEDURA_CUDA_VISIBLE_DEVICES']
    meta['renderer_cuda_visible_devices']=env.get('CUDA_VISIBLE_DEVICES','inherited_all')
    # Fail before paid generation when a local renderer cannot even start.
    check=subprocess.run([env['PROCEDURA_BLENDER_PATH'],'--background','--version'],env=env,capture_output=True,text=True,timeout=30)
    if check.returncode:
        content=check.stdout+check.stderr
        (output/'renderer_preflight.log').write_text(content.replace(cfg.api_key,'[REDACTED]') if cfg.api_key else content)
        raise RuntimeError('Procedura Blender startup failed; see renderer_preflight.log')
    adapter=ROOT/'scripts'/('procedura_account_preload.ts' if mode == 'chatgpt' else 'procedura_responses_preload.ts')
    from runtime.baseline_adaptation import adaptation_manifest
    meta['local_adaptation']=adaptation_manifest('procedura',ROOT)
    meta['transport_adapter']={'path':str(adapter),'sha256':hashlib.sha256(adapter.read_bytes()).hexdigest(),
        'protocol':('Saved Codex account decisions; upstream messages/tools/executor plus appended multiview sensor context; adapted task brief'
                    if mode == 'chatgpt' else 'Responses API; official chat wire conversion only; upstream source unchanged')}
    command=[str(SOFTWARE/'bun/bin/bun'),'run','--preload',str(adapter),'scripts/procedura.ts','-o',str(output),
        '--prompt-file',str(output/'brief.txt'),'--image',str(reference),
        '--agent-model',cfg.model,'--scad-model',cfg.model,'--paint-model',cfg.model,
        '--3d-feedback','--paint','--max-steps',str(a.max_rounds),'--no-local-staging']
    if a.assembly_design:command.append('--assembly')
    if a.resume:
        from evaluation.procedura_resume import snapshot_attempt,resume_refinement_checkpoint
        archived=snapshot_attempt(output)
        checkpoint=resume_refinement_checkpoint(output,archived,a.max_rounds,
            meta.get('refinement_resume',{}).get('completed_cycles',0))
        if checkpoint:
            meta['refinement_total_budget']=a.max_rounds
            meta['refinement_resume']=checkpoint
            command[command.index('--max-steps')+1]=str(checkpoint['remaining_cycles'])
        if (output/'plan.json').exists() and not (output/'draft.scad').exists():
            if a.assembly_design or list((output/'_parts').glob('*/after_gen.scad')):
                raise ValueError('Missing draft cannot be recovered safely for this state')
            # Upstream only writes its seed after the first generated part.
            # Restore that exact empty seed so its native resume reuses the plan.
            seed=subprocess.check_output([str(SOFTWARE/'bun/bin/bun'),'-e',
                "import {SEED_SCAD} from './src/pipeline/draft-incremental.ts'; process.stdout.write(SEED_SCAD);"],cwd=UPSTREAM,env=env)
            if not seed:raise ValueError('Missing official empty seed')
            (output/'draft.scad').write_bytes(seed)
            meta['resume_seed_recovery']={'upstream_commit':PINNED_COMMIT,
                'sha256':hashlib.sha256(seed).hexdigest(),'generated_parts':0,
                'reason':'Stopped after plan but before first part; restore official empty seed without another planning call'}
    meta.update(episode_status='running',command=command)
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    start=time.monotonic()
    # Avoid forwarding a provider error containing the credential into run.log.
    warnings = []
    paint_phase = 'not_reported'
    with subprocess.Popen(command,cwd=UPSTREAM,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as child:
        for line in child.stdout:
            safe_line = line.replace(cfg.api_key,'[REDACTED]') if cfg.api_key else line
            print(safe_line,end='',flush=True)
            if any(tag in safe_line for tag in ('WARN:','DEGRADED:','[paint] FAILED:','WITH WARNING','[floater]')):
                warnings.append(safe_line.strip())
            if 'phase 3 (paint):' in safe_line:
                paint_phase = 'failed' if 'FAILED' in safe_line else 'completed'
        code=child.wait()
    meta.update(elapsed_s=time.monotonic()-start,exit_code=code,
        episode_status='completed' if code == 0 and (output/'final.scad').exists() else 'failed',
        upstream_exit_meaning=('mesh_produced_phase_non_ok' if code==3 else 'ok' if code==0 else 'execution_failed_or_no_mesh'),
        paint_phase=paint_phase,upstream_warnings=warnings)
    if (output/'final.scad').exists():
        try:
            meta['geometry_conversion'] = export_metric_mesh(output, ROOT/'scripts/openscad_local.sh')
            meta['quality_status']='Requires offline geometric and visual evaluation; completion is not accuracy'
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
            meta.update(episode_status='failed',geometry_conversion_error=type(exc).__name__)
    # Upstream exit status does not include paint failure. Preserve it explicitly.
    if paint_phase != 'completed' or not (output/'final_painted.obj').exists():
        meta['episode_status']='failed'
        meta['appearance_status']='requested paint deliverable incomplete'
    else:
        meta['appearance_status']='degraded' if any('[paint]' in w for w in warnings) else 'generated'
    if meta['episode_status'] == 'completed' and (output/'failure.json').exists():
        (output/'failure.json').unlink()
    if meta['episode_status'] != 'completed':
        (output/'failure.json').write_text(json.dumps({'reason':'procedura_pipeline_failed','exit_code':code}))
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    return 0 if meta['episode_status']=='completed' else code or 3


if __name__=='__main__':
    raise SystemExit(main())
