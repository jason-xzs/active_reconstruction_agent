"""Finish offline evaluation and viewable artifacts after a named robot job."""
from _bootstrap import ROOT
import argparse,json,os,subprocess,time
from pathlib import Path
import imageio.v2 as imageio
from evaluate_online import evaluate


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();run=args.run.resolve()
    if args.wait:
        while json.loads((run/'status.json').read_text())['state'] in ('queued','running','waiting_key'):time.sleep(2)
    from runtime.recordings import recover_interrupted_metadata
    recover_interrupted_metadata(run)
    meta=json.loads((run/'metadata.json').read_text())
    joined=json.loads((run/'robot_exit.json').read_text()) if (run/'robot_exit.json').exists() else {}
    if (json.loads((run/'status.json').read_text())['state'] not in ('completed','failed','stopped')
            and joined.get('process_wait_completed') is not True):
        raise ValueError('Finalization requires a terminal robot episode')
    if not (run/'metrics.json').exists():
        import trimesh
        from reconstruction import chamfer_and_fscore
        prediction=trimesh.load(run/'mesh.ply',force='mesh',process=False)
        reference=trimesh.load(run/'gt_mesh.ply',force='mesh',process=False)
        metrics={'mesh':'mesh.ply','vertices':len(prediction.vertices),'faces':len(prediction.faces),
                 **chamfer_and_fscore(prediction,reference)}
        (run/'metrics.json').write_text(json.dumps(metrics,indent=2))
    from runtime.recordings import ensure_rollout_video
    ensure_rollout_video(run)
    report=evaluate(run)
    blender=Path(os.environ.get('BLENDER_BIN','/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender'))
    reference=Path(meta['asset']['reference_mesh']) if meta.get('asset') else ROOT/'assets'/dict(cube='textured_cube.obj',doll='toy_doll.obj',teddy='scanned_teddy/teddy.obj')[meta['object']]
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    library=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    if library and Path(library).is_dir():env['LD_LIBRARY_PATH']=library+os.pathsep+env.get('LD_LIBRARY_PATH','')
    with (run/'comparison_render.log').open('w') as log:
        subprocess.run([str(blender),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(ROOT/'scripts/blender_asset_comparison.py'),'--','--run',str(run),
            '--reference',str(reference),'--scale',str(meta['object_scale'])],env=env,stdout=log,stderr=log,check=True)
    import sys
    subprocess.run([sys.executable,str(ROOT/'scripts/assemble_asset_comparison.py'),'--run',str(run)],check=True)
    from evaluate_asset_quality import quality
    quality(run)
    videos={}
    for name in ('rollout.mp4','closed_loop.mp4','model_progress.mp4','asset_comparison.mp4'):
        reader=imageio.get_reader(run/name);count=reader.count_frames();last=reader.get_data(count-1)
        videos[name]={'frames':count,'fps':reader.get_meta_data()['fps'],'last_frame_decoded':True,'resolution':list(last.shape[:2][::-1])};reader.close()
    (run/'video_validation.json').write_text(json.dumps(videos,indent=2))
    # Main files stay flat; per-view frames are reproducibility intermediates.
    events=[]
    for file in [run/'agent_api.jsonl',run/'perception_api.jsonl',*sorted((run/'models').glob('round_*/viga_api.jsonl')),
                 *sorted((run/'models').glob('round_*/part_repairs/request_*/perception_api.jsonl'))]:
        if file.exists():events.extend(json.loads(l) for l in file.read_text().splitlines() if l.strip())
    final=report['rounds'][-1]
    if (run/'metrics.json').exists():
        metrics=json.loads((run/'metrics.json').read_text())
        for key,value in final.items():
            if key.endswith('_distance_mm') or key in ('normal_consistency_unoriented','sampled_hausdorff_mm','sample_count_per_mesh','gt_negative_z_surface'):
                metrics[key]=value
        (run/'metrics.json').write_text(json.dumps(metrics,indent=2))
    summary={'episode_status':meta['episode_status'],'grasp_success':meta['grasp_success'],
        'online_rounds':len(report['rounds']),'model_complete':meta['model_complete'],
        'chamfer_mm':final['chamfer_mean_m']*1000,'fscore_at_2mm':final['fscore_at_2mm'],
        'fscore_at_5mm':final['fscore_at_5mm'],'camera':report['camera'],'api_calls':len(events),
        'surface_distance_mm':final['symmetric_distance_mm'],
        'normal_consistency_unoriented':final['normal_consistency_unoriented'],
        'observed_surface_fraction':final['observed_gt_surface_coverage']['observed_surface_fraction'],
        'negative_z_observed_fraction':final['observed_gt_surface_coverage']['negative_z_observed_fraction'],
        'dual_arm_safety':meta.get('dual_arm_safety'),
        'requested_models':sorted(set(e.get('model','') for e in events)),
        'reasoning_efforts':sorted(set(e.get('reasoning_effort','') for e in events))}
    summary['api_event_count']=len(events)
    summary['api_calls']=sum(e.get('status')!='budget_stopped' for e in events)
    summary['api_count_scope']='Logged logical requests excluding pre-send budget refusals; retries and exact paid attempts are in the shared API ledger.'
    (run/'result_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (run/'postprocess_failure.json').unlink(missing_ok=True)
    print('[finalized] '+json.dumps(summary),flush=True)


if __name__=='__main__':main()
