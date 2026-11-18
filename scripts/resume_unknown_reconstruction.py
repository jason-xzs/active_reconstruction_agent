"""Finish retained robot RGB-D evidence without repeating or faking manipulation."""
from _bootstrap import ROOT
import argparse,json,os,subprocess
from pathlib import Path
from harness.uncalibrated_workspace import PYTHON


def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',default='gpt-5.6-sol',choices=['gpt-5.6-sol','gpt-6-sol']);a=p.parse_args()
    source=a.episode.resolve();out=a.output.resolve()
    if not json.loads((source/'robot_exit.json').read_text())['process_wait_completed']:raise ValueError('Wait for source episode to end')
    if not json.loads((source/'evaluation/grasp_diagnostic.json').read_text())['grasp_lift_observed']:
        raise ValueError('Held acquisition must be independently verified before this continuation')
    out.mkdir(parents=True,exist_ok=False);inputs=source/'unknown_workspace/inputs.json'
    env=dict(os.environ,AGENT_MODEL=a.model,AGENT_REASONING_EFFORT='medium',AGENT_EPISODE_ROOT=str(out),
        HARNESS_MAX_REQUESTS='0',HARNESS_MAX_TOKENS='0',HARNESS_MAX_TURNS='2')
    def run(name,argv):
        with (out/(name+'.log')).open('w') as log:
            subprocess.run([PYTHON,*map(str,argv)],stdout=log,stderr=log,env=env,cwd=ROOT,check=True)
    run('build',[ROOT/'scripts/reconstruct_unknown_extrinsics.py','--inputs',inputs,'--output',out/'measured','--refine-measured-overlap'])
    run('registration',[ROOT/'scripts/repair_unknown_registration.py','--source',out/'measured','--output',out/'recovered'])
    measured=json.loads((out/'measured/report.json').read_text());recovered=json.loads((out/'recovered/report.json').read_text())
    seed=out/('recovered' if len(recovered['fused_view_ids'])>len(measured['fused_view_ids']) else 'measured')
    run('codex',[ROOT/'scripts/codex_fixed_reconstruct.py','--asset',seed,'--inputs',inputs,'--output',out/'codex','--source-episode',source])
    meta=json.loads((out/'codex/metadata.json').read_text())
    result=dict(source_episode=str(source),source_stop=json.loads((source/'metadata.json').read_text())['stop_reason'],
        source_physical_grasp_verified=True,continuation_model=a.model,asset_stage=meta['episode_status'],
        final_asset=str(out/'codex/mesh.ply'),single_uninterrupted_episode=False,
        full_asset_accepted=None,scope='Retained robot evidence, no new robot motion. Explicit mixed-model continuation, not a paired fixed-model baseline.')
    (out/'continuation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
