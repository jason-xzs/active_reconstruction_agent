"""Compare repair targets at exactly the same recorded state, without API/motion.

Uses the final registered sensor pose and generated mesh of an ended task.
Candidate availability is not a successful capture or complete reconstruction.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import time
from motion.reachable_views import reachable_views


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();source=args.run.resolve()
    if not (source/'robot_exit.json').exists():parser.error('Source robot must have ended')
    state=json.loads((source/'safety.jsonl').read_text().splitlines()[-1])
    visual=json.loads((source/'perception.jsonl').read_text().splitlines()[-1])
    if state['step']!=visual['step'] or visual.get('registration_valid') is not True:
        parser.error('Final measured pose and robot state must be registered at the same step')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    inputs={'robot_state':state,'visual_state':visual,
            'generated_mesh_sha256':hashlib.sha256((source/'mesh.ply').read_bytes()).hexdigest(),
            'observations_sha256':hashlib.sha256((source/'observations.jsonl').read_bytes()).hexdigest()}
    (out/'measured_input.json').write_text(json.dumps(inputs,indent=2))
    results=[]
    for target in ('any','initial_minus_z'):
        started=time.monotonic()
        plan=reachable_views(source,state={**state,'repair_target_region':target},visual=visual)
        (out/(target+'.json')).write_text(json.dumps(plan,indent=2))
        turns=(plan or {}).get('reorientation',{})
        result={'target_region':target,'seconds':time.monotonic()-started,
                'camera_candidates':len((plan or {}).get('feasible_requests',[])),
                'turn_candidates':len(turns.get('options',[])),
                'initial_hidden_face_candidates':len(turns.get('initial_hidden_face_options',[]))}
        results.append(result);print(json.dumps(result),flush=True)
    report={'source':str(source),'physics_step':state['step'],'API_calls':0,
            'robot_reexecuted':False,'GT_geometry_used':False,'same_measured_input':True,
            'scope':'Bounded geometric search on recorded evidence; no actual recovery, capture, or coverage improvement established.',
            'results':results,
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (ROOT/'src/motion').glob('*.py')}}
    (out/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
