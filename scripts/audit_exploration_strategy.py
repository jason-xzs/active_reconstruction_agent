"""Replay old/new checked planning at one frozen measured endpoint; no API/GT.

This compares proposed actions, not their unexecuted reconstruction quality.
The old planner comes from the episode's actual frozen source archive.
"""
from _bootstrap import ROOT
import argparse,hashlib,json,os,tempfile,time,types,zipfile
from pathlib import Path
import numpy as np


def load_prior(archive):
    modules={}
    with zipfile.ZipFile(archive) as z:
        for name in ('view_ranking','view_evidence','reachable_views'):
            module=types.ModuleType('_prior_'+name)
            exec(compile(z.read('src/motion/'+name+'.py'),str(archive)+'/'+name,'exec'),module.__dict__)
            modules[name]=module
    planner=modules['reachable_views']
    for name in ('novelty','information_score','diverse','useful_surface_view','repair_priority','turn_proposals'):
        setattr(planner,name,getattr(modules['view_ranking'],name))
    planner.ModelViewEvidence=modules['view_evidence'].ModelViewEvidence
    return planner.reachable_views


def choose(plan,state,visual):
    from policy.code_policy import CodePolicyAgent
    from policy.agent_gateway import AgentConfig
    with tempfile.TemporaryDirectory(prefix='pami_policy_audit_') as folder:
        agent=CodePolicyAgent(Path(folder),AgentConfig(api_key='offline-audit-no-key'))
        observation=dict(state,phase='explore',focus_xyz=visual['surface_center_xyz'],
            estimated_object_pose=visual['estimated_object_pose'],left_reorientation_available=True,
            model_guided_reachable_views=plan,geometric_reorientation_hints=plan['reorientation'],
            reconstruction_feedback={'next_view':{'target_region':plan['repair_target_region']}})
        action=agent.act(observation,[])
        assert agent.calls==0,'Offline policy replay must not call an API'
    options=plan['feasible_requests']+plan['reorientation']['options']
    def match(row):
        keys=['azimuth_deg','elevation_deg','distance_m']
        if action['tool']=='reorient_and_observe':keys+=['holding_tilt_deg','holding_yaw_deg']
        elif 'holding_tilt_deg' in row:return False
        return all(np.isclose(action[k],row.get(k,np.nan)) for k in keys)
    matches=[r for r in options if match(r)]
    if not matches:raise ValueError('Selected action is absent from checked candidates')
    return {'action':action,'checked_candidate':matches[0]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=('both','after'),default='both',help='after retains a previously verified frozen-source baseline')
    a=p.parse_args();source=a.run.resolve();out=a.output.resolve()
    if json.loads((source/'status.json').read_text())['state']!='completed':raise ValueError('Freeze episode first')
    os.environ.update(AGENT_OFFLINE_ONLY='1',RGBD_NUMERIC_ONLY='1',AGENT_REUSE_EXPLORATION_POLICY='1',
                      AGENT_EXPLORATION_PROGRAM=str(ROOT/'prompts/robot_exploration.py'))
    visual=[json.loads(s) for s in (source/'perception.jsonl').read_text().splitlines()][-1]
    state=next(json.loads(s) for s in (source/'safety.jsonl').read_text().splitlines() if json.loads(s)['step']==visual['step'])
    state=dict(state,phase='explore',repair_target_region='any')
    records=[json.loads(s) for s in (source/'observations.jsonl').read_text().splitlines()]
    if max(r['step'] for r in records)>state['step']:raise ValueError('Endpoint would read future observations')
    out.mkdir(parents=True,exist_ok=True)
    from motion.reachable_views import reachable_views
    report={'source':str(source),'step':state['step'],'API_calls':0,'GT_read':False,'robot_executed':False,
        'scope':'Same frozen measured endpoint and accepted mesh. Actual old source versus current source, equal bounded IK/path search. Proposed future views are not acquired evidence or reconstruction gains.',
        'source_sha256':{n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ('source_snapshot.zip','mesh.ply','observations.jsonl','perception.jsonl','safety.jsonl')},
        'current_code_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('src/motion/reachable_views.py','src/motion/view_ranking.py','src/motion/view_evidence.py','prompts/robot_exploration.py')},'cases':{}}
    if a.case=='after':
        previous=json.loads((out/'planner_comparison.json').read_text())
        if previous['source_sha256']!=report['source_sha256']:raise ValueError('Baseline belongs to different frozen inputs')
        report['cases']['before']=previous['cases']['before']
    planners=[('after',reachable_views)] if a.case=='after' else [('before',load_prior(source/'source_snapshot.zip')),('after',reachable_views)]
    for name,planner in planners:
        start=time.monotonic();plan=planner(source,state,visual)
        (out/(name+'_plan.json')).write_text(json.dumps(plan,indent=2))
        selected=choose(plan,state,visual)
        report['cases'][name]={'elapsed_s':time.monotonic()-start,'stereo_overlap_ranking_enabled':plan['stereo_overlap_ranking_enabled'],
            'camera_candidates_checked':plan['kinematic_candidates_checked'],'turn_camera_candidates_checked':plan['reorientation']['camera_candidates_checked'],**selected}
        (out/'planner_comparison.json').write_text(json.dumps(report,indent=2))
        print(json.dumps({'case':name,'elapsed_s':report['cases'][name]['elapsed_s'],'action':selected['action'],
            'view_evidence':selected['checked_candidate']['view_evidence']}),flush=True)


if __name__=='__main__':main()
