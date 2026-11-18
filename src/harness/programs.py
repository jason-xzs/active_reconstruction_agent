"""Run Codex-authored control programs through the existing primitive checks."""
import math
import sys
from copy import deepcopy
from policy.code_policy import CodePolicyAgent, SAFE_BUILTINS, validate_policy


def control_action(code, observation):
    validate_policy(code)
    # Reuse only numeric primitive validators, never the CaP LMP/API generator.
    primitives=CodePolicyAgent.__new__(CodePolicyAgent)
    primitives.observation=observation;primitives.pending=[];primitives.calls=0
    def observe_detail(target_id,azimuth_deg,elevation_deg,distance_m,reason):
        from harness.detail_views import detail_action
        targets=observation.get('detail_targets',{})
        if target_id not in targets:raise ValueError('Select an acquired detail pixel first')
        primitives.pending.append(detail_action(targets[target_id],observation,azimuth_deg,elevation_deg,distance_m,reason))
    namespace={**SAFE_BUILTINS,'__builtins__':SAFE_BUILTINS,'math':math,
        'get_observation':lambda:deepcopy(observation),'grasp_object':primitives.grasp_object,
        'observe_object':primitives.observe_object,'reorient_and_observe':primitives.reorient_and_observe,
        'observe_detail':observe_detail}
    if observation.get('phase')=='rgb_control':
        from harness.rgb_control import control_namespace, observation_packet
        namespace={**SAFE_BUILTINS,'__builtins__':SAFE_BUILTINS,'math':math,
                   'get_observation':lambda:observation_packet(observation),
                   **control_namespace(observation,primitives.pending)}
    steps=0
    def trace(frame,event,arg):
        nonlocal steps
        if frame.f_code.co_filename=='<codex-control>':
            steps+=1
            if steps>12000:raise ValueError('Control program exceeded instruction budget')
        return trace
    previous=sys.gettrace()
    try:
        sys.settrace(trace);exec(compile(code,'<codex-control>','exec'),namespace,namespace)
    finally:sys.settrace(previous)
    if len(primitives.pending)!=1:raise ValueError('Submit exactly one bounded physical primitive per control program')
    action=primitives.pending[0]
    if observation.get('phase')=='explore' and observation.get('estimated_object_pose') and not action.get('detail_target'):
        primitives.validate_observation_direction(action)
    return {**action,'policy_source':'codex_harness_control_program'}
