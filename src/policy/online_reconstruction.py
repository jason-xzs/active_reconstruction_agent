"""Synchronously update the model while Isaac is paused at a measured view."""
from __future__ import annotations
import json,os,shutil,subprocess,time
from pathlib import Path
from runtime.response_protocol import persistent_service_wait
from runtime.observation_roles import reconstruction_records

ROOT=Path(__file__).resolve().parents[2]
VIGA_PYTHON=Path(os.environ.get('VIGA_PYTHON','/share/personal/xiangzishang/omnisugar/envs/viga/bin/python'))


def pending_measurements(modeled,retained,acquired):
    """Count gain against the last fused evidence, not against unfused frames.

    Formal capture may share a timestamp with a tracking keyframe. Prefer the
    formal record and do not double-weight that sensor measurement.
    """
    key=lambda r:(r['step'],r['camera'])
    used={key(r) for r in modeled}
    pending={key(r):r for r in reconstruction_records(retained+acquired) if key(r) not in used}
    return list(pending.values())


class OnlineReconstructor:
    def __init__(self, output, *, max_rounds=None, replan=None):
        if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 1):
            raise ValueError('Model round budget must be a positive integer')
        self.output=Path(output);self.round=0;self.feedback=None;self.last_code=None
        self.history=[];self.modeled_records=[]
        self.max_rounds=max_rounds
        self.replan=replan
        self.replanned_evidence=set()
        self.same_evidence_edits={}

    def update_for_action(self, records, simulation_step, object_name, *, same_evidence_edit_budget=1):
        """Honor edit/observe/finish before authorizing another physical view.

        A spent local edit budget stops unless an explicit high-level model
        reassessment authorizes diagnostic acquisition. One reassessment per
        evidence set; no automatic observation fallback or quality promotion.
        This is not a validated C2 gain prediction.
        """
        from policy.online_generation import next_evidence_action
        records=reconstruction_records(records)
        if type(same_evidence_edit_budget) is not int or same_evidence_edit_budget<0:
            raise ValueError('Invalid same-evidence edit budget')
        key=tuple(sorted({(r['step'],r.get('camera','')) for r in records}))
        modeled_key=tuple(sorted({(r['step'],r.get('camera','')) for r in self.modeled_records}))
        # Returning after a failed acquisition must not reset the same-photo
        # edit allowance or pay for another identical initial review.
        feedback=(self.feedback if self.feedback is not None and key==modeled_key
                  else self.update(records,simulation_step,object_name))
        edits=self.same_evidence_edits.get(key,0)
        while True:
            action=next_evidence_action(feedback,edits,same_evidence_edit_budget)
            if (action=='stop' and self.replan is not None and key not in self.replanned_evidence
                    and feedback.get('completion_assessment',{}).get('next_action')=='edit'
                    and not any(feedback.get(k) for k in ('observation_review_required','candidate_review_required','grouping_review_required'))
                    and (self.max_rounds is None or self.round<self.max_rounds)):
                self.replanned_evidence.add(key)
                decision=self.replan(feedback,dict(simulation_step=simulation_step,
                    model_round=self.round,same_evidence_edits=edits,
                    remaining_model_rounds=None if self.max_rounds is None else self.max_rounds-self.round))
                if (not isinstance(decision,dict) or decision.get('action') not in ('stop','acquire')
                        or not isinstance(decision.get('reason'),str) or not decision['reason'].strip()):
                    raise RuntimeError('High-level evidence reassessment returned an invalid decision')
                with (self.output/'evidence_replanning.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(simulation_step=simulation_step,model_round=self.round,
                        record_keys=key,decision=decision,original_review_action='edit',
                        scope='High-level reassessment, not actual acquisition or accepted repair.'))+'\n')
                if decision['action']=='acquire':
                    feedback=dict(feedback,requires_new_observation=True,high_level_replan=decision)
                    self.feedback=feedback;action='acquire'
            with (self.output/'evidence_decisions.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(simulation_step=simulation_step,model_round=self.round,
                    action=action,same_evidence_edits=edits,
                    supplied_record_keys=[(r['step'],r['camera']) for r in records],
                    reviewed_next_action=feedback.get('completion_assessment',{}).get('next_action')))+'\n')
            if action!='edit':return feedback,action
            feedback=self.update(records,simulation_step,object_name)
            edits+=1
            self.same_evidence_edits[key]=edits

    def update(self, records, simulation_step, object_name):
        if self.max_rounds is not None and self.round >= self.max_rounds:
            raise RuntimeError('model_round_budget_exhausted_before_review_finished')
        records=reconstruction_records(records)
        records=list({(r['step'],r.get('camera')):r for r in records}.values())
        # Atomically publish only observations already acquired, never future frames.
        temporary=self.output/'observations.tmp'
        temporary.write_text(''.join(json.dumps(r)+'\n' for r in records))
        temporary.replace(self.output/'observations.jsonl')
        destination=self.output/'models'/f'round_{self.round:02d}'
        command=[str(VIGA_PYTHON),str(ROOT/'scripts/online_model_step.py'),
                 '--source',str(self.output),'--output',str(destination),
                 '--round',str(self.round),'--object',object_name]
        if self.last_code:command.extend(['--seed-code',str(self.last_code)])
        started=time.monotonic()
        print(f'[online] model round={self.round} step={simulation_step} observed_images={len(records)}; physics paused',flush=True)
        with (self.output/'model.log').open('ab',buffering=0) as log:
            result=subprocess.run(command,stdout=log,stderr=log,timeout=None if persistent_service_wait() else 1800)
        if result.returncode:
            raise RuntimeError('Online modeling stopped; inspect sanitized model.log')
        self.feedback=json.loads((destination/'feedback.json').read_text())
        self.last_code=destination/'accepted.py'
        for name in ('mesh.obj','mesh.mtl','mesh.ply','mesh.glb','texture.png','texture_report.json','scene.blend','checkpoint_state.json','measurement_points.npz','measurement_evidence.json'):
            if (destination/name).exists():shutil.copy2(destination/name,self.output/name)
        shutil.copy2(destination/'comparison.png',self.output/'model_comparison.png')
        self.history.append({'round':self.round,'simulation_step':simulation_step,
                             'observed_images':len(records),'elapsed_s':time.monotonic()-started,
                             'model_dir':str(destination.relative_to(self.output)),
                             'feedback':self.feedback})
        (self.output/'online_history.json').write_text(json.dumps(self.history,ensure_ascii=False,indent=2))
        self.round+=1
        self.modeled_records=[dict(r) for r in records]
        if self.feedback.get('observation_review_required'):
            raise RuntimeError('Online modeling did not review all supplied RGB views. Accepted checkpoint and audit were saved; no new robot view is authorized by this incomplete review.')
        print(f'[online] model completed; next request={self.feedback.get("next_view")}',flush=True)
        return self.feedback
