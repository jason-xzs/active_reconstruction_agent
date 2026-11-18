"""Separate immutable robot configuration, live state, and reusable evidence."""
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class TaskMemory:
    def __init__(self, directory, configuration):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.configuration=configuration;self.configuration_hash=digest(configuration)
        self.version=0;self.state=None;self.events=[]
        from harness.experience import retrieve
        self.transferred_experiences=retrieve(os.getenv('HARNESS_EXPERIENCE_LIBRARY'),configuration)
        (self.directory/'retrieved_experiences.json').write_text(json.dumps(self.transferred_experiences,indent=2))
        (self.directory/'robot_configuration.json').write_text(json.dumps(configuration,indent=2))

    def publish(self, state, purpose):
        self.version+=1
        self.state={'state_version':self.version,'configuration_sha256':self.configuration_hash,
                    'purpose':purpose,'measured_state':state}
        (self.directory/'current_state.json').write_text(json.dumps(self.state,indent=2))
        return self.state

    def check(self, version, configuration_hash):
        if version!=self.version:raise ValueError('Stale robot state; observe again before submitting an action')
        if configuration_hash!=self.configuration_hash:raise ValueError('Robot configuration changed; reload its configuration and limits')

    def record(self, kind, value):
        row={'kind':kind,'state_version':self.version,'configuration_sha256':self.configuration_hash,
             'purpose':(self.state or {}).get('purpose'),**value}
        self.events.append(row)
        with (self.directory/'events.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        return row

    def context(self):
        # No raw grasp-image history crosses into reconstruction context.
        return {'configuration':self.configuration,'configuration_sha256':self.configuration_hash,
                'current_state':self.state,'recent_execution_events':[e for e in self.events if e.get('purpose')==(self.state or {}).get('purpose')][-4:],
                'episode_lessons':self.episode_lessons(),
                'prior_execution_examples':self.prior_examples(),
                'scope':'Measured robot state and tool outcomes; no reference geometry or privileged object pose.'}

    def prior_examples(self):
        purpose=(self.state or {}).get('purpose')
        return [r for r in self.transferred_experiences if r['purpose']==purpose]

    def recent_tool_outcomes(self,limit=4):
        """Carry execution failures across fresh CLI turns without image transcripts."""
        purpose=(self.state or {}).get('purpose');rows=[]
        for event in self.events:
            if event.get('purpose')!=purpose or event.get('kind')!='tool_result':continue
            result=event.get('result',{})
            rows.append(dict(tool=event['tool'],status=event['status'],state_version=event['state_version'],
                result={k:result[k] for k in ('error','reason','view_id','mask_pixels','asset_versions','end_turn_now') if k in result}))
        return rows[-limit:]

    def episode_lessons(self):
        """Retrieve bounded, evidence-bound hypotheses for this camera purpose.

        Retention is not validation or cross-task learning. Unscoped legacy
        notes and modified evidence stay on disk but are not policy inputs.
        """
        purpose=(self.state or {}).get('purpose');lessons=[]
        if purpose is None:return lessons
        for path in (self.directory/'lessons').glob('*.json'):
            value=json.loads(path.read_text());sequence=value.get('evidence_sequence')
            if (value.get('purpose')!=purpose or value.get('configuration_sha256')!=self.configuration_hash
                    or type(sequence) is not int or not 1<=sequence<=len(self.events)
                    or value.get('evidence_sha256')!=digest(self.events[sequence-1])):continue
            lessons.append({'name':path.stem,'diagnosis':str(value.get('diagnosis',''))[:800],
                'status':'hypothesis','evidence_sequence':sequence,'scope':'This episode and camera purpose only; not validated skill'})
        return sorted(lessons,key=lambda v:v['evidence_sequence'],reverse=True)[:3]

    def save_lesson(self, name, diagnosis, evidence_sequence):
        if not name or not all(c.isalnum() or c in '-_' for c in name):raise ValueError('Invalid lesson name')
        if not 1<=evidence_sequence<=len(self.events):raise ValueError('Lesson needs a recorded tool outcome')
        event=self.events[evidence_sequence-1]
        value={'diagnosis':diagnosis,'status':'hypothesis','configuration_sha256':self.configuration_hash,
               'purpose':(self.state or {}).get('purpose'),
               'evidence_sequence':evidence_sequence,'evidence_sha256':digest(event),
               'scope':'Episode-local diagnosis; not a validated transferable skill.'}
        folder=self.directory/'lessons';folder.mkdir(exist_ok=True)
        path=folder/(name+'.json')
        if path.exists():raise ValueError('Lesson already exists; preserve prior evidence')
        path.write_text(json.dumps(value,indent=2));return value


def freeze_memory(source, destination):
    """Freeze reviewed lessons/skills with hashes; no automatic quality promotion."""
    import shutil
    source=Path(source);destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    files={}
    for group in ('skills','lessons'):
        for file in sorted((source/group).glob('*.json')):
            value=json.loads(file.read_text())
            if value.get('status')!='validated' or not value.get('evidence_sha256'):continue
            target=destination/group/file.name;target.parent.mkdir(exist_ok=True)
            shutil.copy2(file,target);target.chmod(0o444)
            files[str(target.relative_to(destination))]=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest={'files':files,'read_only':True,'source':str(source),'validation_not_inferred_from_model_claim':True}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
