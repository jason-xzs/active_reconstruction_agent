"""Development hypothesis: plan visible editing units before seeing an old mesh partition."""
from _bootstrap import ROOT
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from harness.account_vision import account_json
from harness.authentication import harness_config


def create_plan(inputs,folder,raw=False):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    records=json.loads(Path(inputs).read_text())['records'];images=[Path(r['rgb']) for r in records]
    text={'type':'string'}
    part={'type':'object','properties':dict(id=text,name=text,visible_function=text,shape_and_boundary_evidence=text,
        source_view_ids={'type':'array','items':{'type':'integer','enum':[r['id'] for r in records]}},ambiguity=text),
        'required':['id','name','visible_function','shape_and_boundary_evidence','source_view_ids','ambiguity'],'additionalProperties':False}
    schema={'type':'object','properties':dict(object_description=text,parts={'type':'array','items':part,'minItems':1,'maxItems':24},uncertainties={'type':'array','items':text}),
        'required':['object_description','parts','uncertainties'],'additionalProperties':False}
    prompt=('Plan a reconstruction from these original photographs. You have not seen any predicted mesh, existing groups, CAD labels or evaluator annotations. '
        'Identify meaningful visible units that a user could plausibly edit independently. Separate visibly distinct functional or shaped regions even when they are attached and move together. '
        'Do not equate a whole moving assembly with the smallest useful editing unit. Do not invent hidden manufacturing splits; material or lighting variation alone is not a boundary. '
        'For each proposed unit give a stable ID, name, visible function, source-supported shape/boundary evidence and ambiguity. '
        'The next stage will measure geometry and write a Blender part program; this plan is a revisable generator hypothesis, not a quality judgment. '
        'There is no expected part count. Input photographs in order have source view IDs '+json.dumps([r['id'] for r in records])+'.')
    plan=account_json(folder,'part_plan',prompt,images,schema,harness_config('chatgpt','reconstruction'),GT_input=False)
    if len({p['id'] for p in plan['parts']})!=len(plan['parts']):raise ValueError('Generator plan IDs must be unique')
    packet=dict(plan=plan,source_RGB_identity=[dict(id=r['id'],rgb_sha256=hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest()) for r in records],
        mesh_shown_to_planner=False,independent_annotations_supplied=False,GT_supplied=False,part_plan_is_generator_hypothesis=True,
        scope=('Raw-observation development variant; planning cost additional and counted; default method unchanged' if raw else
               'Conditional development architecture trial; planning cost additional and counted; default raw method unchanged'))
    path=folder/'generator_plan.json';path.write_text(json.dumps(packet,indent=2))
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--asset',type=Path)
    mode.add_argument('--raw',action='store_true',help='Start from raw RGB-D with no supplied mesh or masks')
    for name in ('inputs','output','planning'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();path=create_plan(a.inputs,a.planning,raw=a.raw)
    command=[sys.executable,str(ROOT/'scripts'/('codex_raw_reconstruct.py' if a.raw else 'codex_fixed_reconstruct.py')),
        '--inputs',str(a.inputs.resolve()),'--output',str(a.output.resolve()),'--part-plan',str(path)]
    if a.asset:command+=['--asset',str(a.asset.resolve()),'--focus','part_construction']
    subprocess.run(command,check=True)


if __name__=='__main__':main()
