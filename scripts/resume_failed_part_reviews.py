"""Resume failed offline reviews with frozen source identities and preserved failures."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from run_development_cohort import save
from complete_semantic_edit_probes import complete


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    tasks=[('ycb_037_scissors','procedura'),('fusion_53589_3ddda1f8','procedura'),
           ('fusion_53728_43e862fe','procedura'),('fusion_53728_43e862fe','viga')]
    rows=[]
    for identity,method in tasks:
        case=root/'parts_completed10'/identity/method;previous=json.loads((case/'status.json').read_text())
        if previous['state']!='failed':raise ValueError('Only a recorded failed review may be resumed')
        source=root/'baseline_recovery10'/identity
        if (root/'baseline_completion10'/identity/(method+'_status.json')).exists():source=root/'baseline_completion10'/identity
        if json.loads((source/(method+'_status.json')).read_text())['state']!='completed':raise ValueError('Generation is not complete')
        partition=out.parent/'procedura_scissors_native_groups' if identity=='ycb_037_scissors' else case/'partition'
        native=source/method/('scene.blend' if method=='viga' else 'final.scad')
        manifest=json.loads((partition/'partition.json').read_text())
        if manifest['source_sha256']!=digest(native):raise ValueError('Stale authored partition')
        target=out/identity/method;target.mkdir(parents=True)
        save(target/'previous_status.json',previous)
        save(target/'inputs.json',dict(source_mesh_sha256=digest(source/method/'mesh.ply'),
            native_sha256=digest(native),partition=str(partition),inventory_sha256=digest(root/'semantic10'/identity/'inventory/photo_inventory.json'),
            new_generation_calls=0,old_failure_preserved=True))
        row=dict(object=identity,method=method,state='running',review_attempt=str(target));rows.append(row)
        save(out/'status.json',dict(state='running',objects=rows,total=len(tasks)))
        started=time.monotonic()
        try:
            command=[sys.executable,str(ROOT/'scripts/review_frozen_parts.py'),'--partition',str(partition),
                '--inputs',str(root/'semantic10'/identity/'source_photos'),'--inventory',str(root/'semantic10'/identity/'inventory'),
                '--generation-job',str(source/(method+'_execution')),'--output',str(target/'review')]
            with (target/'run.log').open('w') as log:subprocess.run(command,stdout=log,stderr=log,check=True,
                env=dict(os.environ,HARNESS_AUTH_MODE='chatgpt'))
            score_path=target/'review/review/summary.json';score=complete(partition,score_path)
            row.update(state='completed',required_units=score['required_semantic_units'],supported_units=len(score['supported_required_units']),
                editable_units=len(score['correct_unit_with_four_individual_edit_probes']),score=str(score_path),
                source_mesh_sha256=digest(source/method/'mesh.ply'),reused_review=False,
                scope='Existing authored groups and identical edit probes; independent human review still pending')
            save(case/'status.json',row)
        except Exception as error:row.update(state='failed',error=type(error).__name__+': '+str(error))
        row['elapsed_s']=time.monotonic()-started;save(target/'status.json',row)
    save(out/'status.json',dict(state='completed' if all(r['state']=='completed' for r in rows) else 'incomplete',objects=rows,total=len(tasks)))


if __name__=='__main__':main()
