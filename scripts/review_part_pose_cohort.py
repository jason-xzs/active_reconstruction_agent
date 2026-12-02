"""Review both frozen part/pose variants without sending scores back to generation."""
from _bootstrap import ROOT
import argparse,json,os,subprocess,sys
from pathlib import Path
from run_development_cohort import save
from complete_semantic_edit_probes import complete


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--semantic',type=Path,required=True)
    p.add_argument('--generation-job',type=Path,required=True);a=p.parse_args();rows=[]
    if json.loads((a.generation_job/'status.json').read_text())['state']!='completed':raise ValueError('Freeze generation before independent review')
    for item in json.loads((a.root/'status.json').read_text())['objects']:
        case=a.root/item['object']/item['variant'];row=dict(object=item['object'],variant=item['variant'],state='running');rows.append(row)
        save(a.root/'review_status.json',dict(state='running',objects=rows,total=6))
        try:
            if item['state']!='completed':raise ValueError('No frozen partition')
            part=Path(item['partition']);semantic=a.semantic/item['object'];out=case/'review'
            command=[sys.executable,str(ROOT/'scripts/review_frozen_parts.py'),'--partition',str(part),
                '--inputs',str(semantic/'source_photos'),'--inventory',str(semantic/'inventory'),
                '--generation-job',str(a.generation_job),'--output',str(out)]
            with (case/'review.log').open('w') as f:subprocess.run(command,stdout=f,stderr=f,check=True,env=dict(os.environ,HARNESS_AUTH_MODE='chatgpt'))
            score=complete(part,out/'review/summary.json')
            row.update(state='completed',required=score['required_semantic_units'],supported=len(score['supported_required_units']),
                editable=len(score['correct_unit_with_four_individual_edit_probes']),human_reviewed=False)
        except Exception as error:row.update(state='failed',error=type(error).__name__+': '+str(error))
        save(case/'review_status.json',row)
    save(a.root/'review_status.json',dict(state='completed',objects=rows,total=6,GT_used_online=False))


if __name__=='__main__':main()
