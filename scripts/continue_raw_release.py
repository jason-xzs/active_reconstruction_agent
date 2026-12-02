"""Continue an identified pre-build infrastructure failure, retaining account context."""
from _bootstrap import ROOT
import argparse,json,shutil
from pathlib import Path
from run_development_cohort import PY,run_case,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    p.add_argument('--recovery-kind',choices=['dependency','connection'],default='dependency')
    p.add_argument('--perception-device',default='cuda:2');a=p.parse_args();rows=[]
    cohort=json.loads((a.output/'cohort.json').read_text())
    for index,item in enumerate(cohort['objects']):
        if index%a.shard_count!=a.shard_index:continue
        identity=item['id'];case=a.output/identity
        row=dict(object=identity,state='running',continuation_source=str(a.source/identity/'ours'),infrastructure_recovery=True)
        save(case/'ours_status.json',row)
        try:
            command=[PY,ROOT/'scripts/recover_raw_reconstruction.py','--source',a.source/identity/'ours',
                '--output',case/'ours']
            if a.recovery_kind=='dependency':command+=['--dependency-repair']
            execution=run_case(case,'ours',command,a.perception_device)
            meta=json.loads((case/'ours/metadata.json').read_text())
            row.update(episode_status=meta['episode_status'],selected_asset=meta['selected_asset'],
                named_parts_exported=meta['selected_asset_agent_authored_parts'],modeling_elapsed_s=meta['modeling_elapsed_s'])
            if not meta['selected_asset']:raise ValueError('No exported prediction')
            row['state']='completed' if execution['state']=='completed' else 'failed'
        except Exception as error:row.update(state='failed',error=type(error).__name__+': '+str(error))
        save(case/'ours_status.json',row);rows.append(row)
    save(a.output/f'continuation_worker_{a.shard_index}.json',dict(state='completed',objects=rows,old_attempt_cost_included=True))


if __name__=='__main__':main()
