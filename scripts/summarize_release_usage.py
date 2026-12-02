"""Count local recorded usage, deduplicating copied checkpoints and resumed threads."""
import argparse,json
from collections import defaultdict
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--additional-root',type=Path,action='append',default=[])
    a=p.parse_args();root=a.root.resolve();roots=[root]+[p.resolve() for p in a.additional_root if p.resolve()!=root]
    keys=('input_tokens','cached_input_tokens','output_tokens');threads={};unknown=[];copies=[];unfinished_turns=[]
    def category(path):
        relative=path.relative_to(next(r for r in roots if path.is_relative_to(r))).parts
        if relative[0] in ('baseline10','baseline_recovery10','baseline_completion10'):return 'baseline_'+relative[2]
        if relative[0]=='viga_mug_recovery':return 'baseline_viga'
        if relative[0] in ('viga_complete_surfaces','viga_visual7','viga_semantic10','viga_semantic_continued'):return 'evaluation'
        if relative[0] in ('viga_upstream3','viga_upstream10'):return 'baseline_viga_upstream'
        if relative[0]=='program10' and 'harness' in relative:return 'ours_program_failed_interface_release'
        if relative[0]=='program10_fixed' and 'harness' in relative:return 'ours_program_depth_feedback'
        if relative[0]=='program10_compared' and 'harness' in relative:return 'ours_program_latest'
        if relative[0]=='comparison_regression2' and 'harness' in relative:return 'ours_program_comparison_regression'
        if relative[0] in ('development10','recovery10') and 'harness' in relative:return 'ours_raw'
        if relative[0] in ('raw_v21','raw_v21_continued') and 'harness' in relative:return 'ours_raw'
        if relative[0].startswith('program_geometry') and 'harness' in relative:return 'ours_raw_program'
        if relative[0].startswith('program_depth') and 'harness' in relative:return 'ours_raw_program_depth'
        if relative[0]=='cli_connection_probe':return 'connection_probe'
        if relative[0]=='robot_development':return 'robot'
        if relative[0].startswith('raw_plan_'):
            return 'evaluation' if 'review' in relative else 'ours_raw_plan_variant'
        if relative[0].startswith(('semantic','parts','visual')) or any('review' in x for x in relative):return 'evaluation'
        return 'conditional_debug'
    def add(identity,usage,path,scope):
        item=dict(thread_id=identity,category=category(path),usage={k:int(usage.get(k,0)) for k in keys},source=str(path),scope=scope)
        old=threads.get(identity)
        if old is None or sum(item['usage'].values())>sum(old['usage'].values()):threads[identity]=item
    for path in sorted(p for r in roots for p in r.rglob('account_usage.json')):
        if path.parent.parent.name!='harness':continue
        row=json.loads(path.read_text());usage=row.get('cumulative_thread_usage',row['usage'])
        add(row['thread_id'],usage,path,'Maximum recorded cumulative usage of this resumed harness thread')
    logs=[p for r in roots for p in r.rglob('*_cli.jsonl')]
    logs += [p for r in roots for p in r.rglob('events.jsonl') if p.parent.name.startswith('turn_')]
    logs += [r/'cli_connection_probe/events.jsonl' for r in roots if (r/'cli_connection_probe/events.jsonl').exists()]
    for path in sorted(logs):
        source_root=next(r for r in roots if path.is_relative_to(r));rel=path.relative_to(source_root)
        if rel.parts[0]=='baseline_recovery10':
            previous=source_root/'baseline10'/Path(*rel.parts[1:])
            recovery=source_root/'baseline_recovery10'/rel.parts[1]/(rel.parts[2]+'_recovery.json')
            copied=recovery.exists() and json.loads(recovery.read_text()).get('native_checkpoint_resume')
            if copied and previous.exists() and previous.read_bytes()==path.read_bytes():copies.append(str(path));continue
        identity=None;usage=[];failed=False
        for line in path.open():
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('type')=='thread.started':identity=event.get('thread_id')
            if event.get('type')=='turn.completed' and event.get('usage'):usage.append(event['usage'])
            if event.get('type') in ('turn.failed','error'):failed=True
        if failed and not usage:
            unfinished_turns.append(dict(source=str(path),thread_id=identity,terminal_usage=None,
                resumed_thread_cumulative_usage_recorded=identity in threads))
        if identity in threads:continue
        if usage:
            total={k:sum(int(u.get(k,0)) for u in usage) for k in keys}
            add(identity or str(path),total,path,'Terminal CLI usage; copied thread IDs deduplicated')
        else:unknown.append(dict(source=str(path),thread_id=identity,category=category(path),usage=None))
    groups={}
    for row in threads.values():
        group=groups.setdefault(row['category'],dict(threads=0,**{k:0 for k in keys}))
        group['threads']+=1
        for k in keys:group[k]+=row['usage'][k]
    for group in groups.values():group['uncached_input_tokens']=group['input_tokens']-group['cached_input_tokens']
    report=dict(roots=[str(r) for r in roots],by_task=groups,threads=list(threads.values()),unreported_or_in_flight=unknown,
        copied_logs_excluded=copies,provider_request_count=None,failed_turns_without_terminal_usage=unfinished_turns,
        scope='Recorded experiment usage only, excluding this main conversation. Input includes cached input; output includes reasoning. Unreported failures and active calls are unknown, never zero. Weekly usage is shared and cannot be allocated exactly by task. Raw continuations and abandoned diagnostics remain included.')
    (root/'usage_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(by_task=groups,unknown_calls=len(unknown),copied_logs=len(copies))))


if __name__=='__main__':main()
