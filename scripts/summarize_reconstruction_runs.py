"""Reconstruction outcomes for every planned task; grasping is diagnostic only."""
from _bootstrap import ROOT
import argparse
from collections import Counter
import json
from pathlib import Path
from summarize_codex_pilot import case_report, lines


def workflow_audit(events):
    """Count reviewed revisions, including appearance edits with unchanged mesh hash."""
    revision = 0
    inspected = reviewed = None
    edit_revisions = set()
    reviewed_edits = set()
    counts = Counter()
    for event in events:
        if event.get('kind') != 'tool_result' or event.get('status') != 'completed':
            continue
        tool = event.get('tool')
        counts[tool] += 1
        if tool in ('reconstruct', 'edit_asset', 'group_components'):
            revision += 1
            inspected = reviewed = None
            if tool != 'reconstruct':
                edit_revisions.add(revision)
        elif tool == 'inspect_asset' and revision:
            inspected = revision
        elif tool == 'record_review' and revision and inspected == revision:
            reviewed = revision
            if revision in edit_revisions:
                reviewed_edits.add(revision)
    return dict(successful_asset_revisions=revision,
        current_asset_inspected=bool(revision and inspected == revision),
        current_asset_reviewed=bool(revision and reviewed == revision),
        edit_then_inspect_review_count=len(reviewed_edits),
        native_view_inspections=counts['inspect_view'],
        detail_targets_selected=counts['select_detail'],
        scope='Ordered successful tool execution, not independent asset acceptance or proof of physical detail capture.')


def summarize(folders, requests):
    rows = []
    for folder in folders:
        folder = Path(folder)
        raw = case_report(folder, requests)
        assets = raw['assets']
        rows.append(dict(run=str(folder), status=raw['status'],
            started=folder.exists(), asset_exported=bool(assets),
            # A Codex finish, self review, process exit or mesh file is not an
            # independent geometric/appearance/component acceptance record.
            asset_acceptance='not_independently_established',
            latest_asset=assets[-1] if assets else None,
            accepted_held_views=raw['accepted_held_views'],
            build_inspect_review_executed=raw['build_inspect_review_executed'],
            edit_executed=raw['edit_executed'],
            agent_requested_finish=raw['agent_requested_finish'],
            workflow=workflow_audit(lines(folder / 'harness/memory/events.jsonl')),
            camera_contract=dict(cross_purpose_model_inputs=raw['cross_purpose_model_inputs'],
                                 forbidden_reconstruction_records=raw['forbidden_reconstruction_records']),
            failure=raw['failure'], cost=raw['cost'],
            execution_diagnostics={k:raw[k] for k in
                ('last_physical_state', 'initial_grasp_verified', 'process_exit')}))
    started = sum(r['started'] for r in rows)
    outputs = sum(r['started'] and r['asset_exported'] for r in rows)
    return dict(runs=rows, planned_tasks=len(rows), started_tasks=started,
        exported_assets=outputs,
        asset_export_fraction=outputs/started if started else None,
        asset_acceptance_fraction=None,
        statuses=dict(Counter(r['status'] for r in rows)),
        metrics_exclude=['grasp_success_rate'],
        scope='Mesh export is not quality acceptance. All started tasks, including those without assets, remain in the output denominator. Quality averages require evaluable-output counts; absent meshes are N/A, never zero error. Execution diagnostics are not ranked.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    ledger=json.loads((ROOT/'outputs/_control/api_budget.json').read_text())
    report=summarize(args.runs,ledger['requests'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='runs'}))


if __name__=='__main__':main()
