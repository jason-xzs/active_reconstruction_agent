"""Evaluate a terminated Procedura account case with the frozen common protocol."""
from _bootstrap import ROOT
import argparse
import csv
import json
import shutil
from pathlib import Path
from evaluate_uncalibrated_benchmark import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--object', required=True, choices=('drill', 'clamp', 'assembly11'))
    args = parser.parse_args()
    run = args.run.resolve()
    state = json.loads((run/(args.object+'_account_execution')/'status.json').read_text())
    if state['state'] not in ('completed', 'failed', 'interrupted', 'stopped'):
        raise ValueError('Prediction must terminate before reading evaluation reference')
    output = run/'procedura_account'/args.object
    metadata = json.loads((output/'metadata.json').read_text())
    if metadata['episode_status'] not in ('completed', 'failed', 'interrupted', 'stopped'):
        raise ValueError('Generation metadata is not terminal')
    case = run/'procedura_evaluation'/args.object
    case.mkdir(parents=True, exist_ok=False)
    source = args.benchmark.resolve()/args.object
    shutil.copy2(source/'source_selection.json', case/'source_selection.json')
    (case/'estimated_tsdf').symlink_to(source/'estimated_tsdf', target_is_directory=True)
    (case/'procedura').symlink_to(output, target_is_directory=True)
    result = evaluate(case, 'procedura', 20000)
    row = dict(object=args.object, method='Procedura', model=metadata['model'],
        reasoning_effort=metadata['reasoning_effort'], generation_status=metadata['episode_status'],
        paint_phase=metadata['paint_phase'], appearance_status=metadata['appearance_status'],
        source_asset=str(output), surface_mm=None, precision_2mm=None, coverage_2mm=None, f2=None)
    if result['status'] == 'evaluated':
        metric = result['rigid_aligned_shape']
        row.update(surface_mm=metric['symmetric_distance_mm']['mean'],
            precision_2mm=metric['precision_at_2mm'], coverage_2mm=metric['recall_at_2mm'],
            f2=metric['fscore_at_2mm'])
    with (case/'row.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader(); writer.writerow(row)
    summary = dict(row=row, GT_only_after_prediction_termination=True, scale_fit=False,
        full_asset_accepted=None, semantic_units_reviewed=False, native_edit_comparison_completed=False,
        scope='Local multiview Procedura integration with account transport; not an unmodified official MCP benchmark')
    (case/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
