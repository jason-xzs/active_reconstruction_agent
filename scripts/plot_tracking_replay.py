"""Plot paired, post-episode tracking replays; never use these GT errors online."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    replay = parser.parse_args().replay.resolve()
    if json.loads((replay/'status.json').read_text())['state'] != 'completed':
        raise ValueError('Wait until all predicted trajectories and independent evaluation are complete')
    protocol = json.loads((replay/'protocol.json').read_text())
    comparison = json.loads((replay/'comparison.json').read_text())
    variants = ['baseline', 'bounded_RGB_innovation']; names = ['Original RGB updates', 'Bounded RGB updates']
    if 'bounded_RGB_with_relocalization' in comparison['metrics']:
        variants.append('bounded_RGB_with_relocalization');names.append('Bounded + multiview relocalization')
    records = []; hashes = {}
    for variant in variants:
        path = replay/variant/'evaluation/tracking_metrics.json'
        records.append(json.loads(path.read_text())['samples_detail'])
        hashes[variant] = hashlib.sha256(path.read_bytes()).hexdigest()
    if any([r['step'] for r in records[0]] != [r['step'] for r in rows] for rows in records[1:]):
        raise ValueError('Paired trajectories must use identical recorded steps')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), layout='constrained')
    colors = ['#bd6632', '#246ba0', '#24844b']
    captures = [r['step'] for r in comparison['metrics'][variants[0]]['recorded_capture_steps']]
    for column, (key, unit) in enumerate([('translation_mm', 'Position error (mm)'), ('rotation_deg', 'Rotation error (degrees)')]):
        for variant, rows, name, color in zip(variants, records, names, colors):
            x = np.array([r['step'] for r in rows]); y = np.array([r[key] for r in rows])
            axes[0, column].plot(x, y, color=color, lw=1.2, label=name)
            axes[1, column].step(np.sort(y), np.arange(1, len(y)+1)/len(y), where='post', color=color, label=name)
        for step in captures: axes[0, column].axvline(step, color='#555555', alpha=.16, lw=.9)
        axes[0, column].set(xlabel='Recorded simulation step', ylabel=unit, ylim=(0, None))
        axes[1, column].set(xlabel=unit, ylabel='Empirical cumulative fraction', ylim=(0, 1.02), xlim=(0, None))
        axes[0, column].grid(alpha=.15); axes[1, column].grid(alpha=.15)
    axes[0, 0].legend(frameon=False, fontsize=9)
    source = Path(protocol['source']).name
    fig.suptitle(source+' | paired perception replay, no new robot actions', fontsize=11)
    fig.supxlabel('Same recorded RGB, cached masks and hand/camera trajectory; gray lines = recorded accepted captures.\nReference poses are read only after all predicted trajectories are saved.', fontsize=9)
    for suffix in ('png', 'svg', 'pdf'): fig.savefig(replay/('tracking_comparison.'+suffix), dpi=180)
    plt.close(fig)
    result = {'source': protocol['source'], 'samples': len(records[0]), 'source_metrics_sha256': hashes,
              'plotter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'GT_used_for_tracking': False, 'scope': protocol['scope'],
              'source_duplicate_steps_using_last_saved_packet': protocol.get('source_duplicate_steps_using_last_saved_packet', []),
              'quality_pass': None}
    (replay/'tracking_comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'replay': str(replay), 'samples': len(records[0])}))


if __name__ == '__main__': main()
