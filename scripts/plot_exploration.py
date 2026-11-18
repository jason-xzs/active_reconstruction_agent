"""Plot acquired object-relative views and actual holding turns from ended runs."""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    run = parser.parse_args().run.resolve()
    state = json.loads((run / 'status.json').read_text())['state']
    if state not in ('completed', 'failed'):
        raise ValueError('Use an ended run; do not plot an incomplete live history')
    actions = json.loads((run / 'actions.json').read_text())
    observations = [json.loads(s) for s in (run / 'observations.jsonl').read_text().splitlines() if s.strip()]
    pregrasp = []
    for row in observations:
        if row.get('phase') != 'pregrasp' or not row.get('target_visible') or not row.get('tracking_valid'):
            continue
        q = np.asarray(row['object_quat_wxyz'], float)
        direction = Rotation.from_quat(q[[1, 2, 3, 0]]).inv().apply(
            np.asarray(row['camera_pos_xyz']) - np.asarray(row['object_pos_xyz']))
        direction /= np.linalg.norm(direction)
        pregrasp.append({'step': row['step'], 'camera': row['camera'], 'direction': direction.tolist()})
    captures = []
    tilt, yaw = 0., 0.
    for row in actions:
        if row.get('tool') == 'reorientation_finished':
            tilt, yaw = row['tilt_deg'], row.get('holding_yaw_deg', 0.)
        if row.get('tool') != 'capture_verified_view':
            continue
        evidence = row.get('achieved_view_evidence', {})
        direction = evidence.get('camera_direction_object')
        if direction is None:
            raise ValueError('Accepted capture lacks measured object-relative direction')
        captures.append({'step': row['step'], 'view_id': row['view_id'], 'direction': direction,
                         'holding_tilt_deg': tilt, 'holding_yaw_deg': yaw,
                         'nearest_acquired_direction_deg': evidence.get('nearest_acquired_direction_deg'),
                         'back_facing_cosine': evidence.get('back_facing_cosine')})
    if not captures:
        raise ValueError('No accepted held captures')

    def angles(rows):
        d = np.asarray([row['direction'] for row in rows], float)
        d /= np.linalg.norm(d, axis=1)[:, None]
        return np.arctan2(d[:, 1], d[:, 0]), np.arcsin(np.clip(d[:, 2], -1, 1))

    plt.rcParams.update({'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(10, 6.4), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.8, 1])
    ax = fig.add_subplot(grid[0, :], projection='mollweide')
    if pregrasp:
        px, py = angles(pregrasp)
        ax.scatter(px, py, s=35, c='#7a7a7a', marker='x', label='Accepted pregrasp RGB directions')
    hx, hy = angles(captures)
    colors = plt.cm.viridis(np.linspace(.15, .85, len(captures)))
    ax.scatter(hx, hy, s=52, c=colors, edgecolors='white', linewidths=.7, zorder=3,
               label='Held observer direction (capture number)')
    for number, (x, y) in enumerate(zip(hx, hy), 1):
        ax.annotate(str(number), (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
    ax.grid(alpha=.25)
    ax.set_title('Object-relative acquired directions | lower hemisphere = initial visual-frame -Z')
    ax.legend(loc='upper left', bbox_to_anchor=(-.03, 1.20), fontsize=8, frameon=False)
    steps = np.arange(1, len(captures) + 1)
    ax = fig.add_subplot(grid[1, 0])
    ax.plot(steps, [r['holding_tilt_deg'] for r in captures], 'o-', label='Holding tilt')
    ax.plot(steps, [r['holding_yaw_deg'] for r in captures], 's-', label='Holding yaw')
    ax.set_ylabel('Completed holding turn (degrees)')
    ax.legend(frameon=False, fontsize=8)
    bx = fig.add_subplot(grid[1, 1])
    separation = [r['nearest_acquired_direction_deg'] for r in captures]
    bx.bar(steps, [np.nan if v is None else v for v in separation], color=colors)
    bx.set_ylabel('Nearest earlier direction (degrees)')
    for panel in (ax, bx):
        panel.set_xticks(steps)
        panel.set_xlabel('Accepted held-view capture')
        panel.grid(axis='y', alpha=.2)
        panel.spines[['top', 'right']].set_visible(False)
    fig.suptitle(run.name + ' | executed exploration', fontsize=11)
    fig.supxlabel('View direction is not visible surface coverage; self/robot occlusion and texture quality remain unverified here.', fontsize=8)
    output = run / 'evaluation'
    output.mkdir(exist_ok=True)
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(output / ('exploration_views.' + suffix), dpi=180)
    plt.close(fig)
    report = {'run': str(run), 'episode_state': state, 'pregrasp': pregrasp, 'held_captures': captures,
              'GT_read': False, 'quality_pass': None,
              'scope': 'Directions use visual object poses and calibrated cameras, not semantic GT back or surface coverage. Holding turns are completed actions, not requested commands. Separation is the execution-time audit against earlier recorded directions; it is not proof of independent stereo support.',
              'source_sha256': {f: hashlib.sha256((run / f).read_bytes()).hexdigest()
                                for f in ('actions.json', 'observations.jsonl')},
              'plotter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / 'exploration_views.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'run': str(run), 'pregrasp_directions': len(pregrasp), 'held_captures': len(captures)}))


if __name__ == '__main__':
    main()
