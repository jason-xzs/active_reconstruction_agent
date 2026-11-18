"""Summarize every recorded clearance sample, including grasp/contact phases."""
import argparse,json
from collections import Counter
from pathlib import Path


def audit(run):
    run=Path(run);state=json.loads((run/'status.json').read_text())['state']
    if state in ('running','queued','waiting_key'):raise ValueError('Wait for the episode to finish')
    rows=[json.loads(line) for line in (run/'safety.jsonl').read_text().splitlines() if line.strip()]
    measured=[r for r in rows if r.get('dual_arm_clearance')]
    failures=[r for r in measured if not r['dual_arm_clearance'].get('safe',False)]
    report={'state':state,'samples':len(measured),
        'minimum_self_sphere_clearance_mm':min((r['dual_arm_clearance']['self_clearance_m']*1000 for r in measured),default=None),
        'minimum_interarm_sphere_clearance_mm':min((r['dual_arm_clearance']['inter_arm_clearance_m']*1000 for r in measured),default=None),
        'minimum_table_sphere_clearance_mm':min((r['dual_arm_clearance']['table_clearance_m']*1000 for r in measured),default=None),
        'planning_margin_failed_samples':len(failures),'margin_failure_phases':dict(Counter(r['phase'] for r in failures)),
        'scope':'Measured robot-sphere approximation, including all grasp approach/contact phases. A sphere-margin violation is not itself proof of mesh contact; this report does not certify hardware safety or collision freedom.'}
    (run/'evaluation').mkdir(exist_ok=True)
    (run/'evaluation/physical_safety_audit.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    print(json.dumps(audit(p.parse_args().run),indent=2))
