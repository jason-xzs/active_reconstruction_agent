"""Publish a completed RGB review for future model cycles, never past ones."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--review',type=Path,required=True)
    a=p.parse_args();source=a.source.resolve();review=a.review.resolve()
    report=json.loads((review/'mask_review.json').read_text())
    if report.get('GT_read') is not False or report.get('sensor_depth_used') is not False:raise ValueError('Untrusted review')
    if json.loads((review/'status.json').read_text())['state']!='completed':raise ValueError('Review not finished')
    records={(r['step'],r['camera']):r for r in map(json.loads,(review/'observations.jsonl').read_text().splitlines())}
    state=json.loads((source/'safety.jsonl').read_text().splitlines()[-1]);corrections=[]
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for row in report['rows']:
        r=records[(row['step'],row['camera'])]
        corrections.append({'step':r['step'],'camera':r['camera'],'rgb_sha256':digest(r['rgb']),
            'mask_path':row['reviewed_mask'],'mask_sha256':digest(row['reviewed_mask']),
            'original_mask_sha256':digest(row['original_mask'])})
    result={'available_after_step':state['step'],'review':str(review),'GT_read':False,'sensor_depth_used':False,
        'corrections':corrections,'scope':'Future model input correction from acquired RGB; original perception estimates and observations are preserved.'}
    path=source/'vision/mask_corrections.json'
    if path.exists():raise ValueError('Existing correction revision must be preserved explicitly')
    path.write_text(json.dumps(result,indent=2));print(json.dumps({'manifest':str(path),'available_after_step':state['step'],'masks':len(corrections)}))


if __name__=='__main__':main()
