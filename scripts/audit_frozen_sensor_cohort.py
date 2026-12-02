"""Check prepared test inputs without showing test images to a model or running reconstruction."""
import argparse,datetime,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--frozen-manifest',type=Path,required=True)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    if a.wait:
        while True:
            status=root/'capture_batch.json'
            if status.exists() and json.loads(status.read_text()).get('state') not in ('running','pending'):break
            time.sleep(10)
    cohort=json.loads((root/'cohort.json').read_text());frozen=json.loads(a.frozen_manifest.read_text())
    if not cohort.get('generation_locked'):raise ValueError('Test generation lock unexpectedly removed')
    if [(r['id'],r['mesh_sha256']) for r in cohort['objects']]!=[(r['id'],r['mesh_sha256']) for r in frozen['objects']]:
        raise ValueError('Prepared identities differ from the frozen test selection')
    rows=[]
    for item in cohort['objects']:
        case=root/item['id'];errors=[];count=0
        try:
            if json.loads((case/'capture_status.json').read_text())['state']!='completed':raise ValueError('Capture did not complete')
            source=Path(item['asset_json'])
            if digest(source)!=item['asset_json_sha256']:raise ValueError('Frozen asset configuration changed')
            cfg=json.loads(source.read_text());mesh=Path(cfg['reference_mesh'])
            if not mesh.is_absolute():mesh=source.parent/mesh
            if digest(mesh)!=item['mesh_sha256']:raise ValueError('Frozen source mesh changed')
            inputs=json.loads((case/'sensor_inputs/inputs.json').read_text())
            if set(inputs)!= {'records','camera_extrinsics'} or inputs['camera_extrinsics']!='unknown':raise ValueError('Unexpected online input fields')
            proof=json.loads((case/'input_identity.json').read_text())
            if any(proof[k] for k in ('masks_supplied','poses_supplied','GT_supplied')):raise ValueError('Unexpected prior geometry in raw observation package')
            records=inputs['records'];identities={r['id']:r for r in proof['records']}
            if len(records)!=12 or [r['id'] for r in records]!=list(range(12)):raise ValueError('Missing or repeated source photographs')
            for record in records:
                if set(record)!= {'id','intrinsics','intrinsics_source','rgb','depth_npy'}:raise ValueError('Raw package includes undeclared fields')
                if record['intrinsics_source']!='factory_sensor_metadata' or len(record['intrinsics'])!=4:raise ValueError('Invalid intrinsic provenance')
                if not np.isfinite(record['intrinsics']).all() or min(record['intrinsics'][:2])<=0:raise ValueError('Invalid intrinsics')
                for key in ('rgb','depth_npy'):
                    path=Path(record[key])
                    if path.parent.resolve()!=(case/'sensor_inputs').resolve():raise ValueError('Observation points outside the raw input package')
                    if digest(path)!=identities[record['id']][key+'_sha256']:raise ValueError('Observation hash changed')
                with Image.open(record['rgb']) as image:
                    width,height=image.size;image.verify()
                depth=np.load(record['depth_npy'],allow_pickle=False)
                if depth.shape!=(height,width) or depth.dtype.kind!='f':raise ValueError('Depth and RGB dimensions or depth type invalid')
                if np.count_nonzero(np.isfinite(depth)&(depth>0))<100:raise ValueError('No usable metric sensor depth')
                count+=1
            if any((case/(method+'_status.json')).exists() for method in ('ours','viga','procedura','colmap')):
                raise ValueError('Unexpected formal reconstruction attempt during input preparation')
        except Exception as exc:errors.append(type(exc).__name__+': '+str(exc))
        rows.append(dict(object=item['id'],state='passed' if not errors else 'failed',checked_views=count,errors=errors))
    report=dict(state='passed' if all(r['state']=='passed' for r in rows) else 'failed',
        checked_at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        frozen_manifest_sha256=digest(a.frozen_manifest),objects_checked=len(rows),
        objects_passed=sum(r['state']=='passed' for r in rows),views_checked=sum(r['checked_views'] for r in rows),
        generation_locked=True,formal_model_trials=0,model_calls=0,images_shown_to_model=0,
        scope='File integrity, sensor schema and frozen source identities only; not reconstruction quality, policy evaluation or a near-duplicate geometry audit.',objects=rows)
    (root/'input_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='objects'}))
    if report['state']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
