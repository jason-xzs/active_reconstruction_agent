"""Freeze held-out source identities after import checks, before any model run."""
from _bootstrap import ROOT
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--physics',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--development',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('A frozen test set cannot be silently changed')
    inventory=json.loads(a.inventory.read_text());physics=json.loads(a.physics.read_text());plan=json.loads(a.plan.read_text())
    old=set(plan['exposed_or_not_audited_ids']);dev=json.loads(a.development.read_text())
    possible={'ycb_'+x for x in plan['ycb_ids']}|{'fusion_'+x['id'] for x in plan['fusion_objects']}
    settled={r['identity'] for r in physics['objects'] if r['status']=='passed'}
    known_meshes={r['mesh_sha256'] for r in inventory['objects'] if r['identity'] in old}
    exclusions=[];eligible=[];exposures={}
    # Inspect historical actual run metadata, not source catalogs/download lists.
    for path in (ROOT/'experiments').rglob('metadata.json'):
        if 'uncalibrated_loop_v17' in path.parts:continue
        try:text=path.read_text()
        except (OSError,UnicodeError):continue
        for identity in possible:
            if identity in text or identity.removeprefix('ycb_').removeprefix('fusion_') in text:
                exposures.setdefault(identity,[]).append(str(path))
    seen=set(known_meshes)
    for row in sorted(inventory['objects'],key=lambda r:r['identity']):
        identity=row['identity']
        if identity not in possible:continue
        reason=None
        if row['structural_status']!='passed':reason='source structure check failed'
        elif identity not in settled:reason='six-second physics settling check failed'
        elif identity in old or identity in exposures:reason='previous project model/capture exposure'
        elif identity in ('ycb_050_medium_clamp','ycb_052_extra_large_clamp'):reason='same clamp family as development object'
        elif row['mesh_sha256'] in seen:reason='identical normalized mesh already represented'
        if reason:exclusions.append(dict(identity=identity,reason=reason));continue
        seen.add(row['mesh_sha256']);eligible.append(row)
    selected=[];reserve=[]
    for source,target in [('YCB',30),('Fusion360',20)]:
        group=sorted([r for r in eligible if r['source']==source],
            key=lambda r:hashlib.sha256(('test-v17-seed1719:'+r['identity']).encode()).hexdigest())
        if len(group)<target:raise ValueError(f'Not enough source-only eligible {source}: {len(group)} < {target}')
        selected+=group[:target];reserve+=group[target:]
    def compact(row):
        path=Path(row['asset_json']);return dict(id=row['identity'],source=row['source'],asset_json=str(path),
            asset_json_sha256=digest(path),mesh_sha256=row['mesh_sha256'],urdf_sha256=row['urdf_sha256'],
            role='heldout_test',source_family=row['identity'].split('_')[1] if row['source']=='Fusion360' else row['identity'])
    result=dict(name='Reconstruction held-out objects v17',frozen_utc=datetime.now(timezone.utc).isoformat(),
        selection_before_reconstruction=True,selection_uses_model_results=False,
        count=len(selected),source_counts={'YCB':30,'Fusion360':20},objects=[compact(r) for r in selected],
        development_objects=[r['id'] for r in dev['objects']],
        reserve_ids=[r['identity'] for r in reserve],exclusions=exclusions,historical_exposure_matches=exposures,
        source_manifest_sha256={str(path.resolve()):digest(path) for path in (a.inventory,a.physics,a.plan,a.development)},
        robot_subset=[r['identity'] for source in ('YCB','Fusion360') for r in [x for x in selected if x['source']==source][:10]],
        part_subset=[r['identity'] for r in selected if r['source']=='Fusion360'],
        ablation_subset=[r['identity'] for source in ('YCB','Fusion360') for r in [x for x in selected if x['source']==source][:5]],
        repetitions=dict(robot_initial_states_per_object=3,initial_state_seed_list=[17,19,23]),
        frozen_objects_not_completed_experiments=True,
        protocol_status='Object identities frozen. Final method, baseline settings, semantic inventories and scoring still require development validation before formal execution.',
        exposure_scope='Not used in prior project run metadata by source identity; no claim of being absent from foundation-model pretraining.',
        duplicate_scope='Repeated source IDs, CAD design prefixes, known clamp variants and identical normalized mesh hashes excluded. Other near-duplicate geometry requires review before final benchmark lock.',
        replacement_policy='No replacement after any method sees test photos or produces a result. New tuning on test outcomes makes that release development evidence.',
        scale_policy='All longest edges 160 mm; mass assumed 0.15 kg. Not native physical size or official benchmark reproduction.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(test_objects=len(selected),reserve=len(reserve),excluded=len(exclusions),path=str(a.output))))


if __name__=='__main__':main()
