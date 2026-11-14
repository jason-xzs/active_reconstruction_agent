"""Stage a measured completion for explicit Agent adoption, never auto-promote."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def acquired_depth_signature(records):
    """Bind all depth, mask, RGB and registration inputs, not just audit views."""
    hashes={}
    for record in records:
        for field in ('rgb','depth_npy','mask_npy'):
            if record.get(field):
                path=Path(record[field]);hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(dict(records=records,files=hashes),sort_keys=True).encode()).hexdigest()


def completion_eligible(calibration,state,contract):
    return (calibration.get('measurement_mesh',{}).get('sensor_depth_used') is True
        and not calibration.get('measured_partition_requested')
        and contract.get('stage')=='geometry'
        and len(state.get('objects',[]))==1)


def completion_input(output,calibration,use_fresh_measurement):
    """Select a bound measured candidate explicitly; never silently swap it."""
    output=Path(output)
    if not use_fresh_measurement:return output/'mesh.ply','accepted_surface'
    candidate=calibration.get('fresh_measurement_candidate')
    if not candidate or candidate.get('filename')!='measurement_candidate.ply':
        raise ValueError('No fresh measured candidate at this causal cutoff')
    path=output/'inputs'/candidate['filename']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=candidate['sha256']:
        raise ValueError('Fresh measured candidate integrity mismatch')
    return path,'fresh_measured_surface'


def propose_measured_completion(output,calibration,contract,use_fresh_measurement=False):
    """Use current accepted geometry/appearance and acquired RGB-D only.

    One proposal per unchanged checkpoint/evidence. Existing materials are
    inherited on nearby compatible surfaces; new patches remain inferred.
    The subsequent Blender execution and normal review still decide acceptance.
    """
    import trimesh
    from geometry.measurement_geometry import complete_measured_surface
    from policy.verification_evidence import observation_signature
    output=Path(output)
    state=json.loads((output/'checkpoint_state.json').read_text())
    if not completion_eligible(calibration,state,contract):
        raise ValueError('Completion requires a geometry repair contract and one RGB-D mesh, outside grouping-only tasks')
    records=calibration.get('measured_completion_observations',calibration.get('color_observations',[]))
    if not records:raise ValueError('No acquired RGB-D records')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    source_mesh=sha(output/'mesh.ply');source_scene=sha(output/'scene.blend')
    geometry_input,geometry_source=completion_input(output,calibration,use_fresh_measurement)
    input_hash=sha(geometry_input)
    evidence=observation_signature(output,calibration)+acquired_depth_signature(records)
    key=hashlib.sha256((source_mesh+source_scene+evidence+geometry_source+input_hash).encode()).hexdigest()
    directory=output/'depth_completion_proposals'/key[:20]
    ready=directory/'proposal.json'
    if ready.exists():
        proposal=json.loads(ready.read_text())
        if proposal.get('ready') and sha(proposal['scene'])!=proposal['scene_sha256']:
            raise ValueError('Staged completion scene changed')
    else:
        if directory.exists():
            raise ValueError('The proposal for this exact checkpoint previously failed or was interrupted; inspect its logs. No automatic repeated computation.')
        directory.mkdir(parents=True,exist_ok=False)
        mesh=trimesh.load(geometry_input,force='mesh',process=False)
        _,report=complete_measured_surface(mesh,records,directory/'completed')
        if use_fresh_measurement and report['candidate_accepted']:
            from policy.verification_evidence import measured_depth_edit_guard
            import numpy as np
            # A candidate built from new measurements must also preserve the
            # already accepted model's support. Subsequent visual and mesh
            # checks still apply; this does not erase prior semantic edits.
            guard=measured_depth_edit_guard(directory/'completed/mesh.ply',output/'mesh.ply',
                np.load(output/'measurement_points.npz')['xyz'])
            report['accepted_checkpoint_depth_guard']=guard
            report['candidate_accepted']=bool(report['candidate_accepted'] and guard['accepted'])
            (directory/'completed/completion.json').write_text(json.dumps(report,indent=2))
        proposal=dict(ready=False,source_mesh_sha256=source_mesh,source_scene_sha256=source_scene,
            observation_signature=evidence,GT_read=False,API_calls=0,completion=report,
            geometry_source=geometry_source,geometry_input_sha256=input_hash,
            asset_changed=False,quality_pass=False)
        if report['candidate_accepted']:
            # Archive the exact current appearance before constructing a candidate.
            donor=directory/'donor';donor.mkdir()
            for name in ('scene.blend','mesh.ply','texture.png'):
                shutil.copy2(output/name,donor/name)
            (donor/'metadata.json').write_text(json.dumps(dict(episode_status='completed',
                scope='Frozen accepted checkpoint, not a completed robot episode or quality pass.')))
            sys.path.insert(0,str(ROOT/'scripts'))
            from fit_rgb_part import export_measured_asset
            export_measured_asset(output,directory/'completed',records=records,completion=report)
            inherited=directory/'appearance_preserved'
            with (directory/'appearance_transfer.log').open('w') as log:
                env=os.environ.copy();env['AGENT_OFFLINE_ONLY']='1'
                subprocess.run([sys.executable,str(ROOT/'scripts/rebake_observed_texture.py'),
                    '--source',str(directory/'completed'),'--output',str(inherited),
                    '--transfer-appearance-from',str(donor),'--no-evaluate'],
                    stdout=log,stderr=log,check=True,env=env,timeout=900)
            transfer=json.loads((inherited/'texture_report.json').read_text())
            proposal.update(ready=True,scene=str((inherited/'scene.blend').resolve()),
                scene_sha256=sha(inherited/'scene.blend'),appearance_transfer=transfer,
                instruction='Call adopt_measured_completion() inside execute_and_evaluate to replace the single mesh explicitly. It preserves nearby compatible previous appearance and labels the inferred closure. Then inspect all acquired and six-direction views; do not assume actual openings or appearance are correct.')
        ready.write_text(json.dumps(proposal,indent=2))
    if proposal['ready']:
        calibration['completion_proposal']={k:proposal[k] for k in
            ('source_mesh_sha256','source_scene_sha256','scene','scene_sha256','completion')}
        (output/'inputs/cameras.json').write_text(json.dumps(calibration,indent=2))
    return {'text':[json.dumps(proposal)]}
