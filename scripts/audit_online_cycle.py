"""Audit executed acquisition/edit/review transitions; no target asset access."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path


def asset_content(path):
    """Blender save timestamps/order must not turn a no-op into an edit."""
    from policy.verification_evidence import geometry_signature
    result={}
    if (path/'mesh.ply').exists():result['geometry']=geometry_signature(path/'mesh.ply')
    if (path/'texture.png').exists():
        from PIL import Image
        im=Image.open(path/'texture.png').convert('RGBA')
        result['texture_pixels']=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    if (path/'mesh.mtl').exists():result['portable_material']=hashlib.sha256((path/'mesh.mtl').read_bytes()).hexdigest()
    return result


def selected_records(path):
    file=path/'inputs/cameras.json'
    if not file.exists():return set()
    views=json.loads(file.read_text())['views']
    return {(v['capture_index'],v['source_camera']) for v in views
        if type(v.get('capture_index')) is int and v.get('source_camera')}


def audit(run):
    run=Path(run).resolve()
    read=lambda name,default:json.loads((run/name).read_text()) if (run/name).exists() else default
    metadata=read('metadata.json',{});history=read('online_history.json',[])
    interruption=read('interruption.json',{})
    observations=run/'observations.jsonl'
    raw={}
    if observations.exists():
        for line in observations.read_text().splitlines():
            row=json.loads(line);raw[(row['step'],row['camera'])]=row
    decisions=[json.loads(line) for line in (run/'evidence_decisions.jsonl').read_text().splitlines()] if (run/'evidence_decisions.jsonl').exists() else []
    transitions=[]
    for i,first in enumerate(history[:-1]):
        second=history[i+1]
        directive=next((d for d in reversed(decisions) if d['model_round']==first['round']+1),{})
        a=run/first['model_dir'];b=run/second['model_dir']
        before,after=asset_content(a),asset_content(b)
        gained=second['observed_images']>first['observed_images'] and second['simulation_step']>first['simulation_step']
        same=second['observed_images']==first['observed_images'] and second['simulation_step']==first['simulation_step']
        consumed=sorted(key for key in selected_records(b)-selected_records(a)
            if first['simulation_step']<key[0]<=second['simulation_step'] and key in raw)
        consumed_files=[]
        for key in consumed:
            file=Path(raw[key]['rgb'])
            if not file.is_absolute():file=run/file
            if file.exists():consumed_files.append(dict(step=key[0],camera=key[1],rgb_sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        transitions.append(dict(first_round=first['round'],next_round=second['round'],
            reviewed_action=directive.get('action'),
            physical_acquisition_after_review=directive.get('action')=='acquire' and gained and bool(consumed_files),
            new_calibrated_RGB_consumed=consumed_files,
            same_evidence_edit=directive.get('action')=='edit' and same,
            asset_changed=bool(before and after) and before!=after,before_sha256=before,after_sha256=after))
    acquired=any(r['physical_acquisition_after_review'] for r in transitions)
    edited=any(r['same_evidence_edit'] and r['asset_changed'] for r in transitions)
    status='interrupted' if interruption.get('state')=='interrupted' else metadata.get('episode_status','running')
    review_finished=metadata.get('model_review_finished') is True and status!='interrupted'
    report=dict(episode_status=status,failure_reason=interruption.get('reason') if status=='interrupted' else metadata.get('failure_reason'),
        action_API_calls=metadata.get('action_API_calls'),model_rounds=len(history),
        reviewed_acquisition_and_remodel_executed=acquired,same_evidence_edit_executed=edited,
        model_review_finished=review_finished,transitions=transitions,
        complete_cycle_executed=bool(acquired and edited and review_finished and status=='completed'),
        independent_complete_asset_accepted=metadata.get('full_asset_accepted') is True,
        GT_read=False,API_calls=0,
        scope='Execution evidence only: review-directed new physical RGB must occur in later calibrated model inputs and retained raw records. Edit detection uses geometry, texture pixels and portable materials, ignoring Blender save bytes. Changed content is not proof the repair is correct. Model completion and independent whole-asset acceptance remain separate.')
    (run/'cycle_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    audit(p.parse_args().run)
