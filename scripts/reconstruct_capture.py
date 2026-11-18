"""Fuse a completed, registered known-instance capture with its frozen baseline.

No API/GT. This is an offline continuation audit, not a new autonomous episode.
"""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
from sensing.measured_depth import RegisteredDepthKeyframes
from online_model_step import measured_update


def merge_records(base, fresh, acquisition, maximum=18, surface_selected=None):
    selector=RegisteredDepthKeyframes(maximum=len(base)+maximum)
    selector.select(base)  # Seed novelty history, retaining every baseline image.
    selector.maximum=selector.count+maximum
    chosen=selector.select(fresh)
    seen={r['rgb'] for r in base+chosen}
    for r in surface_selected or []:
        if r['rgb'] not in seen:chosen.append(r);seen.add(r['rgb'])
    # Independent executions may reuse the same physical step number. Preserve
    # source indices and assign disjoint reconstruction keys before any lookup.
    offset=max((r['step'] for r in base),default=0)+1
    combined=list(base)
    for r in chosen:
        r=dict(r,acquisition_id=acquisition,source_capture_step=r['step'])
        r['step']+=offset
        if r.get('robot_state_step') is not None:r['robot_state_step']+=offset
        combined.append(r)
    return combined,chosen


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--capture',type=Path,required=True);p.add_argument('--maximum-new-views',type=int,default=18)
    p.add_argument('--surface-selection',action='store_true',help='Also keep measured new surfaces from close-angle views')
    a=p.parse_args();base=a.base.resolve();capture=a.capture.resolve()
    if (capture/'mesh.ply').exists():raise ValueError('Capture already has a reconstruction; preserve it')
    for folder in (base,capture):
        if json.loads((folder/'status.json').read_text())['state']!='completed':raise ValueError('Freeze acquisition before fusion')
    bp=json.loads((base/'protocol.json').read_text());cp=json.loads((capture/'protocol.json').read_text())
    if bp['source']!=cp['source'] or bp['turn_prior_sha256']!=cp['turn_prior_sha256']:
        raise ValueError('Continuations do not declare the same measured instance gauge')
    paths=[base/'observations.jsonl',capture/'registered_observations.jsonl']
    rows=[[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
    surface=[];surface_report=None
    if a.surface_selection:
        from sensing.measured_depth import select_surface_keyframes
        surface,surface_report=select_surface_keyframes(*rows,capture)
    combined,chosen=merge_records(*rows,str(capture),maximum=a.maximum_new_views,surface_selected=surface)
    if not chosen:raise ValueError('No new registered angular/radial views')
    (capture/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in combined))
    protocol={'GT_read':False,'API_calls':0,'base_source':str(base),'base_images':len(rows[0]),
        'new_raw_images':len(rows[1]),'new_selected_images':len(chosen),'combined_images':len(combined),
        'surface_selection':surface_report,'source_sha256':{str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in paths},
        'scope':'Offline accumulated known-instance observations; shared measured gauge declared by acquisition protocol, no fitted alignment. Acquisition IDs/source steps preserved; disjoint reconstruction step keys prevent cross-run collisions. Not a single causal online episode.'}
    (capture/'fusion_protocol.json').write_text(json.dumps(protocol,indent=2))
    measured_update(capture,capture,0)
    path=capture/'metadata.json';meta=json.loads(path.read_text());meta.update(
        mode='offline_known_instance_continuation',robot_reexecuted=True,new_agent_episode=False,
        reconstruction_backend='Measured RGB-D after registered physical continuation')
    # Object identity is inherited, never inferred from evaluation geometry.
    source_meta=json.loads((base/'metadata.json').read_text());meta['object']=source_meta.get('object','unknown')
    path.write_text(json.dumps(meta,indent=2));print(json.dumps(protocol),flush=True)


if __name__=='__main__':main()
