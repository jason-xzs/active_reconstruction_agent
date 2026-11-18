"""Reproduce and repair a rejected wrist RGB capture without robot motion or GT."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--grounding',required=True,help='Saved grounding JSON basename in source/vision')
    parser.add_argument('--packet',type=Path,help='Original archived observation relative to source/vision; required for a crop-reviewed grounding result')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:2')
    parser.add_argument('--frozen-child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();source=args.source.resolve();output=args.output.resolve()
    if Path(args.grounding).name!=args.grounding:raise ValueError('Grounding basename required')
    if not args.frozen_child:
        output.mkdir(parents=True,exist_ok=False)
        from preflight_runner import snapshot_source
        command=[sys.executable,str(ROOT/'scripts/replay_capture_grounding.py'),'--source',str(source),
                 '--grounding',args.grounding,'--output',str(output),'--device',args.device,'--frozen-child']
        if args.packet:command+=['--packet',str(args.packet)]
        code_root,command=snapshot_source(output,command)
        result=subprocess.run(command,cwd=code_root)
        if result.returncode:(output/'status.json').write_text(json.dumps({'state':'failed','exit_code':result.returncode}))
        return result.returncode
    (output/'status.json').write_text(json.dumps({'state':'running','phase':'same_RGB_capture_prompt_repair'}))
    started=time.monotonic();os.environ['PERCEPTION_DEVICE']=args.device
    from sensing.visual_perception import ImagePerception
    from sensing.capture_mask import rejection_reason
    grounding_path=source/'vision'/args.grounding
    saved=json.loads(grounding_path.read_text())
    if args.packet:
        packet_path=(source/'vision'/args.packet).resolve()
        if not packet_path.is_relative_to((source/'vision').resolve()):raise ValueError('Packet must be inside source/vision')
        packet=json.loads(packet_path.read_text());rows=packet['records']
        if any(r.get('depth_npy') for r in rows):raise ValueError('RGB-only replay requires no sensor depth')
        if {r['camera'] for r in rows}!=set(saved['camera_ids']):raise ValueError('Camera identities disagree')
        recorded=dict(zip(saved['camera_ids'],saved['images']))
        if any(hashlib.sha256(Path(r['rgb']).read_bytes()).digest()!=hashlib.sha256(Path(recorded[r['camera']]).read_bytes()).digest() for r in rows):
            raise ValueError('Packet RGB differs from the cached grounding input')
    else:
        if saved.get('crop_result') is not None:raise ValueError('Crop review requires its original observation packet')
        rows=[{'camera':name,'rgb':path,'step':int(Path(path).stem.split('_')[0])}
              for name,path in zip(saved['camera_ids'],saved['images'])]
    if 'wrist_right' not in saved['camera_ids']:raise ValueError('A right wrist image is required')
    engine=ImagePerception(output,'rgb','the target object identified by the recorded RGB grounding')
    grounding=saved['result']['cameras']
    images=[np.array(Image.open(r['rgb']).convert('RGB'),copy=True) for r in rows]
    masks,scores=map(list,zip(*(engine.segment(r,im,None,grounding[r['camera']]) for r,im in zip(rows,images))))
    index=next(i for i,r in enumerate(rows) if r['camera']=='wrist_right')
    before=masks[index].copy();before_reason=rejection_reason(before)
    masks,scores=engine.repair_capture_grounding(rows,images,None,grounding,masks,scores)
    after=masks[index];np.save(output/'mask_before.npy',before);np.save(output/'mask_after.npy',after)
    panel=Image.new('RGB',(1920,510),'white');draw=ImageDraw.Draw(panel)
    for i,(label,mask) in enumerate((('Original RGB',None),('Before: '+str(before_reason),before),('After: '+str(rejection_reason(after)),after))):
        rgb=images[index].copy()
        if mask is not None:rgb[~mask]=(rgb[~mask]*.12).astype(np.uint8)
        panel.paste(Image.fromarray(rgb).resize((640,480)),(i*640,30));draw.text((i*640+5,8),label,fill='black')
    panel.save(output/'comparison.png')
    report={'state':'completed','source':str(source),'source_grounding':args.grounding,
            'before':{'pixels':int(before.sum()),'rejection_reason':before_reason},
            'after':{'pixels':int(after.sum()),'rejection_reason':rejection_reason(after),'SAM_score':scores[index]},
            'api_calls':engine.calls,'robot_reexecuted':False,'GT_used':False,'sensor_depth_used':False,
            'RGB_sha256':{r['camera']:hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest() for r in rows},
            'grounding_sha256':hashlib.sha256(grounding_path.read_bytes()).hexdigest(),
            'source_packet':str(args.packet) if args.packet else None,
            'source_packet_sha256':hashlib.sha256(packet_path.read_bytes()).hexdigest() if args.packet else None,
            'elapsed_s':time.monotonic()-started,
            'scope':'Same RGB, cached API grounding and original SAM constraints. Bounded one-camera prompt review; recovered segmentation is not a pose, identity or reconstruction accuracy certificate.'}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    (output/'status.json').write_text(json.dumps({'state':'completed'}));print(json.dumps(report),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
