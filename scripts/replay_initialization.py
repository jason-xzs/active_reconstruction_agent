"""Replay failed RGB initialization groundings, then allow bounded same-frame repair."""
from _bootstrap import ROOT
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--packet',required=True,help='Relative JSON path inside source/vision')
    parser.add_argument('--cached-grounding',nargs='+',required=True,help='Original grounding JSON basenames, in call order')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:2')
    parser.add_argument('--target',default='the target object in the supplied RGB images')
    parser.add_argument('--frozen-child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();source=args.source.resolve();output=args.output.resolve()
    if not args.frozen_child:
        output.mkdir(parents=True,exist_ok=False)
        from preflight_runner import snapshot_source
        command=[sys.executable,str(ROOT/'scripts/replay_initialization.py'),'--source',str(source),
                 '--packet',args.packet,'--cached-grounding',*args.cached_grounding,
                 '--output',str(output),'--device',args.device,'--target',args.target,'--frozen-child']
        code_root,command=snapshot_source(output,command)
        result=subprocess.run(command,cwd=code_root)
        if result.returncode:(output/'status.json').write_text(json.dumps({'state':'failed','exit_code':result.returncode}))
        return result.returncode
    started=time.monotonic();os.environ['PERCEPTION_DEVICE']=args.device
    (output/'status.json').write_text(json.dumps({'state':'running','phase':'same_RGB_initialization_repair'}))
    packet_path=(source/'vision'/args.packet).resolve()
    if not packet_path.is_relative_to((source/'vision').resolve()):raise ValueError('Packet must be inside source vision')
    packet=json.loads(packet_path.read_text())
    if packet.get('phase')!='pregrasp' or not packet.get('initialize') or not packet.get('ground'):
        raise ValueError('An independently grounded RGB initialization packet is required')
    records=packet['records']
    if any(r.get('depth_npy') for r in records):raise ValueError('Depth is forbidden in this replay')
    cached=[];input_hashes={args.packet:hashlib.sha256(packet_path.read_bytes()).hexdigest()}
    for name in args.cached_grounding:
        if Path(name).name!=name:raise ValueError('Grounding basename required')
        path=source/'vision'/name;saved=json.loads(path.read_text())
        if saved['images']!=[r['rgb'] for r in records]:raise ValueError('Cached grounding does not match this packet RGB')
        cached.append(saved['result']['cameras']);input_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    from sensing.visual_perception import ImagePerception
    engine=ImagePerception(output,'rgb',args.target);real_ground=engine.ground;counter=[0]
    def cached_first(rows,**kwargs):
        index=counter[0];counter[0]+=1
        if index<len(cached):engine.calls+=1;return cached[index]
        return real_ground(rows,**kwargs)
    engine.ground=cached_first
    images=[np.array(Image.open(r['rgb']).convert('RGB'),copy=True) for r in records]
    before=[engine.segment(r,im,None,cached[-1].get(r['camera']))[0] for r,im in zip(records,images)]
    result=engine.update(packet)
    after=engine.initial_packets[-1][2] if engine.initial_packets else [np.zeros_like(m) for m in before]
    panel=Image.new('RGB',(1440,390*len(records)),'white');draw=ImageDraw.Draw(panel);counts={}
    for row,(rec,im,old,new) in enumerate(zip(records,images,before,after)):
        name=rec['camera'];counts[name]={'before_pixels':int(old.sum()),'after_pixels':int(new.sum())}
        for col,(label,mask) in enumerate((('RGB',None),('After cached rejected review',old),('After current repair',new))):
            rgb=im.copy()
            if mask is not None:rgb[~mask]=(rgb[~mask]*.12).astype(np.uint8)
            panel.paste(Image.fromarray(rgb).resize((480,360)),(col*480,row*390+30))
            draw.text((col*480+5,row*390+8),name+' | '+label,fill='black')
        np.save(output/(name+'_mask_after.npy'),new)
    panel.save(output/'comparison.png')
    report={'state':'completed','source':str(source),'source_packet':args.packet,
            'cached_grounding':args.cached_grounding,'cached_call_count':min(counter[0],len(cached)),
            'new_API_calls':engine.calls-len(cached),'masks':counts,
            'initialization_result':{k:result.get(k) for k in ['initialized','tracking_valid','needs_additional_view','reason','map_points','learned_anchor_landmarks']},
            'retained_initialization_packets':len(engine.initial_packets),
            'input_sha256':input_hashes,'RGB_sha256':{r['camera']:hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest() for r in records},
            'robot_reexecuted':False,'GT_read':False,'sensor_depth_used':False,'elapsed_s':time.monotonic()-started,
            'scope':'Cached failed visual prompts then bounded live RGB review on the same packet. Initialization/segmentation success is not reconstruction or pose accuracy certification.'}
    (output/'report.json').write_text(json.dumps(report,indent=2));(output/'status.json').write_text(json.dumps({'state':'completed'}))
    print(json.dumps(report),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
