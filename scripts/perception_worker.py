"""Persistent RGB perception worker. Stdout is a small JSON IPC protocol."""
from _bootstrap import ROOT
import contextlib,json,sys
from pathlib import Path
from sensing.visual_perception import ImagePerception


def main():
    output=Path(sys.argv[1]);mode=sys.argv[2];target=sys.argv[3]
    with contextlib.redirect_stdout(sys.stderr):engine=ImagePerception(output,mode,target)
    print('READY',flush=True)
    for line in sys.stdin:
        try:
            packet=json.loads(line)
            if packet['op']=='close':break
            with contextlib.redirect_stdout(sys.stderr):
                if packet['op']=='unlock':engine.hand_object=None;result={'unlocked':True}
                elif packet['op']=='lock':result=engine.lock(packet['hand_pose'])
                elif packet['op']=='initialize_known_rgb_map':result=engine.initialize_known_rgb_map(packet)
                elif packet['op']=='initialize_known_depth_map':result=engine.initialize_known_depth_map(packet)
                elif packet['op']=='set_known_map_attachment':result=engine.set_known_map_attachment(packet)
                elif packet['op']=='register_known_rgb_map':result=engine.register_known_rgb_map(packet)
                else:result=engine.update(packet)
            print('RESULT '+json.dumps(result),flush=True)
        except Exception as exc:
            # Never print provider error bodies/headers or credential objects.
            import traceback
            frames=[{'file':f.filename,'line':f.lineno,'function':f.name}
                for f in traceback.extract_tb(exc.__traceback__)]
            print(json.dumps({'error_type':type(exc).__name__,'source_locations':frames}),file=sys.stderr,flush=True)
            if isinstance(exc,ValueError):print('Geometry/data validation: '+str(exc)[:200],file=sys.stderr,flush=True)
            print('ERROR '+type(exc).__name__,flush=True)


if __name__=='__main__':main()
