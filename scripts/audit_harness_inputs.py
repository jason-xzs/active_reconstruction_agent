"""Expose actual acquired photos and native pixel support without API calls."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def audit(run,version):
    asset=run/'harness_assets'/version
    cal=json.loads((asset/'inputs/cameras.json').read_text())
    review=run/'review';review.mkdir(exist_ok=True)
    destination=review/'input_photos';destination.mkdir(exist_ok=True)
    rows=[]
    sheet=Image.new('RGB',(1280,320*((len(cal['views'])+3)//4)),'white')
    draw=ImageDraw.Draw(sheet)
    for i,view in enumerate(cal['views']):
        path=asset/'inputs'/view['image'];photo=Image.open(path).convert('RGB')
        mask=np.asarray(Image.open(asset/'inputs'/view['mask']).convert('L'))>0
        y,x=np.where(mask)
        box=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1] if len(x) else [0,0,photo.width,photo.height]
        size=[box[2]-box[0],box[3]-box[1]]
        rows.append({'review_id':view['id'],'camera':view['source_camera'],'step':view['source_step'],
                     'image_pixels':list(photo.size),'foreground_bbox_pixels':box,
                     'foreground_size_pixels':size,'native_source':str(path)})
        crop=photo.crop(box);scale=min(280/crop.width,260/crop.height)
        crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))))
        cx=(i%4)*320;cy=(i//4)*320
        sheet.paste(crop,(cx+(320-crop.width)//2,cy+45))
        draw.text((cx+5,cy+5),f"{i} {view['source_camera']} step {view['source_step']}",fill='black')
        draw.text((cx+5,cy+23),f"native object: {size[0]} x {size[1]} px",fill='black')
    records=[json.loads(line) for line in (run/'observations.jsonl').read_text().splitlines() if line.strip()]
    linked=[]
    for i,record in enumerate(records):
        path=Path(record['rgb']);path=path if path.is_absolute() else run/path
        target=destination/f"{i:03d}_{record['camera']}_step{record['step']}{path.suffix}"
        if not target.exists():target.symlink_to(path)
        linked.append({'file':target.name,'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                       'camera':record['camera'],'step':record['step']})
    (destination/'manifest.json').write_text(json.dumps({'registered_records':len(records),'views':linked},indent=2))
    sheet.save(review/'input_photo_sheet.jpg')
    fusion=asset/'fusion.json'
    report={'review_views':rows,'registered_records':len(records),'texture_color_observations':len(cal.get('color_observations',[])),
            'fusion_input_records':len(json.loads(fusion.read_text())['input_records']) if fusion.exists() else None,
            'interpretation':'Enlarged crops are for display only. Original foreground pixel dimensions are reported. Upscaling cannot restore missing detail; this audit does not certify pose or visibility.',
            'API_calls':0}
    (review/'input_quality_audit.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--version',required=True)
    args=parser.parse_args();result=audit(args.run.resolve(),args.version)
    print(json.dumps({'native_foreground_sizes':[(row['camera'],row['foreground_size_pixels']) for row in result['review_views']],
                      'registered_records':result['registered_records']}))
