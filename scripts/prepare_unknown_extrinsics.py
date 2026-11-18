"""Replace legacy masks with measured camera-frame plane masks; no pose reads."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from sensing.camera_depth_mask import tabletop_mask


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.inputs.read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if set(data)!={'camera_extrinsics','records'} or data['camera_extrinsics']!='unknown':
        raise ValueError('Use a pose-free manifest')
    records=[];audits=[];sheet=Image.new('RGB',(512,len(data['records'])*280),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(data['records']):
        # Ignore and never open incoming mask files. Only raw depth and factory K.
        mask,audit=tabletop_mask(np.load(r['depth_npy']),r['intrinsics'])
        path=out/f'mask_{i:02d}.npy';np.save(path,mask)
        records.append({k:r[k] for k in ('id','rgb','depth_npy','intrinsics','intrinsics_source')})
        records[-1].update(mask_npy=str(path),mask_source=audit['mask_source']);audits.append(audit)
        rgb=np.array(Image.open(r['rgb']).convert('RGB'))
        for j,im in enumerate((rgb,np.where(mask[...,None],rgb,255))):
            sheet.paste(Image.fromarray(im).resize((256,256)),(j*256,i*280+24))
        draw.text((8,i*280+5),f'View {i}: raw RGB | camera-depth foreground',fill='black')
    (out/'inputs.json').write_text(json.dumps(dict(camera_extrinsics='unknown',records=records),indent=2))
    (out/'mask_provenance.json').write_text(json.dumps(dict(API_calls=0,legacy_masks_read=False,
        camera_extrinsics_read=False,observations=audits),indent=2));sheet.save(out/'mask_review.jpg')
    print(json.dumps(dict(output=str(out),views=len(records),API_calls=0)))


if __name__=='__main__':main()
