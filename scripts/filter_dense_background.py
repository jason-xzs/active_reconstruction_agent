"""Keep raw SAM masks and prepare an observed-depth plane exclusion variant."""
from _bootstrap import ROOT
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from harness.capture_depth import exclude_background_plane


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();rows=[]
    samples=[[60,700],[940,700],[60,820],[940,820],[60,940],[940,940],[60,980],[940,980]]
    for case in sorted(a.root.resolve().iterdir()):
        if not (case/'segmentation/manifest.json').exists():continue
        native=case/'segmentation/native';out=case/'segmentation/plane_filtered';out.mkdir();(out/'masks').mkdir();(out/'mask_npy').mkdir()
        for name in ['rgb','depth','cam_K.txt']:(out/name).symlink_to(native/name,target_is_directory=name!='cam_K.txt')
        records=json.loads((case/'raw_sensor_inputs.json').read_text())['records'];changes=[];preview=Image.new('RGB',(2048,1024),'white');ids=[0,12,24,35,36,48,60,71]
        for row in records:
            i=row['id'];mask=np.array(Image.open(native/'masks'/f'{i:06d}.png'))>0;temp=out/'mask_npy'/f'{i:06d}.npy';np.save(temp,mask)
            record=dict(row,mask_npy=str(temp));detail=dict(frame=i,retained_original=True)
            try:
                result,evidence=exclude_background_plane(record,samples,.001)
                detail.update(state='filtered',**evidence,retained_original=False)
            except ValueError as exc:
                result=mask;detail.update(state='unchanged',reason=str(exc),removed_pixels=0)
            np.save(temp,result);Image.fromarray(result.astype(np.uint8)*255).save(out/'masks'/f'{i:06d}.png');changes.append(detail)
            if i in ids:
                rgb=np.array(Image.open(row['rgb']).convert('RGB'));rgb[result]=(rgb[result]*.6+np.array([255,30,30])*.4).astype(np.uint8)
                im=Image.fromarray(rgb);ImageDraw.Draw(im).text((10,10),str(i),fill='black');j=ids.index(i);preview.paste(im,((j%4)*512,(j//4)*512))
        preview.save(out/'mask_preview.png');report=dict(object=case.name,state='completed',frames=len(records),samples_1000=samples,
            source='Image-inspected table margins; each frame must independently satisfy outside-mask, valid-depth and plane-residual checks.',
            tolerance_m=.001,GT_used=False,camera_extrinsics_used=False,original_SAM_masks_preserved=True,
            removed_pixels=sum(r['removed_pixels'] for r in changes),filtered_frames=sum(r['state']=='filtered' for r in changes),changes=changes,
            contact_surface_risk='Pixels within 1 mm of the observed table may include object contacts; no full-asset acceptance is implied.',
            purpose='Additional native input variant; no baseline result is available yet')
        (out/'manifest.json').write_text(json.dumps(report,indent=2));rows.append({k:v for k,v in report.items() if k!='changes'});print(json.dumps(rows[-1]))
    (a.root/'plane_filter_summary.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main()
