"""Package existing same-crop photographic comparisons as MP4 and a contact sheet."""
from _bootstrap import ROOT
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio


def main():
    p=argparse.ArgumentParser();p.add_argument('--asset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True);report=json.loads((a.asset/'inspection.json').read_text())
    paths=[a.asset/q for q in report['detail_review_pairs']]
    images=[Image.open(q).convert('RGB') for q in paths]
    writer=imageio.get_writer(a.output/'photo_render_review.mp4',fps=8,codec='libx264',quality=8,macro_block_size=1)
    contact=Image.new('RGB',(1008,528*len(images)),'white')
    for i,img in enumerate(images):
        for _ in range(16):writer.append_data(np.array(img))
        contact.paste(img,(0,i*528))
    writer.close();contact.save(a.output/'photo_render_contact.jpg',quality=93)
    (a.output/'manifest.json').write_text(json.dumps(dict(asset=str(a.asset),source_images=[str(q) for q in paths],
        scope='Acquired photos and estimated-pose renders; same crop and magnification. Not held-out evaluation or independent acceptance.'),indent=2))


if __name__=='__main__':main()
