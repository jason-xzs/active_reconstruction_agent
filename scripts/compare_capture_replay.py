"""Export every acquired/rendered pair in its saved calibrated image frame.

Photos already used for reconstruction: replay consistency, not a held-out
benchmark, new capture, albedo test or automatic asset acceptance.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import html
import json
from pathlib import Path
from PIL import Image,ImageDraw


def white_rgb(path):
    im=Image.open(path).convert('RGBA');canvas=Image.new('RGBA',im.size,'white')
    return Image.alpha_composite(canvas,im).convert('RGB')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source=a.asset.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((source/'metadata.json').read_text())
    cal=json.loads((source/'inputs/cameras.json').read_text());execution=meta['accepted_execution']
    records=[];thumbs=[]
    for view in cal['views']:
        photo=source/'inputs'/view['image'];render=source/'renders'/str(execution)/f"view_{view['id']}.png"
        left,right=white_rgb(photo),white_rgb(render)
        if left.size!=right.size:raise ValueError('Saved photograph/render frames differ')
        width,height=left.size;pair=Image.new('RGB',(2*width,height+28),'white')
        pair.paste(left,(0,28));pair.paste(right,(width,28));draw=ImageDraw.Draw(pair)
        draw.text((5,5),f"Acquired RGB crop | view {view['id']} / {view.get('phase')}",fill='black')
        draw.text((width+5,5),f'Accepted reconstruction | execution {execution}',fill='black')
        filename=f"view_{view['id']}_pair.png";pair.save(out/filename)
        records.append(dict(view_id=view['id'],capture_step=view['capture_index'],camera=view['source_camera'],
            phase=view.get('phase'),comparison=filename,source_photo=str(photo),source_render=str(render),
            photo_sha256=hashlib.sha256(photo.read_bytes()).hexdigest(),render_sha256=hashlib.sha256(render.read_bytes()).hexdigest()))
        pair.thumbnail((640,340),Image.Resampling.LANCZOS);thumbs.append(pair)
    rows=(len(thumbs)+1)//2;sheet=Image.new('RGB',(1280,340*rows),'white')
    for i,im in enumerate(thumbs):sheet.paste(im,((i%2)*640,(i//2)*340))
    sheet.save(out/'all_views.jpg',quality=95)
    (out/'protocol.json').write_text(json.dumps(dict(source=str(source),accepted_execution=execution,views=records,
        geometry_acceptable_by_model=meta.get('visible_geometry_acceptable'),
        GT_read=False,API_calls=0,photometric_alignment=False,quality_accepted=False,scope=__doc__),indent=2))
    page='<!doctype html><meta charset="utf-8"><title>采集光照下的重放对照</title><style>body{font:16px system-ui;max-width:1400px;margin:24px auto}img{max-width:100%}figure{margin:24px 0}</style>'
    page+='<h1>采集照片与同标定视角的重建</h1><p>左：实验实际使用的照片裁剪及预测前景；右：已接受候选。点击查看原分辨率。未做亮度配准。照片已经参与重建，这不是留出测试或换光照测试，也不是完整资产通过证明。</p>'
    page+='<p><a href="protocol.json">相机帧、执行版本与哈希</a></p>'
    for row in records:
        name=html.escape(row['comparison']);page+=f'<figure><a href="{name}"><img src="{name}" loading="lazy"></a><figcaption>view {row["view_id"]} · step {row["capture_step"]} · {html.escape(str(row["phase"]))}</figcaption></figure>'
    (out/'index.html').write_text(page);print(json.dumps(dict(output=str(out),views=len(records),accepted_execution=execution)))


if __name__=='__main__':main()
