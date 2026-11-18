"""Compose synchronized offline asset renders, labels and local closeups."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as imageio


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    a=p.parse_args();cfg=json.loads(a.config.read_text());out=Path(cfg['output'])
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    title_font=ImageFont.truetype(font,27);label_font=ImageFont.truetype(font,23)
    small_font=ImageFont.truetype(font,18);width=512*len(cfg['assets']);height=704
    video=out/cfg.get('video_filename','teddy_single_vs_multi.mp4')
    segments=[('正面：统一相机、比例和原始颜色','front',None,4)]
    segments += [('整圈观察：注意侧面衔接和未观测区域',f'turn_{i:02}',None,.25) for i in range(36)]
    segments += [('背面：检查覆盖与毛纹','back',None,4),
        ('嘴部近照：相同裁剪区域','front',(580,360,850,600),4),
        ('头部侧面近照：相同裁剪区域','side',(550,200,1000,700),4),
        ('背部近照：相同裁剪区域','back',(650,530,1000,930),4),
        ('灰模正面：剥离贴图检查几何','gray_front',None,3),
        ('灰模侧面：检查厚度和轮廓','gray_side',None,3),
        ('灰模背面：检查未见表面','gray_back',None,3)]
    cache={};sheet=[];frame_count=0
    def panel(entry,tag,crop):
        key=(entry['id'],tag,str(crop))
        if key in cache:return cache[key]
        im=Image.open(Path(entry.get('renders',out/entry['id']))/f'{tag}.png').convert('RGBA')
        if tag in ('front','gray_front'):im=im.transpose(Image.Transpose.ROTATE_180)
        if tag in ('side','gray_side'):im=im.transpose(Image.Transpose.ROTATE_90)
        if crop:im=im.crop(crop)
        im.thumbnail((500,500),Image.Resampling.LANCZOS)
        tile=Image.new('RGB',(512,512),'#fafafa');tile.paste(im,((512-im.width)//2,(512-im.height)//2),im)
        cache[key]=tile;return tile
    with imageio.get_writer(video,fps=20,codec='libx264',quality=8,macro_block_size=16) as writer:
        for text,tag,crop,duration in segments:
            im=Image.new('RGB',(width,height),'#edf1f6');draw=ImageDraw.Draw(im)
            draw.text((20,12),text,font=title_font,fill='#152137')
            for j,entry in enumerate(cfg['assets']):
                x=j*512;draw.text((x+12,58),entry['label'],font=label_font,fill='#152137')
                draw.text((x+12,92),entry['detail'],font=small_font,fill='#40516a')
                im.paste(panel(entry,tag,crop),(x,124))
            draw.text((16,646),cfg.get('note','开发诊断；非同预算排名。历史单流继承旧多相机配准；新采集仅启用右腕 RGB-D。'),font=small_font,fill='#303c50')
            draw.text((16,675),cfg.get('footer','所有候选均未通过完整资产验收；参考扫描仅用于独立评价。'),font=small_font,fill='#7f3030')
            for _ in range(round(duration*20)):writer.append_data(np.asarray(im));frame_count+=1
            if not tag.startswith('turn_') or tag=='turn_09':sheet.append(im.resize((width//2,height//2)))
    contact=Image.new('RGB',(width//2,(height//2)*len(sheet)),'white')
    for i,im in enumerate(sheet):contact.paste(im,(0,i*height//2))
    contact.save(out/'contact_sheet.jpg',quality=92)
    reader=imageio.get_reader(video);decoded=sum(1 for _ in reader);reader.close()
    assert decoded==frame_count
    (out/'video_validation.json').write_text(json.dumps(dict(frame_count=frame_count,decoded_frames=decoded,
        fps=20,duration_s=frame_count/20,width=width,height=height,assets=cfg['assets'],
        local_crops_evaluation_only=True,display_rotations_degrees={'front':180,'side':90,'back':0},
        same_display_transform_for_all_assets=True),indent=2,ensure_ascii=False))
    print(video)


if __name__=='__main__':main()
