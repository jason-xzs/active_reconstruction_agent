"""Package frozen source photos and anonymous existing outputs for human review."""
from _bootstrap import ROOT
import argparse,csv,hashlib,json,random,shutil
from pathlib import Path
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','output','private-map'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    items=json.loads((a.root/'effective10.json').read_text())['objects'];private=[];rows=[];inventory_rows=[];summary=[]
    rng=random.Random(20261120)
    for number,item in enumerate(items,1):
        oid=item['object'];case=out/f'O{number:02d}';case.mkdir();source=a.root/'semantic10'/oid
        inventory=json.loads((source/'inventory/photo_inventory.json').read_text());photo_dir=case/'photos';photo_dir.mkdir()
        cameras=json.loads((source/'source_photos/cameras.json').read_text())['views']
        source_hashes={}
        for view in cameras:
            src=source/'source_photos'/view['image'];dst=photo_dir/f'view_{view["id"]:02d}.png';shutil.copy2(src,dst);source_hashes[dst.name]=hashlib.sha256(dst.read_bytes()).hexdigest()
        (case/'source_inventory.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False))
        for u in inventory['units']:
            inventory_rows.append(dict(object=case.name,unit=u['id'],source_name=u['name'],required=u['required'],
                source_photos_support_unit='',boundary_ambiguity='',reviewer='',notes=''))
        predictions=[('ours',Path(item['semantic_score']))]
        for method in ('viga','procedura'):
            status=a.root/'parts_completed10'/oid/method/'status.json'
            if status.exists():
                record=json.loads(status.read_text())
                if record.get('state')=='completed':predictions.append((method,Path(record['score'])))
        rng.shuffle(predictions);count=0
        for index,(method,score) in enumerate(predictions,1):
            prediction_hash=json.loads(score.read_text())['prediction_sha256']
            candidates=[score.parent.parent/'turntables']
            if method=='ours':candidates.append(source/'ours_review/turntables')
            matches=[q for q in candidates if (q/'manifest.json').exists() and json.loads((q/'manifest.json').read_text()).get('source_mesh_sha256')==prediction_hash]
            if not matches:raise ValueError('No matching frozen render evidence for '+str(score))
            packet=matches[0];manifest=json.loads((packet/'manifest.json').read_text())
            if manifest['evidence_layout']!='independent_geometry_turntable':raise ValueError('Unrecognized render layout')
            target=case/f'M{index:02d}';target.mkdir();groups={}
            for group_index,part in enumerate(manifest['parts'],1):
                gid=f'G{group_index:03d}';groups[gid]=part['name']
                for key,suffix in [('review_image',''),('detail_review_image','_detail')]:
                    src=packet/part[key];im=Image.open(src).convert('RGB')
                    if im.size!=(720,785):raise ValueError('Do not crop an unrecognized evidence layout')
                    # Only the existing textual header is replaced. All geometry
                    # pixels below row 65 are retained byte-for-byte before PNG encoding.
                    before=im.crop((0,65,720,785)).tobytes();draw=ImageDraw.Draw(im);draw.rectangle((0,0,719,64),fill='white')
                    draw.text((10,20),gid,fill='black')
                    assert before==im.crop((0,65,720,785)).tobytes()
                    im.save(target/(gid+suffix+'.png'))
            private.append(dict(object=case.name,source_object=oid,method_label=target.name,method=method,groups=groups,
                source_score=str(score),source_mesh_sha256=manifest['source_mesh_sha256']))
            for unit in inventory['units']:
                if unit['required']:rows.append(dict(object=case.name,output=target.name,unit=unit['id'],
                    matching_groups='',shape_supported='',boundary_coherent='',unrelated_surfaces_excluded='',confidence='',reviewer='',notes=''))
            count+=1
        summary.append(dict(object=case.name,source_photo_sha256=source_hashes,outputs=count,required_units=sum(u['required'] for u in inventory['units'])))
    for name,records in [('inventory_review.csv',inventory_rows),('output_review.csv',rows)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (out/'README.txt').write_text('独立部件复核\n\n先只看每个 O 文件夹中的 photos 和 source_inventory.json，填写 inventory_review.csv；检查预先列出的结构是否确实可见，记录有歧义的边界。再看匿名 M 文件夹，填写 output_review.csv。G 图红色是当前分组，灰色是其他表面；detail 为局部放大。matching_groups 可填多个 G 编号或 none；三个判断项填 yes / no / uncertain，置信度填 high / medium / low。不要从模型名称或已有评分猜结论。\n\n这些是原有输出的几何图片，未重新生成资产。方法名称、原分组名称和模型评分已隐藏。纹理未用于这份几何与部件对应复核。只看图片不能验证实际编辑执行，后者由绑定到原资产的编辑实验另行核对。表格目前全部留空；准备材料不代表人工复核完成。\n',encoding='utf-8')
    report=dict(state='prepared',objects=len(summary),outputs=len(private),required_output_judgments=len(rows),
        human_review_complete=False,model_calls=0,method_scores_disclosed=False,geometry_pixels_preserved=True,objects_detail=summary)
    (out/'manifest.json').write_text(json.dumps(report,indent=2));a.private_map.parent.mkdir(parents=True,exist_ok=True);a.private_map.write_text(json.dumps(private,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='objects_detail'}))


if __name__=='__main__':main()
