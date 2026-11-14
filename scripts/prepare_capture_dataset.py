"""Publish reusable native observations, exact-content storage, and a local photo gallery."""
from _bootstrap import ROOT
import argparse,hashlib,html,json,os,re,shutil
from collections import Counter
from pathlib import Path
from PIL import Image,ImageOps
from runtime.result_paths import resolve_artifact,resolve_record_paths


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare(source,name,base=ROOT/'data'):
    source=resolve_artifact(source);base=Path(base).resolve();out=base/'captures'/name
    out.mkdir(parents=True,exist_ok=False);(out/'preview').mkdir();(out/'rgb').mkdir()
    file=resolve_artifact(source/'observations.jsonl')
    if not file.exists():file=source/'observations.json'
    rows=([json.loads(x) for x in file.read_text().splitlines() if x.strip()] if file.suffix=='.jsonl' else json.loads(file.read_text()))
    original=json.loads((source/'metadata.json').read_text()) if (source/'metadata.json').is_file() else {}
    blobs=base/'blobs';blobs.mkdir(exist_ok=True);manifest=[];entries=[];prepared=[];unique={};cards=[]
    for i,r in enumerate(rows):
        row=resolve_record_paths(r,file.parent)
        for key in ('rgb','depth_npy','mask_npy'):
            if not row.get(key):continue
            p=Path(row[key]);sha=digest(p);dst=blobs/(sha+p.suffix.lower())
            if dst.exists():
                if digest(dst)!=sha:raise ValueError('Existing blob corrupted: '+str(dst))
            else:
                try:os.link(p,dst)
                except OSError:shutil.copy2(p,dst)
            unique[str(dst)]=p.stat().st_size
            if key=='rgb':
                camera=re.sub(r'[^a-zA-Z0-9_-]','_',str(r.get('camera','camera')))
                alias=out/'rgb'/f'{i:04d}_{camera}{p.suffix.lower()}'
                try:os.link(dst,alias)
                except OSError:shutil.copy2(dst,alias)
                row[key]=str(alias.relative_to(out))
            else:row[key]=os.path.relpath(dst,out)
            manifest.append({'record':i,'field':key,'original':str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),'file':row[key],'sha256':sha,'bytes':p.stat().st_size})
        if row.get('surface_illumination'):
            # Preserve the audit reference, but do not silently normalize sensor RGB.
            row['surface_illumination_reference']=row.pop('surface_illumination')
        row['dataset_record_id']=i;prepared.append(row)
        rgb=out/row['rgb'];im=Image.open(rgb).convert('RGB');im.thumbnail((256,256));thumb=f'preview/{i:04d}.jpg';im.save(out/thumb,quality=85)
        label=f"{i:03d} · {r.get('camera','?')} · {r.get('phase','?')} · step {r.get('step','?')}"
        extra=''.join(f'<a href="{html.escape(row[k])}">{title}</a>' for k,title in [('depth_npy','Depth .npy'),('mask_npy','Mask .npy')] if row.get(k))
        cards.append(f'<article data-camera="{html.escape(r.get("camera",""))}"><a href="{html.escape(row["rgb"])}"><img loading="lazy" src="{thumb}"></a><p>{html.escape(label)}</p><nav><a href="{html.escape(row["rgb"])}">Native RGB</a>{extra}</nav></article>')
    (out/'observations.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in prepared))
    cameras=Counter(r.get('camera','unknown') for r in rows)
    manifest_data={'name':name,'source':str(source),'source_manifest':str(file),'source_manifest_sha256':digest(file),'records':len(rows),'cameras':dict(cameras),'object':original.get('object','teddy' if 'teddy' in name else 'unknown'),'storage':'Content-addressed native bytes. Same-filesystem hard links where possible; do not edit blobs in place. No RGB resizing in reconstruction inputs. Thumbnails are display only.','source_provenance':{k:original.get(k) for k in ('sensor_mode','oracle_attachment','robot_reexecuted','new_agent_episode')},'files':manifest,'unique_referenced_bytes':sum(unique.values()),'GT_mesh_included':False}
    (out/'manifest.json').write_text(json.dumps(manifest_data,ensure_ascii=False,indent=2)+'\n')
    (out/'metadata.json').write_text(json.dumps({'object':manifest_data['object'],'sensor_mode':original.get('sensor_mode','rgbd'),'episode_status':'completed','framework':'Frozen acquired observations','capture_source':str(source),'new_robot_episode':False,'dataset_only':True,
        'source_episode_status':original.get('source_episode_status',original.get('episode_status')),
        'source_grasp_success':original.get('source_grasp_success',original.get('grasp_success')),
        'source_full_asset_accepted':original.get('source_full_asset_accepted',original.get('full_asset_accepted')),
        'source_policy':original.get('source_policy',original.get('policy')),
        'status_scope':'completed describes packaging; see source_episode_status for robot task outcome'},indent=2))
    (out/'status.json').write_text('{"state":"completed","scope":"Frozen data package; no robot executed"}\n')
    options=''.join(f'<option>{html.escape(c)}</option>' for c in cameras)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Capture gallery</title><style>body{font:15px system-ui;background:#f6f7f9;color:#17212d;max-width:1300px;margin:32px auto;padding:0 20px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}article{background:white;border:1px solid #dae0e7;border-radius:12px;padding:14px}img{width:100%;height:240px;object-fit:contain}nav{display:flex;gap:12px;font-size:12px}a{color:#275dad}select{padding:8px;margin-bottom:20px}</style>'''
    page+=f'<h1>{html.escape(name)}</h1><p>{len(rows)} original observations · RGB / depth / masks / calibrated poses · <a href="manifest.json">Provenance</a> · <a href="observations.jsonl">Calibration & records</a></p><select id="camera"><option>All cameras</option>{options}</select><main>'+''.join(cards)+'</main><script>document.querySelector("select").onchange=e=>document.querySelectorAll("article").forEach(a=>a.hidden=e.target.value!=="All cameras"&&a.dataset.camera!==e.target.value)</script></html>'
    (out/'index.html').write_text(page)
    return {'name':name,'path':str(out.relative_to(base)),'records':len(rows),'cameras':dict(cameras),'object':manifest_data['object'],'manifest_sha256':digest(out/'manifest.json')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--name',required=True);a=p.parse_args()
    if not a.name.replace('_','').replace('-','').isalnum():p.error('Use a plain dataset name')
    entry=prepare(a.source,a.name);path=ROOT/'data/catalog.json';catalog=json.loads(path.read_text()) if path.exists() else {'collections':[]}
    catalog['collections'].append(entry);path.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n');print(entry)
if __name__=='__main__':main()
