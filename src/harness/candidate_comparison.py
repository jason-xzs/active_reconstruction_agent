"""Compare completed hypotheses against identical raw observations, without GT."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from sensing.uncalibrated_input import load_pose_free


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(record):return {k:v for k,v in record.items() if k not in ('mask_npy','mask_source')}


def source_packet(asset):
    asset=Path(asset);path=asset/'source_inputs.json';report=json.loads((asset/'report.json').read_text())
    if not path.is_file() or sha(path)!=report['input_manifest_sha256']:
        raise ValueError('Candidate requires its exact retained source input manifest')
    if report.get('camera_extrinsics_supplied') or report.get('GT_used'):
        raise ValueError('Candidate comparison requires observation-estimated poses, without GT')
    records=load_pose_free(path)['records']
    if len(records)!=len(report['T_reference_camera']):raise ValueError('Candidate pose count differs from its source records')
    return records,report


def paired_metrics(source,depth,masks,renders,render_depths):
    """Mask edits cannot change the evaluation pixels between candidates."""
    valid=np.isfinite(depth)&(depth>0);common=np.logical_and.reduce(masks)&valid
    disputed=np.logical_or.reduce(masks)&valid&~common
    hits=[np.isfinite(d)&(d>0) for d in render_depths];paired=common&hits[0]&hits[1]
    rows=[]
    for render,rd,hit in zip(renders,render_depths,hits):
        rows.append(dict(common_source_coverage=float((common&hit).sum()/common.sum()) if common.any() else None,
            disputed_mask_coverage=float((disputed&hit).sum()/disputed.sum()) if disputed.any() else None,
            paired_depth_median_mm=float(np.median(abs(rd[paired]-depth[paired]))*1000) if paired.any() else None,
            paired_RGB_MAE_255=float(np.abs(render[paired].astype(float)-source[paired]).mean()) if paired.any() else None))
    return dict(common_source_pixels=int(common.sum()),disputed_mask_pixels=int(disputed.sum()),paired_render_pixels=int(paired.sum()),candidates=rows)


def compare_candidates(first,second,current_inputs,output):
    import open3d as o3d
    assets=[Path(first),Path(second)];output=Path(output);output.mkdir(parents=True,exist_ok=True)
    current=load_pose_free(current_inputs)['records'];packets=[source_packet(p) for p in assets]
    indices=[{r['rgb']:i for i,r in enumerate(rows)} for rows,_ in packets]
    shared=[r for r in current if all(r['rgb'] in index for index in indices)]
    if len(shared)<2:raise ValueError('Need at least two identical raw RGB-D observations to compare candidates')
    scenes=[]
    for asset in assets:
        mesh=o3d.io.read_triangle_mesh(str(asset/'candidate.ply'))
        if not len(mesh.triangles):raise ValueError('Empty candidate mesh')
        scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        colors=np.asarray(mesh.vertex_colors)
        if colors.shape!=np.asarray(mesh.vertices).shape:colors=np.full(np.asarray(mesh.vertices).shape,.55)
        scenes.append((scene,np.asarray(mesh.triangles),colors))
    reviews=[]
    for record in shared:
        rgb=record['rgb'];source=np.asarray(Image.open(rgb).convert('RGB'));depth=np.load(record['depth_npy'])
        masks=[np.load(record['mask_npy']).astype(bool)];renders=[];render_depths=[]
        h,w=depth.shape;fx,fy,cx,cy=record['intrinsics'];k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
        for (records,report),index,(scene,faces,colors) in zip(packets,indices,scenes):
            i=index[rgb];prior=records[i]
            if identity(prior)!=identity(record):raise ValueError('Raw observations or factory intrinsics differ between candidates')
            masks.append(np.load(prior['mask_npy']).astype(bool));t=np.asarray(report['T_reference_camera'][i])
            rays=scene.create_rays_pinhole(k,np.linalg.inv(t),w,h);hit=scene.cast_rays(rays)
            d=hit['t_hit'].numpy();valid=np.isfinite(d);ids=hit['primitive_ids'].numpy()[valid]
            uv=hit['primitive_uvs'].numpy()[valid];weights=np.c_[1-uv.sum(1),uv];render=np.full(source.shape,255,np.uint8)
            render[valid]=np.clip((colors[faces[ids]]*weights[:,:,None]).sum(1)*255,0,255).astype(np.uint8)
            renders.append(render);render_depths.append(d)
        metrics=paired_metrics(source,depth,masks,renders,render_depths)
        region=np.logical_or.reduce(masks)|np.isfinite(render_depths[0])|np.isfinite(render_depths[1]);yy,xx=np.where(region)
        if len(xx):
            pad=max(4,int(max(np.ptp(xx),np.ptp(yy))*.08))
            box=(max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),min(w,int(xx.max())+pad+1),min(h,int(yy.max())+pad+1))
        else:box=(0,0,w,h)
        cw,ch=box[2]-box[0],box[3]-box[1];scale=min(480/cw,480/ch);size=(max(1,round(cw*scale)),max(1,round(ch*scale)))
        sheet=Image.new('RGB',(1512,528),'white');draw=ImageDraw.Draw(sheet)
        for col,(pixels,label) in enumerate(zip([source]+renders,['Original RGB','A: '+assets[0].name,'B: '+assets[1].name])):
            crop=Image.fromarray(pixels).crop(box).resize(size,Image.Resampling.NEAREST)
            sheet.paste(crop,(col*504+(504-size[0])//2,40+(480-size[1])//2));draw.text((col*504+8,8),label,fill='black')
        filename=f'paired_view_{record["id"]:02d}.png';sheet.save(output/filename)
        reviews.append(dict(view_id=record['id'],source_camera=record.get('source_camera'),image=filename,same_source_crop_xyxy=list(box),**metrics))
    def difference(row):
        a,b=row['candidates']
        return abs((a['common_source_coverage'] or 0)-(b['common_source_coverage'] or 0))+abs((a['paired_RGB_MAE_255'] or 0)-(b['paired_RGB_MAE_255'] or 0))/255
    selected=sorted(reviews,key=difference,reverse=True)[:3]
    result=dict(candidates=[dict(label=label,version=p.name,mesh_sha256=sha(p/'candidate.ply'),report_sha256=sha(p/'report.json')) for label,p in zip('AB',assets)],
        current_input_manifest_sha256=sha(current_inputs),views=reviews,shown_view_ids=[r['view_id'] for r in selected],review_images=[r['image'] for r in selected],GT_used=False,
        instruction='A and B use identical original RGB-D, native factory intrinsics and the SAME displayed crop. Each uses its own observation-estimated poses: this compares mesh+pose hypotheses, not independent accuracy. Depth/color errors use the SAME pixels hit by BOTH candidates within all retained masks; inspect coverage separately so deleting a surface cannot silently improve error. Mask-disputed pixels are separate, not automatically object or robot. Original RGB includes them. Read all per-view numbers. There is no automatic winner. Restore a prior candidate only when photo-supported defects improve; keep ambiguity explicit.')
    (output/'comparison.json').write_text(json.dumps(result,indent=2));return result
