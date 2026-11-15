"""Append original photographed pixels to unused storage in an existing atlas."""
import hashlib,json
from pathlib import Path
import bpy
import numpy as np
from mathutils import Quaternion
from geometry.native_photo_patch import vacant_atlas_rectangle,supported_photo_faces,sampled_face_visibility
from geometry.model_ray_visibility import ModelRayVisibility


def apply_native_photo_patches(meshes,records,patches,output):
    if not patches:raise ValueError('Native photo transfer needs explicit acquired patches')
    # Preflight all scene mesh UVs, because another object may use this image.
    # Current support is deliberately narrow: one direct original image only.
    all_meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    source=None;nodes=[];spans=[];triangles=[];uvs=[];offset=0
    for obj in all_meshes:
        layer=obj.data.uv_layers.active
        if obj.modifiers or layer is None or not layer.active_render:
            raise ValueError('Native patch requires existing active UVs without modifiers')
        for mat in obj.data.materials:
            if mat is None or not mat.use_nodes:raise ValueError('Need direct image materials')
            out=next((n for n in mat.node_tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
            if out is None or len(out.inputs['Surface'].links)!=1:raise ValueError('Unsupported material')
            shader=out.inputs['Surface'].links[0].from_node
            if shader.type not in ('EMISSION','BSDF_PRINCIPLED'):raise ValueError('Unsupported material')
            base=shader.inputs['Color' if shader.type=='EMISSION' else 'Base Color']
            if len(base.links)!=1:raise ValueError('Need direct image base color')
            tex=base.links[0].from_node
            if (tex.type!='TEX_IMAGE' or base.links[0].from_socket.name!='Color' or tex.image is None
                    or tex.inputs['Vector'].is_linked or tex.interpolation!='Linear'
                    or tex.projection!='FLAT' or tex.extension!='REPEAT'
                    or tex.image.is_float or tex.image.colorspace_settings.name!='sRGB'):
                raise ValueError('Native patch supports direct implicit UV byte images only')
            if source is not None and source!=tex.image:raise ValueError('Need one existing shared atlas')
            source=tex.image
            if tex not in nodes:nodes.append(tex)
        xyz=np.array([obj.matrix_world@v.co for v in obj.data.vertices])
        if any(len(f.vertices)!=3 for f in obj.data.polygons):raise ValueError('Need triangulated geometry')
        faces=np.array([list(f.vertices) for f in obj.data.polygons])
        triangles.append(xyz[faces]);uvs.extend([[layer.data[i].uv[:] for i in f.loop_indices] for f in obj.data.polygons])
        spans.append((obj,offset,offset+len(faces)));offset+=len(faces)
    if source is None or source.size[0]!=source.size[1] or source.size[0]>8192:
        raise ValueError('Need a square existing atlas within the 8192 limit')
    size=source.size[0];uvs=np.asarray(uvs);original_uv=uvs.copy();triangles=np.concatenate(triangles)
    allowed=np.zeros(len(triangles),bool)
    for obj,start,stop in spans:
        if obj in meshes:allowed[start:stop]=True
    rays=ModelRayVisibility(triangles.reshape(-1,3),np.arange(len(triangles)*3).reshape(-1,3))
    pixels=np.empty(size*size*4,np.float32);source.pixels.foreach_get(pixels);atlas=pixels.reshape(size,size,4)
    reports=[];bary=np.r_[np.eye(3),[[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3,1/3,1/3]]]
    for patch in patches:
        index=patch['observation_index'];rec=records[index]
        from sensing.measurement_validity import depth_pose_rejected
        if depth_pose_rejected(rec) or not rec.get('depth_npy'):
            raise ValueError('Native patch requires registered acquired depth')
        im=bpy.data.images.load(rec['rgb'],check_existing=False);w,h=im.size
        raw=np.empty(w*h*4,np.float32);im.pixels.foreach_get(raw)
        raw=raw.reshape(h,w,4)[::-1]
        depth=np.load(rec['depth_npy']);mask=np.load(rec['mask_npy']).astype(bool)
        if depth.shape!=(h,w) or mask.shape!=(h,w):raise ValueError('Unaligned source RGB-D')
        roi=np.asarray(patch['roi_xyxy_1000'],float)
        if roi.shape!=(4,) or not np.isfinite(roi).all() or (roi<0).any() or (roi>1000).any() or (roi[2:]<=roi[:2]).any():
            raise ValueError('Invalid photo patch rectangle')
        box=roi*[w,h,w,h]/1000;lo=np.floor(box[:2]).astype(int);hi=np.ceil(box[2:]).astype(int)
        tc=np.array(rec['camera_pos_xyz']);to=np.array(rec['object_pos_xyz'])
        rc=np.array(Quaternion(rec['camera_quat_wxyz']).to_matrix());ro=np.array(Quaternion(rec['object_quat_wxyz']).to_matrix())
        from geometry.native_photo_patch import restore_local_measured_mask
        object_from_camera=np.eye(4);object_from_camera[:3,:3]=ro.T@rc;object_from_camera[:3,3]=(tc-to)@ro
        robot=None
        if rec.get('robot_grippers'):
            from geometry.robot_visibility import GripperVisibility
            robot=GripperVisibility(rec)
        mask,mask_repair=restore_local_measured_mask(mask,depth,[*lo.tolist(),*hi.tolist()],rec['intrinsics'],
            object_from_camera,rays.first_hit_distance,
            (lambda points:robot.unoccluded(tc,points@ro.T+to)) if robot is not None else None)
        np.save(Path(output)/f'patch_{index}_measured_mask.npy',mask)
        interior=mask.copy();interior[1:]&=mask[:-1];interior[:-1]&=mask[1:]
        interior[:,1:]&=mask[:,:-1];interior[:,:-1]&=mask[:,1:]
        camera_triangles=(triangles@ro.T+to-tc)@rc
        eligible,projection,diagnostic=supported_photo_faces(camera_triangles,rec['intrinsics'],depth,interior,box,
            return_diagnostics=True)
        diagnostic['outside_requested_objects']=int((eligible&~allowed).sum())
        eligible&=allowed
        ids=np.flatnonzero(eligible);points=np.einsum('ki,fij->fkj',bary,triangles[ids])
        visible,ray_diagnostic=sampled_face_visibility(rays,(tc-to)@ro,triangles[ids],bary)
        diagnostic['numerical_ray_retry']=ray_diagnostic
        diagnostic['self_visibility_rejected']=int((~visible).sum())
        diagnostic['robot_visibility_rejected']=0
        if rec.get('robot_grippers') and len(ids):
            from geometry.robot_visibility import GripperVisibility
            robot=GripperVisibility(rec)
            robot_visible=robot.unoccluded(tc,points.reshape(-1,3)@ro.T+to).reshape(-1,len(bary)).all(1)
            diagnostic['robot_visibility_rejected']=int((visible&~robot_visible).sum())
            visible&=robot_visible
        ids=ids[visible]
        row=dict(observation_index=index,selected_faces=len(ids),source_rgb_sha256=hashlib.sha256(Path(rec['rgb']).read_bytes()).hexdigest(),
            raw_crop_xyxy=[*lo.tolist(),*hi.tolist()],support_diagnostics=diagnostic,local_mask_repair=mask_repair)
        if len(ids):
            crop=raw[lo[1]:hi[1],lo[0]:hi[0]][::-1]
            x,y=vacant_atlas_rectangle(uvs,size,[crop.shape[1],crop.shape[0]])
            # Copy source pixels without interpolation; the texture sampler is
            # still linear at render time. Unused guards replicate crop edges.
            padded=np.pad(crop,((8,8),(8,8),(0,0)),mode='edge')
            atlas[y-8:y+crop.shape[0]+8,x-8:x+crop.shape[1]+8]=padded
            coords=projection[ids].copy();coords[:,:,0]=x+coords[:,:,0]-lo[0]+.5
            coords[:,:,1]=y+hi[1]-.5-coords[:,:,1]
            uvs[ids]=coords/size;row['atlas_origin_xy']=[x,y]
        reports.append(row)
        bpy.data.images.remove(im)
    if not any(r['selected_faces'] for r in reports):
        raise ValueError('No fully supported triangles; retain prior appearance and inspect correspondence or acquire another view')
    # Commit only after every patch passed storage and measurement preflight.
    target=source.copy();target.name='NativePhotoPatchAtlas';target.pixels.foreach_set(pixels)
    target.filepath_raw=str(Path(output)/'texture.png');target.file_format='PNG';target.save();target.pack()
    for tex in nodes:tex.image=target
    for obj,start,stop in spans:
        layer=obj.data.uv_layers.active
        for fid in np.flatnonzero(np.any(uvs[start:stop]!=original_uv[start:stop],axis=(1,2))):
            for loop,coord in zip(obj.data.polygons[int(fid)].loop_indices,uvs[start+fid]):layer.data[loop].uv=coord
    report=dict(mode='original_photo_pixels_in_unused_existing_atlas',patches=reports,texture_size=size,
        geometry_modified=False,existing_used_pixels_resampled=False,source_pixels_resampled=False,
        GT_read=False,quality_accepted=False,
        scope='Explicit Agent-selected RGB-D patch. Every bilinear filter pixel touched by the projected triangle and allowed warp must have measured depth/mask support; sampled self/robot visibility and bounded perspective distortion also required. Prior used UV storage protected. Rendering still filters pixels; this is reused-photo correspondence, not intrinsic material or independent quality acceptance.')
    (Path(output)/'texture_report.json').write_text(json.dumps(report,indent=2))
    return report
