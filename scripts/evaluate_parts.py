"""Frozen assembly part audit. Geometry assignment, no name/color or ICP matching.

Reference files are evaluation-only. Object count alone is not part correctness.
"""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment


def obj_parts(path):
    vertices=[];groups={};name='unnamed'
    for line in Path(path).read_text().splitlines():
        row=line.split()
        if not row:continue
        if row[0]=='v':vertices.append([float(x) for x in row[1:4]])
        elif row[0]=='o':
            name=' '.join(row[1:])
            if name in groups:raise ValueError('Repeated OBJ object identity')
        elif row[0]=='f':
            ids=[int(x.split('/')[0]) for x in row[1:]]
            ids=[i-1 if i>0 else len(vertices)+i for i in ids]
            groups.setdefault(name,[]).extend([[ids[0],ids[k],ids[k+1]] for k in range(1,len(ids)-1)])
    parts={}
    for name,faces in groups.items():
        faces=np.asarray(faces);used,inverse=np.unique(faces,return_inverse=True)
        parts[name]=trimesh.Trimesh(np.asarray(vertices)[used],inverse.reshape(-1,3),process=False)
    if not parts:raise ValueError('No separate object geometry')
    return parts


def audit(predicted,reference,samples=512,tolerance_m=.002,minimum_fraction=.8):
    if not predicted or not reference or samples<32 or tolerance_m<=0 or not 0<minimum_fraction<=1:
        raise ValueError('Invalid part audit inputs')
    names=list(predicted);truth=list(reference);table=[]
    ps=[trimesh.sample.sample_surface(predicted[k],samples,seed=3)[0] for k in names]
    rs=[trimesh.sample.sample_surface(reference[k],samples,seed=5)[0] for k in truth]
    for i,name in enumerate(names):
        row=[]
        for j,target in enumerate(truth):
            a=trimesh.proximity.closest_point(reference[target],ps[i])[1]
            b=trimesh.proximity.closest_point(predicted[name],rs[j])[1]
            precision=float((a<=tolerance_m).mean());recall=float((b<=tolerance_m).mean())
            row.append({'symmetric_distance_mm':float((a.mean()+b.mean())*500),
                'precision':precision,'recall':recall,'accepted':min(precision,recall)>=minimum_fraction})
        table.append(row)
    # Maximize valid one-to-one matches first; mean metric distance breaks ties.
    penalty=1000*(max(len(names),len(truth))+1)
    cost=np.array([[min(v['symmetric_distance_mm'],999.)+penalty*(not v['accepted']) for v in row] for row in table])
    pi,ri=linear_sum_assignment(cost);matches=[];accepted=[]
    for i,j in zip(pi,ri):
        entry={'predicted':names[i],'reference':truth[j],**table[i][j]};matches.append(entry)
        if entry['accepted']:accepted.append(entry)
    return {'predicted_parts':len(names),'reference_parts':len(truth),'matched_parts':len(accepted),
        'part_precision':len(accepted)/len(names),'part_recall':len(accepted)/len(truth),
        'matches':matches,'unmatched_predictions':[k for k in names if k not in {v['predicted'] for v in accepted}],
        'unmatched_reference':[k for k in truth if k not in {v['reference'] for v in accepted}],
        'tolerance_m':tolerance_m,'minimum_bidirectional_fraction':minimum_fraction,'samples_per_part':samples,
        'GT_evaluation_only':True,'API_calls':0,
        'scope':'Area samples to opposite complete triangles, fixed metric frame, no ICP/rescaling; geometry-only Hungarian correspondence, not semantic labeling or functional mate validation. Thresholds are declared diagnostic settings, not universal quality acceptance.'}


def observed_surface_points(mesh,rays,views,samples=2048,seed=5):
    """Area samples visible in the frozen evaluator cameras; evaluation only."""
    points,face=trimesh.sample.sample_surface(mesh,samples,seed=seed);seen=np.zeros(samples,bool)
    for v in views:
        eye=np.asarray(v['camera_position_object']);pc=(points-eye)@np.asarray(v['camera_rotation_ros_to_object'])
        k=np.asarray(v['intrinsics']);uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k[:2]+k[2:]
        eligible=(pc[:,2]>.005)&(uv[:,0]>=0)&(uv[:,0]<v['width'])&(uv[:,1]>=0)&(uv[:,1]<v['height'])&~seen
        toward=eye-points;toward/=np.maximum(np.linalg.norm(toward,axis=1,keepdims=True),1e-12)
        eligible&=(mesh.face_normals[face]*toward).sum(1)>.1
        ids=np.flatnonzero(eligible);seen[ids]=rays.visible(eye,points[ids])
    return points[seen],float(seen.mean())


def visible_surface_audit(predicted,reference,matches,views,samples=2048,tolerance_m=.002,minimum_fraction=.8,
                          independent_assignment=False):
    """Additional frozen-camera exterior check; complete-surface audit stays intact.

    Visibility is evaluated independently on each complete assembly. Reference
    geometry enters only this offline evaluator, never fitting or acquisition.
    """
    from geometry.model_ray_visibility import ModelRayVisibility
    if not views or samples<32:raise ValueError('Need supplied cameras and at least 32 samples')
    def assembly_rays(parts):
        mesh=trimesh.util.concatenate(list(parts.values()))
        return ModelRayVisibility(mesh.vertices,mesh.faces)
    pr=assembly_rays(predicted);rr=assembly_rays(reference)
    def observed_points(mesh,rays,seed):
        return observed_surface_points(mesh,rays,views,samples,seed)
    predicted_points={name:observed_points(mesh,pr,3) for name,mesh in predicted.items()}
    reference_points={name:observed_points(mesh,rr,5) for name,mesh in reference.items()}
    def compare(name,target):
        pp,pf=predicted_points[name] if name is not None else (np.empty((0,3)),0.)
        rp,rf=reference_points[target] if target is not None else (np.empty((0,3)),0.)
        enough=max(len(pp),len(rp))>=32
        both_supported=min(len(pp),len(rp))>=32
        a=trimesh.proximity.closest_point(reference[target],pp)[1] if len(pp) and target is not None else np.full(len(pp),np.inf)
        b=trimesh.proximity.closest_point(predicted[name],rp)[1] if len(rp) and name is not None else np.full(len(rp),np.inf)
        precision=float((a<=tolerance_m).mean()) if len(a) else None;recall=float((b<=tolerance_m).mean()) if len(b) else None
        return dict(predicted=name,reference=target,predicted_visible_samples=len(pp),reference_visible_samples=len(rp),
            predicted_visible_fraction=pf,reference_visible_fraction=rf,precision=precision,recall=recall,
            symmetric_distance_mm=float((a.mean()+b.mean())*500) if len(a) and len(b) and np.isfinite(a).all() and np.isfinite(b).all() else None,
            enough_visible_evidence=enough,both_surfaces_visible=both_supported,
            accepted=bool(both_supported and min(precision,recall)>=minimum_fraction))
    table={}
    assignments=list(matches)
    if independent_assignment:
        names=list(predicted);truth=list(reference)
        table={(name,target):compare(name,target) for name in names for target in truth}
        penalty=1000*(max(len(names),len(truth))+1)
        cost=np.array([[min(table[name,target]['symmetric_distance_mm']
            if table[name,target]['symmetric_distance_mm'] is not None else 999.,999.)
            +penalty*(not table[name,target]['accepted']) for target in truth] for name in names])
        pi,ri=linear_sum_assignment(cost)
        assignments=[dict(predicted=names[i],reference=truth[j]) for i,j in zip(pi,ri)]
    assigned_predictions={m['predicted'] for m in assignments}
    assigned_reference={m['reference'] for m in assignments}
    assignments.extend(dict(predicted=name,reference=None) for name in predicted
        if name not in assigned_predictions)
    assignments.extend(dict(predicted=None,reference=name) for name in reference
        if name not in assigned_reference)
    result=[]
    for match in assignments:
        name=match['predicted'];target=match['reference']
        result.append(table[name,target] if (name,target) in table else compare(name,target))
    accepted=sum(r['accepted'] for r in result)
    predicted_visible=sum(len(p[0])>=32 for p in predicted_points.values())
    reference_visible=sum(len(p[0])>=32 for p in reference_points.values())
    return dict(matches=result,matched_visible_parts=sum(r['accepted'] for r in result),
        assignment='independent_visible_surface' if independent_assignment else 'inherited_complete_surface',
        visible_predicted_parts=predicted_visible,visible_reference_parts=reference_visible,
        visible_part_precision=accepted/predicted_visible if predicted_visible else None,
        visible_part_recall=accepted/reference_visible if reference_visible else None,
        visible_evaluable_parts=sum(r['enough_visible_evidence'] for r in result),camera_count=len(views),samples_per_part=samples,
        tolerance_m=tolerance_m,minimum_bidirectional_fraction=minimum_fraction,GT_evaluation_only=True,API_calls=0,
        scope='Additional geometrically visible exterior audit in supplied frozen cameras. A part visible in either assembly counts in the denominator; missing or wrongly buried predicted parts fail. Only parts hidden in both assemblies are unassessed. Complete-surface metrics remain reported. No RGB segmentation or sensor-noise certificate.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prediction',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference-frame',type=Path,help='Saved evaluation-only reference_to_reconstruction calibration; no fitting')
    p.add_argument('--visible-from',type=Path,nargs='+',help='Optional frozen calibration files for an additional visible exterior audit; keep full-surface results')
    p.add_argument('--independent-visible-assignment',action='store_true',help='Supplemental visible-surface Hungarian assignment; legacy full-surface correspondence remains the default')
    a=p.parse_args();predicted=obj_parts(a.prediction);reference=obj_parts(a.reference)
    if a.reference_frame:
        matrix=np.asarray(json.loads(a.reference_frame.read_text())['reference_to_reconstruction'])
        for mesh in reference.values():mesh.apply_transform(matrix)
    report=audit(predicted,reference)
    report['input_sha256']={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in (a.prediction,a.reference)}
    if a.reference_frame:report['input_sha256'][str(a.reference_frame)]=hashlib.sha256(a.reference_frame.read_bytes()).hexdigest()
    if a.visible_from:
        views=[v for path in a.visible_from for v in json.loads(path.read_text())['views']]
        report['visible_exterior']=visible_surface_audit(predicted,reference,report['matches'],views,
            independent_assignment=a.independent_visible_assignment)
        report['visibility_calibration_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in a.visible_from}
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('matches','input_sha256')}))
