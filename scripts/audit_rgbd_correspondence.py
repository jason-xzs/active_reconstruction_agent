"""Audit cross-frame RGB feature/depth projection consistency, without GT.

Mutual SIFT ratio matches are hypotheses; residuals mix pose, depth and matching
errors. They are not a registration certificate or a reason to alter calibration.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from sensing.vision_geometry import transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(s) for s in a.observations.read_text().splitlines() if s.strip()]
    sift=cv2.SIFT_create(nfeatures=1600);matcher=cv2.BFMatcher();views=[]
    for row in rows:
        rgb=cv2.imread(row['rgb']);mask=np.load(row['mask_npy']).astype(np.uint8)*255
        mask=cv2.erode(mask,np.ones((3,3),np.uint8))
        kp,desc=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),mask)
        uv=np.array([k.pt for k in kp],float).reshape(-1,2)
        local=np.linalg.inv(transform(row['object_pos_xyz'],row['object_quat_wxyz'])) @ transform(row['camera_pos_xyz'],row['camera_quat_wxyz'])
        views.append(dict(uv=uv,desc=desc,depth=np.load(row['depth_npy']),mask=mask,local=local))
    def ratio(d0,d1):
        return {x[0].queryIdx:x[0].trainIdx for x in matcher.knnMatch(d0,d1,k=2) if len(x)==2 and x[0].distance<.7*x[1].distance}
    def project_matches(v0,v1,r0,r1,ids0,ids1):
        uv=v0['uv'][ids0];xy=uv.round().astype(int);z=v0['depth'][xy[:,1],xy[:,0]]
        k=np.array(r0['intrinsics']);xyz=np.c_[(uv-k[2:])/k[:2]*z[:,None],z]
        obj=xyz@v0['local'][:3,:3].T+v0['local'][:3,3]
        pc=(obj-v1['local'][:3,3])@v1['local'][:3,:3]
        k1=np.array(r1['intrinsics']);target=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)*k1[:2]+k1[2:]
        valid=np.isfinite(z)&(z>.03)&(pc[:,2]>.03)
        error=np.linalg.norm(target-v1['uv'][ids1],axis=1)
        return error,valid
    pairs=[]
    for i in range(len(rows)):
        for j in range(i):
            v0,v1=views[j],views[i];c0=v0['local'][:3,3];c1=v1['local'][:3,3]
            angle=np.degrees(np.arccos(np.clip(c0@c1/(np.linalg.norm(c0)*np.linalg.norm(c1)),-1,1)))
            if angle>65 or any(v['desc'] is None or len(v['desc'])<2 for v in (v0,v1)):continue
            fw,bw=ratio(v0['desc'],v1['desc']),ratio(v1['desc'],v0['desc'])
            matches=[(u,v) for u,v in fw.items() if bw.get(v)==u]
            if len(matches)<12:continue
            ii,jj=np.array(matches).T
            e0,ok0=project_matches(v0,v1,rows[j],rows[i],ii,jj)
            e1,ok1=project_matches(v1,v0,rows[i],rows[j],jj,ii)
            ok=ok0&ok1;e=(e0[ok]+e1[ok])/2
            if len(e)<12:continue
            pairs.append(dict(first_index=j,second_index=i,first_step=rows[j]['step'],second_step=rows[i]['step'],
                phases=[rows[j].get('phase'),rows[i].get('phase')],angle_deg=float(angle),mutual_matches=len(matches),
                measured_matches=len(e),median_symmetric_pixel_error=float(np.median(e)),
                p90_symmetric_pixel_error=float(np.quantile(e,.9)),within_2px_fraction=float((e<=2).mean()),
                within_5px_fraction=float((e<=5).mean())))
    report=dict(observations_sha256=hashlib.sha256(a.observations.read_bytes()).hexdigest(),
        RGB_sha256=[hashlib.sha256(Path(r['rgb']).read_bytes()).hexdigest() for r in rows],
        protocol=dict(sift_features=1600,mutual_ratio=.7,maximum_direction_difference_deg=65,minimum_measured_matches=12),
        pairs=pairs,GT_read=False,API_calls=0,calibration_modified=False,
        scope=__doc__)
    (a.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(pairs=len(pairs),pair_median_pixel_error_median=float(np.median([r['median_symmetric_pixel_error'] for r in pairs])) if pairs else None)))


if __name__=='__main__':main()
