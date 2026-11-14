"""Select acquired stereo groups, retaining clean calibrated reference anchors."""
import numpy as np
from scipy.spatial.transform import Rotation


def select_overlap_groups(candidates,anchors,limit,priority_indices=()):
    if len(candidates)<=limit:return list(range(len(candidates)))
    positions=np.array([t[:3,3] for _,_,t in candidates])
    distances=np.linalg.norm(positions,axis=1)
    directions=positions/distances[:,None]
    features=np.c_[directions,.25*np.log(distances)]
    selected=list(anchors[:limit]) or [0]
    for index in priority_indices:
        if index not in selected and len(selected)<limit:selected.append(index)
    object_rotations=[Rotation.from_quat(np.array(r['object_quat_wxyz'])[[1,2,3,0]]) for r,_,_ in candidates]
    while len(selected)<limit:
        separation=np.linalg.norm(features[:,None]-features[selected][None],axis=2).min(axis=1)
        separation[selected]=-1
        seed=int(separation.argmax());selected.append(seed)
        angles=np.degrees(np.arccos(np.clip(directions@directions[seed],-1,1)))
        # A new direction needs neighboring observations, not another isolated
        # farthest view. Favor useful parallax under similar holding rotation.
        nearby=[j for j in range(len(candidates)) if j not in selected and angles[j]<=40 and np.linalg.norm(positions[j]-positions[seed])>=.003]
        def score(j):
            rotation=np.degrees((object_rotations[j].inv()*object_rotations[seed]).magnitude())
            return abs(angles[j]-12)/30+min(rotation/30,3)+abs(np.log(distances[j]/distances[seed]))
        group=[seed]
        for j in sorted(nearby,key=score):
            # Two almost identical neighbors provide only one useful baseline.
            # Dense stereo needs agreement from genuinely separated directions.
            separation_deg=np.degrees(np.arccos(np.clip(directions[group]@directions[j],-1,1)))
            if np.min(separation_deg)<2:continue
            if len(selected)<limit:selected.append(j);group.append(j)
            if len(group)>=3 or len(selected)>=limit:break
    return sorted(selected)
