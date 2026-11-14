"""Direction-neutral view utilities and angularly diverse proposal selection."""
import numpy as np


def turn_proposals(hints, target_region, budget):
    """Reserve checked paths for the requested missing side, before truncation.

    A large turn is still sampled in small observable steps by the physical
    planner. Cheap direction scores never waive those safety checks.
    """
    if budget < 1:return []
    local=hints.get('local_step_options',[])
    targeted=hints.get('initial_hidden_face_options',[]) if target_region in (
        'initial_minus_z','initial_table_facing_surface') else []
    selected=[];seen=set()
    def take(rows, count):
        for row in rows:
            key=(row['holding_tilt_deg'],row['holding_yaw_deg'])
            if key in seen:continue
            selected.append(row);seen.add(key);count-=1
            if count==0:break
    take(targeted,min(2,budget))
    remaining=budget-len(selected)
    if remaining:take(local,min(max(1,budget//3),remaining))
    remaining=budget-len(selected)
    if remaining:take(hints.get('options',[])+targeted+local,remaining)
    return selected


def repair_priority(candidate,current_evidence,target_region):
    """Measured-state direction objective for an initial missing rear region.

    A bounded bridge toward the requested region has value even when the
    partial generated mesh has no triangles there. This is not expected true
    reconstruction improvement or a general edit-information objective.
    """
    score=float(candidate.get('estimated_information_score',0))
    if target_region not in ('initial_minus_z','initial_table_facing_surface'):return score
    back=float(candidate['view_evidence'].get('back_facing_cosine',-1))
    current=float(current_evidence.get('back_facing_cosine',-1))
    return .6*score+.8*max(0,back-current)+.3*max(0,back)-float(candidate.get('motion_penalty',0))


def novelty(evidence):
    value=evidence.get('nearest_acquired_direction_deg')
    return min(1.,max(0.,float(value if value is not None else 90.))/90.)


def information_score(evidence,partner=0.):
    # No privileged initial -Z face. Rear-area remains diagnostic only.
    # A depth sample already measures metric geometry. Stereo baseline rewards
    # are for RGB correspondence acquisition, not a reason to revisit nearby
    # directions in RGB-D. Registration overlap is checked independently.
    stereo=0. if evidence.get('candidate_sensor_depth_used',evidence.get('sensor_depth_used')) is True else (
        .5*float(evidence.get('predicted_stereo_completion_fraction',0))+.4*partner)
    return (float(evidence.get('predicted_new_model_fraction',0))
        +.5*float(evidence.get('predicted_visible_unrecovered_RGB_fraction',0))
        +stereo+.1*novelty(evidence))


def actual_view_is_useful(actual,requested_back,gain):
    """Measured disocclusion can justify a close-angle RGB-D acquisition."""
    if gain.get('sensor_depth_used') is True and gain.get('status')=='measured_surface_gain':
        return requested_back<=.25 or gain.get('new_initial_back_voxels',0)>=gain.get('minimum_new_surface_voxels',20)
    nearest=actual.get('nearest_acquired_direction_deg')
    return ((nearest is None or nearest>=8) and
            (requested_back<=.25 or actual['back_facing_cosine']>=.15))


def useful_surface_view(evidence,partial_surface=False):
    """An incomplete measured mesh cannot predict its absent rear surface."""
    gain=float(evidence.get('predicted_new_model_fraction',0))+.5*float(evidence.get('predicted_visible_unrecovered_RGB_fraction',0))
    if gain>0:return True
    return bool(partial_surface and evidence.get('registration_bridge_plausible') is True
        and float(evidence.get('nearest_acquired_direction_deg') or 0)>=12.)


def diverse(rows,limit,score_key='score',evidence_key='view_evidence'):
    """Alternate utility and farthest angular direction, retaining distance alternatives.

    This uses only dot products, so rotating the object coordinate convention
    cannot change diversity. Physical feasibility is still checked afterwards.
    """
    remaining=list(rows);selected=[]
    while remaining and len(selected)<limit:
        if not selected or len(selected)%2==0:
            index=max(range(len(remaining)),key=lambda i:remaining[i][score_key])
        else:
            directions=np.asarray([r[evidence_key]['camera_direction_object'] for r in selected])
            def priority(i):
                direction=remaining[i][evidence_key]['camera_direction_object']
                return (1-float(np.max(directions@direction)),remaining[i][score_key])
            index=max(range(len(remaining)),key=priority)
        selected.append(remaining.pop(index))
    return selected
