import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from runtime.observation_roles import assign_camera_roles,reconstruction_records
from policy.online_reconstruction import pending_measurements
from reconstruction import load_observations


def test_manipulation_camera_never_triggers_modeling_or_enters_reconstruction(tmp_path):
    original=[dict(step=1,camera=c) for c in ['top','wrist_left','wrist_right']]
    routed=assign_camera_roles(original,['top','wrist_right'])
    assert all('camera_role' not in r for r in original)
    assert [r['camera'] for r in reconstruction_records(routed)]==['top','wrist_right']
    assert not pending_measurements([],[],[routed[1]])
    p=tmp_path/'observations.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in routed))
    assert len(load_observations(p))==2
    assert len(load_observations(p,include_manipulation_only=True))==3


def test_unlabelled_legacy_inputs_are_not_silently_reinterpreted():
    rows=[dict(camera='wrist_left',step=1)]
    assert reconstruction_records(rows)==rows


def test_top_image_in_manipulation_frame_is_not_reconstruction_evidence(tmp_path):
    rows=assign_camera_roles([dict(camera='top',step=1,perception_context='manipulation'),
        dict(camera='top',step=1,perception_context='reconstruction')],['top','wrist_right'])
    assert reconstruction_records(rows)==[rows[1]]
    path=tmp_path/'observations.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert load_observations(path)==[rows[1]]
