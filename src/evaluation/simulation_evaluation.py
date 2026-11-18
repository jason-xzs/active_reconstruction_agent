"""Write-only simulator reference recorder. Nothing here controls the episode.

This is the ONLY runtime module allowed to read the simulated target pose.
Its files are consumed after acquisition by offline evaluators, not perception,
CaP, VIGA, grasp verification or next-view selection.
"""
import json
from pathlib import Path
import numpy as np
from sensing.vision_geometry import transform


class SimulationEvaluation:
    def __init__(self,body,output,object_name,scale,reference_mesh=None):
        self.body=body;self.output=Path(output);self.directory=self.output/'evaluation';self.directory.mkdir(exist_ok=True)
        self.name=object_name;self.scale=scale;self.reference_mesh=reference_mesh;self.started=False

    def pose(self):
        return transform(self.body.data.root_pos_w[0].detach().cpu().numpy(),self.body.data.root_quat_w[0].detach().cpu().numpy())

    def initialize(self,estimated_frame):
        from evaluation.visualization import load_reference
        reference_to_reconstruction=np.linalg.inv(estimated_frame)@self.pose()
        mesh=load_reference(self.name,self.scale,self.reference_mesh)
        mesh.apply_transform(reference_to_reconstruction);mesh.export(self.output/'gt_mesh.ply')
        (self.directory/'reference_frame.json').write_text(json.dumps({'reference_to_reconstruction':reference_to_reconstruction.tolist(),
            'scope':'Offline evaluation coordinate conversion only. Never passed to perception or an agent.'},indent=2))
        self.started=True

    def record(self,step):
        if getattr(self,'last_recorded_step',None)==step:return
        row={'step':step,'T_world_object':self.pose().tolist()}
        velocity=getattr(self.body.data,'root_vel_w',None)
        if velocity is not None:row['root_velocity_world']=velocity[0].detach().cpu().tolist()
        with (self.directory/'object_trajectory.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        self.last_recorded_step=step

    def capture_camera(self,view_id,step,name,camera,capture_key=None):
        """Evaluation-only gauge for a frozen unknown-extrinsic prediction."""
        self.record(step)
        camera_pose=transform(camera.data.pos_w[0].detach().cpu().numpy(),camera.data.quat_w_ros[0].detach().cpu().numpy())
        record=dict(view_id=view_id,step=step,camera=name,capture_key=capture_key,
            T_object_camera=(np.linalg.inv(self.pose())@camera_pose).tolist(),
            scope='Evaluator only; never returned to online control, masks or reconstruction')
        with (self.directory/'capture_gauges.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        reference=self.directory/'canonical_reference.ply'
        if not reference.exists():
            from evaluation.visualization import load_reference
            load_reference(self.name,self.scale,self.reference_mesh).export(reference)
