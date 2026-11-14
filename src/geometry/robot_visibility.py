"""Known visual robot CAD occlusion, without target geometry truth.

Robot state is measured/FK state at capture time. Visual CAD is approximate;
this filter marks an observation unusable, never observed target free space.
No sensor depth, simulator segmentation or target asset is read here.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from project_paths import WORKSPACE


def rigid_matrix(value):
    t=np.asarray(value,float)
    if (t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1],atol=1e-8)
            or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5) or np.linalg.det(t[:3,:3])<.999):
        raise ValueError('Invalid measured robot rigid transform')
    return t


def grippers_in_frame(states,world_from_frame):
    inverse=np.linalg.inv(rigid_matrix(world_from_frame))
    result=[]
    for state in states:
        converted=dict(state,hand_pose_world=(inverse@rigid_matrix(state['hand_pose_world'])).tolist())
        if 'arm_link_poses_world' in state:
            converted['arm_link_poses_world']={name:(inverse@rigid_matrix(pose)).tolist()
                for name,pose in state['arm_link_poses_world'].items()}
        result.append(converted)
    return result


def _origin(element):
    t=np.eye(4)
    if element is None:return t
    x,y,z=np.fromstring(element.get('rpy','0 0 0'),sep=' ')
    cx,cy,cz=np.cos([x,y,z]);sx,sy,sz=np.sin([x,y,z])
    t[:3,:3]=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    t[:3,3]=np.fromstring(element.get('xyz','0 0 0'),sep=' ')
    return t


def _stl(path):
    raw=path.read_bytes();count=int.from_bytes(raw[80:84],'little')
    if len(raw)!=84+50*count:raise ValueError('Expected binary STL from the configured robot description')
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    triangles=np.frombuffer(raw,dtype=dtype,count=count,offset=84)['vertices'].astype(float)
    if not len(triangles) or not np.isfinite(triangles).all():raise ValueError('Empty or invalid robot CAD')
    return triangles,hashlib.sha256(raw).hexdigest()


def _dae(path):
    """Read the configured robot's triangulated, meter/Z-up visual CAD.

    Apply each geometry instance's rigid scene matrix (arm meshes include
    translations and rotations). Reject scale, nested nodes and other layouts.
    """
    raw=path.read_bytes();root=ET.fromstring(raw);ns={'c':root.tag[1:].split('}')[0]}
    unit=root.find('c:asset/c:unit',ns);up=root.find('c:asset/c:up_axis',ns)
    if unit is None or float(unit.get('meter','0'))!=1 or up is None or up.text.strip()!='Z_UP':
        raise ValueError('Robot visual CAD must use meters and Z_UP')
    instances=[]
    for node in root.findall('c:library_visual_scenes/c:visual_scene/c:node',ns):
        if any(e.tag.split('}')[-1] not in ('matrix','instance_geometry') for e in node):
            raise ValueError('Unsupported robot visual CAD scene transform')
        matrices=node.findall('c:matrix',ns)
        if len(matrices)!=1:raise ValueError('Expected one robot visual CAD scene matrix')
        scene_pose=rigid_matrix(np.fromstring(matrices[0].text,sep=' ').reshape(4,4))
        instances.extend((e.get('url').lstrip('#'),scene_pose) for e in node.findall('c:instance_geometry',ns))
    geometries={e.get('id'):e.find('c:mesh',ns) for e in root.findall('c:library_geometries/c:geometry',ns)}
    triangles=[]
    for name,scene_pose in instances:
        mesh=geometries[name];sources={}
        for source in mesh.findall('c:source',ns):
            accessor=source.find('c:technique_common/c:accessor',ns)
            array=source.find('c:float_array',ns)
            if array is not None and accessor is not None:
                values=np.fromstring(array.text,sep=' ');stride=int(accessor.get('stride','1'))
                if (int(accessor.get('offset','0'))!=0 or accessor.get('source')!='#'+array.get('id')
                        or len(values)!=int(accessor.get('count'))*stride):
                    raise ValueError('Unsupported robot visual CAD array accessor')
                sources[source.get('id')]=values.reshape(-1,stride)
        vertices={e.get('id'):e.find("c:input[@semantic='POSITION']",ns).get('source').lstrip('#') for e in mesh.findall('c:vertices',ns)}
        # CAD construction lines have zero surface area and cannot occlude rays.
        if any(e.tag.split('}')[-1] not in ('source','vertices','triangles','lines') for e in mesh):
            raise ValueError('Expected triangulated robot visual CAD')
        for faces in mesh.findall('c:triangles',ns):
            inputs=faces.findall('c:input',ns);stride=1+max(int(e.get('offset','0')) for e in inputs)
            vertex=next(e for e in inputs if e.get('semantic')=='VERTEX')
            indices=np.fromstring(faces.find('c:p',ns).text,sep=' ',dtype=int).reshape(-1,stride)[:,int(vertex.get('offset','0'))]
            points=sources[vertices[vertex.get('source').lstrip('#')]]
            if points.shape[1]!=3 or len(indices)!=3*int(faces.get('count')) or np.any(indices<0):
                raise ValueError('Invalid robot visual CAD triangles')
            tri=points[indices].reshape(-1,3,3)
            triangles.append(tri@scene_pose[:3,:3].T+scene_pose[:3,3])
    if not triangles:raise ValueError('Empty robot visual CAD')
    result=np.concatenate(triangles)
    if not np.isfinite(result).all():raise ValueError('Nonfinite robot visual CAD')
    return result,hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=8)
def _description(urdf,meshes,geometry='visual',names=('panda_hand','panda_leftfinger','panda_rightfinger')):
    path=Path(urdf);root=ET.parse(path).getroot();links={e.get('name'):e for e in root.findall('link')}
    joints={e.find('child').get('link'):e for e in root.findall('joint')};parts=[];sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest()}
    for name in names:
        col=links[name].find(geometry);spec=col.find('geometry/mesh');filename=spec.get('filename')
        prefix='package://franka_description/meshes/'
        if not filename.startswith(prefix):raise ValueError('Expected configured Franka robot mesh')
        mesh_path=Path(meshes)/filename[len(prefix):];tri,sha=(_dae if mesh_path.suffix=='.dae' else _stl)(mesh_path);sources[str(mesh_path)]=sha
        tri*=np.fromstring(spec.get('scale','1 1 1'),sep=' ')
        local=_origin(col.find('origin'));joint=None
        if name in ('panda_leftfinger','panda_rightfinger'):
            e=joints[name]
            if e.get('type')!='prismatic' or e.find('parent').get('link')!='panda_hand':raise ValueError('Unsupported finger kinematics')
            joint=(_origin(e.find('origin')),np.fromstring(e.find('axis').get('xyz'),sep=' '))
        parts.append((name,tri,local,joint))
    return parts,sources


def gripper_triangles(states,geometry='visual'):
    base=WORKSPACE/'omnisugar/envs/isaac/lib/python3.11/site-packages/isaacsim/exts'
    urdf=os.getenv('FRANKA_URDF',str(base/'isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/lula_franka_gen.urdf'))
    meshes=os.getenv('FRANKA_MESHES',str(base/'isaacsim.asset.importer.urdf/data/urdf/robots/franka_description/meshes'))
    if geometry not in ('collision','visual'):raise ValueError('Unknown robot CAD purpose')
    parts,sources=_description(urdf,meshes,geometry);sources=dict(sources);triangles=[];names=[]
    if not 1<=len(states)<=2:raise ValueError('Expected one or two measured grippers')
    for state in states:
        hand=rigid_matrix(state['hand_pose_world']);q=np.asarray(state['finger_positions_m'],float)
        if q.shape!=(2,) or not np.isfinite(q).all() or np.any(q<-.002) or np.any(q>.042):raise ValueError('Invalid measured finger positions')
        for name,tri,local,joint in parts:
            t=hand.copy()
            if joint is not None:
                origin,axis=joint;motion=np.eye(4);motion[:3,3]=axis*q[0 if name=='panda_leftfinger' else 1];t=t@origin@motion
            t=t@local;triangles.append(tri@t[:3,:3].T+t[:3,3]);names.append(str(state.get('arm','unknown'))+'/'+name)
        if 'arm_link_poses_world' in state:
            poses=state['arm_link_poses_world'];expected=tuple('panda_link'+str(i) for i in range(8))
            if set(poses)!=set(expected):raise ValueError('Expected synchronized poses for all eight arm links')
            arm_parts,arm_sources=_description(urdf,meshes,geometry,expected);sources.update(arm_sources)
            for name,tri,local,_ in arm_parts:
                t=rigid_matrix(poses[name])@local
                triangles.append(tri@t[:3,:3].T+t[:3,3]);names.append(str(state.get('arm','unknown'))+'/'+name)
    return np.concatenate(triangles),{'model_sha256':sources,'links':names,'geometry_purpose':geometry,
        'full_arm_states':all('arm_link_poses_world' in s for s in states),
        'scope':'Known hand/finger CAD plus arm visual links when synchronized FK poses are supplied. Legacy records cover grippers only. Does not cover camera housing, calibration uncertainty or target shape.'}


@lru_cache(maxsize=2)
def _robot_surface(serialized_states,loader,urdf_override,meshes_override):
    """Share the immutable ray scene for the same exact measured robot state.

    Foreground extraction and subsequent surface sampling use the same capture.
    Every hand, finger and arm-link pose participates in this key; a new robot
    state cannot reuse an old geometry. Capture synchronization is checked by
    each caller independently, outside this cache.
    """
    from geometry.model_ray_visibility import ModelRayVisibility
    tri,provenance=loader(json.loads(serialized_states))
    surface=ModelRayVisibility(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    return surface,provenance


class GripperVisibility:
    def __init__(self,record,contact_margin_m=.001):
        step=record.get('step')
        if not isinstance(step,int) or isinstance(step,bool) or step<0 or record.get('robot_state_step')!=step:
            raise ValueError('Robot state is not synchronized to this RGB capture')
        self._initialize(record['robot_grippers'],contact_margin_m)

    @classmethod
    def predicted(cls,states,contact_margin_m=.001):
        """Explicit FK hypothesis for planning, never a synchronized capture."""
        result=cls.__new__(cls)
        result._initialize(states,contact_margin_m)
        result.provenance['state_origin']='Hypothetical robot FK for planning; not measured capture visibility'
        return result

    def _initialize(self,states,contact_margin_m):
        if not 0<=contact_margin_m<=.003:raise ValueError('Invalid contact uncertainty margin')
        state=json.dumps(states,sort_keys=True,allow_nan=False,default=lambda x:np.asarray(x).tolist())
        self.surface,provenance=_robot_surface(state,gripper_triangles,os.getenv('FRANKA_URDF'),os.getenv('FRANKA_MESHES'))
        self.provenance=dict(provenance)
        self.provenance['state_scope']=[{k:s[k] for k in ('arm','finger_state_scope') if k in s} for s in states]
        self.margin=contact_margin_m;self.tested=0;self.blocked=0

    def unoccluded(self,camera,points):
        points=np.asarray(points,float);camera=np.asarray(camera,float)
        if not len(points):return np.empty(0,dtype=bool)
        if points.ndim!=2 or points.shape[1]!=3 or camera.shape!=(3,) or not np.isfinite(points).all() or not np.isfinite(camera).all():
            raise ValueError('Invalid robot visibility ray')
        distance=np.linalg.norm(points-camera,axis=1)
        hit,normals=self.surface.first_hit_distance(camera,points,extra_distance_m=10*self.margin+.005,return_normals=True)
        direction=(points-camera)/np.maximum(distance[:,None],1e-12)
        # A fixed ray-length tolerance shrinks to zero normal clearance at
        # grazing incidence, leaking robot silhouettes into the foreground.
        # Interpret the existing CAD uncertainty margin along the hit normal;
        # cap the ray extension at 10x to avoid unbounded silhouette exclusion.
        incidence=np.abs(np.sum(normals*direction,axis=1))
        ray_margin=self.margin/np.maximum(incidence,.1)
        blocked=np.isfinite(hit)&(hit<=distance+ray_margin)
        self.tested+=len(points);self.blocked+=int(blocked.sum())
        return ~blocked

    def report(self):
        return dict(self.provenance,tested=self.tested,blocked=self.blocked,contact_margin_m=self.margin,
            margin_direction='hit surface normal; ray extension capped at 10x',
            GT_target_read=False,sensor_depth_used=False,exclusion_means='unknown/occluded RGB, never background/free-space evidence')

    def directional_unoccluded(self,points,direction):
        """Parallel rays from world-frame surface points toward distant light."""
        points=np.asarray(points,float);direction=np.asarray(direction,float)
        if points.ndim!=2 or points.shape[1]!=3 or direction.shape!=(3,) or not np.isfinite(points).all() or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction),1):
            raise ValueError('Directional shadow rays require finite points and a unit direction')
        if not len(points):return np.empty(0,dtype=bool)
        if self.surface.engine!='embree':raise ValueError('Directional shadow integration requires Embree')
        origins=((points-self.surface.origin)*self.surface.scale).astype(np.float32)
        beams=np.broadcast_to(direction,(len(points),3)).copy().astype(np.float32)
        hits=self.surface.surface.run(origins,beams,dists=np.full(len(points),3*self.surface.scale,np.float32),output=1)
        return hits['primID']<0
