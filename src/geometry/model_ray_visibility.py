"""First-hit visibility on generated geometry. Never reads images or GT meshes."""
from project_paths import WORKSPACE
import os
from pathlib import Path
import sys
import numpy as np


class ModelRayVisibility:
    def __init__(self, vertices, faces, engine='auto'):
        vertices=np.asarray(vertices,dtype=float);faces=np.asarray(faces,dtype=np.int32)
        tri=vertices[faces];normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        self.face_normals=normals/np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
        self.origin=vertices.min(axis=0)
        self.scale=100./max(float(np.linalg.norm(np.ptp(vertices,axis=0))),1e-6)
        self.engine=engine
        if engine in ('auto','embree'):
            dependencies=Path(os.getenv('TEXTURE_DEPENDENCIES',str(WORKSPACE/'omnisugar/software/texture-deps')))
            if dependencies.is_dir():sys.path.insert(0,str(dependencies))
            try:
                from embreex import rtcore_scene
                from embreex.mesh_construction import TriangleMesh
                self.surface=rtcore_scene.EmbreeScene()
                self.triangles=TriangleMesh(self.surface,((vertices-self.origin)*self.scale).astype(np.float32),faces)
                self.engine='embree'
            except ImportError:
                if engine=='embree':raise
                self.engine='blender_bvh'
        if self.engine=='blender_bvh':
            from mathutils.bvhtree import BVHTree
            self.surface=BVHTree.FromPolygons(vertices.tolist(),faces.tolist(),all_triangles=True)
        if self.engine not in ('embree','blender_bvh'):raise ValueError('Unknown ray visibility engine')

    def visible(self,camera,points,tolerance_m=.0001):
        points=np.asarray(points,dtype=float);camera=np.asarray(camera,dtype=float)
        if not len(points):return np.empty(0,dtype=bool)
        delta=points-camera;distance=np.linalg.norm(delta,axis=1)
        directions=delta/np.maximum(distance[:,None],1e-12)
        if self.engine=='embree':
            origins=np.broadcast_to((camera-self.origin)*self.scale,points.shape).copy().astype(np.float32)
            result=self.surface.run(origins,directions.astype(np.float32),
                dists=((distance+.00005)*self.scale).astype(np.float32),output=1)
            return (result['primID']>=0)&(np.abs(result['tfar']/self.scale-distance)<=tolerance_m)
        from mathutils import Vector
        answer=np.zeros(len(points),dtype=bool);origin=Vector(camera)
        for i,(direction,length) in enumerate(zip(directions,distance)):
            hit,_,_,hit_distance=self.surface.ray_cast(origin,Vector(direction),float(length)+.00005)
            answer[i]=hit is not None and abs(float(hit_distance)-length)<=tolerance_m
        return answer

    def first_hit_distance(self,camera,points,extra_distance_m=.2,return_normals=False):
        """Ray lengths to the first generated surface, NaN when no hit exists."""
        points=np.asarray(points,dtype=float);camera=np.asarray(camera,dtype=float)
        if not len(points):return (np.empty(0),np.empty((0,3))) if return_normals else np.empty(0)
        delta=points-camera;length=np.linalg.norm(delta,axis=1)
        directions=delta/np.maximum(length[:,None],1e-12)
        answer=np.full(len(points),np.nan)
        normals=np.full((len(points),3),np.nan)
        if self.engine=='embree':
            origins=np.broadcast_to((camera-self.origin)*self.scale,points.shape).copy().astype(np.float32)
            result=self.surface.run(origins,directions.astype(np.float32),
                dists=((length+extra_distance_m)*self.scale).astype(np.float32),output=1)
            valid=result['primID']>=0;answer[valid]=result['tfar'][valid]/self.scale
            if return_normals:normals[valid]=self.face_normals[result['primID'][valid]]
        else:
            from mathutils import Vector
            origin=Vector(camera)
            for i,(direction,distance) in enumerate(zip(directions,length)):
                hit,normal,_,hit_distance=self.surface.ray_cast(origin,Vector(direction),float(distance)+extra_distance_m)
                if hit is not None:answer[i]=float(hit_distance);normals[i]=normal
        return (answer,normals) if return_normals else answer
