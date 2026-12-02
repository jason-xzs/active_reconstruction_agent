"""Apply a world-axis size edit after modifiers; return exact scene restoration."""
import bpy


def world_axis_scale(targets,axis,center,factor):
    # Scaling control vertices before a bevel changes the bevel itself. A
    # temporary transform parent scales the evaluated surface by the requested
    # amount without baking/removing modifiers or editing any mesh datablock.
    channels=('location','rotation_euler','rotation_quaternion','scale',
              'delta_location','delta_rotation_euler','delta_rotation_quaternion','delta_scale')
    saved=[(o,o.parent,o.parent_type,o.parent_bone,o.matrix_parent_inverse.copy(),
            {k:getattr(o,k).copy() for k in channels},tuple(o.rotation_axis_angle),o.matrix_world.copy()) for o in targets]
    group=bpy.data.objects.new('Audit world-axis size transform',None)
    bpy.context.scene.collection.objects.link(group);group.location=center
    bpy.context.view_layer.update()
    for o,*_,matrix in saved:
        o.parent=group;o.parent_type='OBJECT';o.matrix_world=matrix
    bpy.context.view_layer.update();group.scale[axis]=factor;bpy.context.view_layer.update()

    def restore():
        for o,parent,kind,bone,inverse,values,axis_angle,_ in saved:
            o.parent=parent;o.parent_type=kind;o.parent_bone=bone;o.matrix_parent_inverse=inverse
            for key,value in values.items():setattr(o,key,value)
            o.rotation_axis_angle=axis_angle
        bpy.data.objects.remove(group,do_unlink=True);bpy.context.view_layer.update()
    return restore
