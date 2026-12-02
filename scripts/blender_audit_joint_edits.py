"""Actually edit a reviewed target comprising several existing mesh groups."""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from blender_part_edit_probe import state
from part_group_identity import resolve_obj_groups
from blender_world_scale import world_axis_scale


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if a.output.exists():raise ValueError('Preserve previous joint probe')
    review=json.loads(a.review.read_text())
    bpy.ops.wm.open_mainfile(filepath=str(a.source.resolve()))
    identity_map=resolve_obj_groups([n for r in review['targets'] for n in r['predicted_groups']],
        [o.name for o in bpy.context.scene.objects if o.type=='MESH'])
    sets=sorted({tuple(sorted({identity_map[n] for n in r['predicted_groups']})) for r in review['targets'] if len(set(r['predicted_groups']))>1})
    results=[]
    for names in sets:
        operations={};details={}
        for op in ['dimension','translation','removal','material']:
            # Reload an untouched copy before each independent operation.
            bpy.ops.wm.open_mainfile(filepath=str(a.source.resolve()));objects=[o for o in bpy.context.scene.objects if o.type=='MESH'];lookup={o.name:o for o in objects}
            if not set(names)<=set(lookup):raise ValueError('Review names do not match actual exported objects')
            targets=[lookup[n] for n in names];before=state(objects)
            lo=np.min([before[n]['bounds'][0] for n in names],axis=0);hi=np.max([before[n]['bounds'][1] for n in names],axis=0);axis=int(np.argmax(hi-lo));center=(lo+hi)/2
            if op=='dimension':
                world_axis_scale(targets,axis,center,1.1)
            elif op=='translation':
                for target in targets:
                    m=target.matrix_world.copy();m.translation.x+=.005;target.matrix_world=m
            elif op=='removal':
                for target in targets:
                    for collection in list(target.users_collection):collection.objects.unlink(target)
            else:
                material=bpy.data.materials.new('Joint audit material');material.diffuse_color=(.8,.12,.08,1.)
                for target in targets:target.data.materials.clear();target.data.materials.append(material)
            bpy.context.view_layer.update();after=state([o for o in bpy.context.scene.objects if o.type=='MESH'])
            preserved=all(after.get(n)==s for n,s in before.items() if n not in names)
            if op=='dimension':
                new_lo=np.min([after[n]['bounds'][0] for n in names],axis=0);new_hi=np.max([after[n]['bounds'][1] for n in names],axis=0);factor=float((new_hi[axis]-new_lo[axis])/(hi[axis]-lo[axis]));details['dimension_factor']=factor
                correct=abs(factor-1.1)<1e-5 and all(after[n]['materials']==before[n]['materials'] for n in names)
            elif op=='translation':correct=all(np.allclose(np.array(after[n]['bounds'])-before[n]['bounds'],[[.005,0,0],[.005,0,0]],atol=1e-7,rtol=0) for n in names)
            elif op=='removal':correct=all(n not in after for n in names)
            else:correct=all(after[n]['materials']!=before[n]['materials'] and after[n]['geometry_sha256']==before[n]['geometry_sha256'] for n in names)
            operations[op]=bool(preserved and correct)
        results.append(dict(targets=names,operations=operations,accepted=all(operations.values()),**details))
    a.output.write_text(json.dumps(dict(source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),review_sha256=hashlib.sha256(a.review.read_bytes()).hexdigest(),review_to_scene_groups=identity_map,joint_results=results,dimension_operation='world_axis_transform_after_modifiers_v2',GT_read=False,API_calls=0,scope='Reviewed group-set geometric edits on an unchanged copy; does not independently certify semantic identity or native code editing'),indent=2))


if __name__=='__main__':main()
