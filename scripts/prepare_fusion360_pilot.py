"""Import genuine assembly body instances, with hierarchy transforms audited."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import trimesh

def matrix(value):
    t=np.eye(4)
    for i,key in enumerate(('x_axis','y_axis','z_axis','origin')):
        t[:3,i]=[value[key][a] for a in ('x','y','z')]
    return t

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-existing',action='store_true',help='Verify unchanged exported geometry, retain old provenance, refresh surface audit')
    parser.add_argument('--dataset-root',type=Path,default=ROOT/'data/benchmarks/fusion360_pilot',help='Directory containing a predeclared selection and extracted source metadata/geometry')
    args=parser.parse_args()
    root=args.dataset_root.resolve();selection=json.loads((root/'selection.json').read_text());reports=[]
    for chosen in selection['objects']:
        source=root/'metadata'/chosen['id'];d=json.loads((source/'assembly.json').read_text());parts=[]
        def add_bodies(ids,t,path):
            for body,flags in (ids.items() if isinstance(ids,dict) else ((x,{}) for x in ids)):
                if flags.get('is_visible') is False:continue
                spec=d['bodies'][body];mesh=trimesh.load(source/spec['obj'],force='mesh',process=False);mesh.apply_transform(t)
                parts.append((path+'__'+body,mesh,dict(body_uuid=body,instance_path=path,body_name=spec.get('name'),transform_cm=t.tolist())))
        add_bodies(d['root'].get('bodies',{}),np.eye(4),'root')
        def walk(tree,parent,path):
            for key,children in tree.items():
                occurrence=d['occurrences'][key]
                if occurrence.get('is_visible') is False:continue
                t=parent@matrix(occurrence['transform']);current=path+'/'+key
                ids=occurrence.get('bodies',d['components'][occurrence['component']].get('bodies',[]))
                add_bodies(ids,t,current);walk(children,t,current)
        walk(d['tree']['root'],np.eye(4),'root')
        reference=trimesh.load(source/'assembly.obj',force='mesh',process=False)
        union=trimesh.util.concatenate([m for _,m,_ in parts]);center=reference.bounds.mean(0);factor=.16/max(reference.extents)
        # Validate transformed assembly from source metadata against its supplied
        # assembled mesh. This is dataset preparation, never online generation.
        from scipy.spatial import cKDTree
        error=max(cKDTree(reference.vertices).query(union.vertices)[0].max(),cKDTree(union.vertices).query(reference.vertices)[0].max())*factor
        # Separately tessellated surfaces need not share vertices. Audit actual
        # surfaces in both directions; this is an import check, not a relaxed
        # reconstruction threshold. Derived GT is the exact body-mesh union.
        distances=[]
        for first,second in ((union,reference),(reference,union)):
            samples,_=trimesh.sample.sample_surface(first,5000,seed=24)
            distances.extend(np.concatenate([trimesh.proximity.closest_point(second,chunk)[1]
                for chunk in np.array_split(samples,20)])*factor)
        distances=np.asarray(distances);bbox_error=float(np.max(abs(union.bounds-reference.bounds))*factor)
        out=root/'isaac'/chosen['id'];out.mkdir(parents=True,exist_ok=args.audit_existing);(out/'parts').mkdir(exist_ok=args.audit_existing)
        rows=[];lines=['mtllib model.mtl'];offset=0
        for index,(name,mesh,info) in enumerate(parts):
            mesh.vertices=(mesh.vertices-center)*factor
            label=f'part_{index:03d}'
            if args.audit_existing:
                existing=trimesh.load(out/'parts'/f'{label}.obj',force='mesh',process=False)
                if not np.allclose(mesh.vertices,existing.vertices,atol=1e-8) or not np.array_equal(mesh.faces,existing.faces):
                    raise ValueError('Existing body geometry changed')
            else:mesh.export(out/'parts'/f'{label}.obj')
            lines+=['o '+label,'usemtl neutral']+['v '+' '.join(format(v,'.12g') for v in xyz) for xyz in mesh.vertices]
            lines+=['f '+' '.join(str(int(v)+offset+1) for v in face) for face in mesh.faces];offset+=len(mesh.vertices)
            rows.append(dict(part_id=label,source_instance=name,**info,faces=len(mesh.faces),vertices=len(mesh.vertices),mesh=f'parts/{label}.obj'))
        obj_text='\n'.join(lines)+'\n'
        if args.audit_existing:
            if (out/'model.obj').read_text()!=obj_text:raise ValueError('Existing union geometry changed')
            prior=out/'provenance_before_surface_audit.json'
            if not prior.exists():shutil.copy2(out/'provenance.json',prior)
        else:
            (out/'model.obj').write_text(obj_text);(out/'model.mtl').write_text('newmtl neutral\nKd 0.6 0.65 0.7\n')
            (out/'object.urdf').write_text('<robot name="fusion_assembly"><link name="object"><visual><geometry><mesh filename="model.obj"/></geometry></visual><collision><geometry><mesh filename="model.obj"/></geometry></collision></link></robot>')
        extents=reference.extents*factor
        passed=bool(np.isfinite(distances).all() and distances.max()<.00025 and bbox_error<.00025)
        asset=dict(schema_version=1,name='fusion_'+chosen['id'],urdf='object.urdf',reference_mesh='model.obj',scale=1.,mass_kg=.15,
            position_m=[0,0,.75+float(extents[2])/2+.003],table_height_m=.75,scaled_extents_m=extents.tolist(),
            notes='Independent Fusion360 source body instances; longest edge 160mm, mass 0.15kg and neutral material are simulation assumptions. Part labels are evaluation only.')
        if passed:(out/'asset.json').write_text(json.dumps(asset,indent=2))
        report=dict(id=chosen['id'],source_units='cm',source_to_metres=.01,normalization_factor_from_source_cm=float(factor),source_center_cm=center.tolist(),
            visible_body_instances=len(parts),source_property_body_count=d['properties']['body_count'],source_parts=rows,
            assembled_vertex_set_hausdorff_m=float(error),hierarchy_transform_check_passed=passed,
            vertex_set_check_passed=bool(error<1e-5),surface_check_sampled_max_m=float(distances.max()),
            surface_check_sampled_p99_m=float(np.quantile(distances,.99)),bbox_difference_m=bbox_error,
            import_surface_tolerance_m=.00025,surface_samples_per_direction=5000,surface_sampling_seed=24,
            reference_representation='Exact transformed source body-mesh union used by both simulator and evaluator',
            import_check_scope='Source tessellation consistency only; not a reconstruction acceptance threshold or exact Hausdorff guarantee',
            split=chosen['split'],semantic_part_names_verified=False,instance_GT_available=True,
            source_assembly_json_sha256=hashlib.sha256((source/'assembly.json').read_bytes()).hexdigest(),
            source_assembly_obj_sha256=hashlib.sha256((source/'assembly.obj').read_bytes()).hexdigest(),
            generated_obj_sha256=hashlib.sha256((out/'model.obj').read_bytes()).hexdigest(),
            physics_validated=False,rigid_frozen_assembly=True,source_materials_preserved=False)
        (out/'provenance.json').write_text(json.dumps(report,indent=2));reports.append({k:v for k,v in report.items() if k!='source_parts'})
        print(json.dumps(reports[-1]),flush=True)
    (root/'manifest.json').write_text(json.dumps(dict(objects=reports,formal_test=False,license='Fusion360 Gallery non-commercial research license; see LICENSE.md'),indent=2))

if __name__=='__main__':main()
