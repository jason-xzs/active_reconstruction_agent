"""Recover existing authored groups, without repairing geometry or asking a model.

Procedura's existing positioned OpenSCAD calls are compiled individually. This
retains its authored decomposition rather than treating its flat OBJ as one part.
The resulting Blender edits measure geometric group capability, not native code
editing performance or parameter dependency preservation.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
import trimesh
from evaluate_parts import obj_parts


def run(command,log):
    env=dict(os.environ,LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib')+os.pathsep+os.getenv('LD_LIBRARY_PATH',''))
    with log.open('w') as f:subprocess.run([str(x) for x in command],stdout=f,stderr=subprocess.STDOUT,check=True,env=env)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--kind',choices=['viga','procedura'],required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--no-photo-packet',action='store_true',help='Independent turntable review needs native groups and edit audit only, without estimated-pose photo overlays')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);out=a.output
    blender=WORKSPACE/'omnisugar/software/blender-4.5.3-linux-x64/blender'
    if a.kind=='viga':
        run([blender,'-b','-t','2','--python-exit-code','3','--python',ROOT/'scripts/blender_export_authored_groups.py','--','--source',a.source/'scene.blend','--output',out],out/'export.log')
    else:
        source=a.source/'final.scad';text=source.read_text();marker='// ===== assembly ====='
        if text.count(marker)!=1:raise ValueError('Expected explicitly marked original assembly')
        definitions,assembly=text.split(marker);body=assembly.strip()
        if not body.startswith('union() {') or not body.endswith('}'):raise ValueError('Unsupported assembly syntax; do not guess placement')
        calls=[s.strip()+';' for s in body[len('union() {'):-1].split(';') if s.strip()]
        plan={r['name']:r for r in json.loads((a.source/'parts_summary.json').read_text())['plan']}
        build=out/'native_parts';build.mkdir();parts=[];lines=[];offset=0
        for i,call in enumerate(calls):
            from evaluation.procedura_groups import positioned_module_name
            original=positioned_module_name(call,plan)
            name=f'part_{i:02d}_'+original[:40];scad=build/f'{i:02d}.scad';stl=build/f'{i:02d}.stl'
            scad.write_text(definitions+'\n'+call+'\n')
            run([ROOT/'scripts/openscad_local.sh',scad,'-o',stl,'--export-format','binstl','--backend','Manifold','--enable','all'],build/f'{i:02d}.log')
            m=trimesh.load(stl,force='mesh',process=False);m.apply_scale(.001)
            lines.append('o '+name);lines+=['v '+' '.join(format(float(x),'.17g') for x in v) for v in m.vertices]
            lines+=['f '+' '.join(str(offset+int(x)+1) for x in f) for f in m.faces];offset+=len(m.vertices)
            parts.append(dict(name=name,authored_name=original,description=plan[original]['description'],faces=len(m.faces),positioned_call=call))
        if len({r['authored_name'] for r in parts})!=len(parts):raise ValueError('Repeated native part identity')
        (out/'mesh.obj').write_text('\n'.join(lines)+'\n')
        (out/'partition.json').write_text(json.dumps(dict(parts=parts,source=str(source.resolve()),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),GT_read=False,grouping_changed=False,units_conversion=.001,scope='Original positioned modules; overlapping internal surfaces retained, not a new reconstruction score'),indent=2))
        run([blender,'-b','-t','2','--python-exit-code','3','--python',ROOT/'scripts/blender_partition_checkpoint.py','--','--directory',out],out/'export.log')
    if a.no_photo_packet:
        run([blender,'-b','-t','2','--python-exit-code','3','--python',ROOT/'scripts/blender_audit_part_edits.py','--','--source',out/'scene.blend','--output',out/'edit_audit.json'],out/'edits.log')
        print(json.dumps(dict(groups=len(obj_parts(out/'mesh.obj')),model_calls=0,review_layout='independent_turntables')));return
    # Choose the three most visible input views per authored group. No camera GT,
    # shape GT, source-photo annotations or generated segmentation are consulted.
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    parts=obj_parts(out/'mesh.obj');names=list(parts);mesh=trimesh.util.concatenate(list(parts.values()))
    labels=np.concatenate([np.full(len(m.faces),i) for i,m in enumerate(parts.values())]);visible={n:[] for n in names}
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),o3d.utility.Vector3iVector(mesh.faces))))
    views=json.loads((a.inputs/'cameras.json').read_text())['views']
    for v in views:
        # Rejected poses cannot supply photo-aligned review. They must not
        # crowd accepted cameras out of the three selected views.
        if v.get('pose_overlap_accepted') is False:continue
        pose=np.eye(4);pose[:3,:3]=v['camera_rotation_ros_to_object'];pose[:3,3]=v['camera_position_object'];fx,fy,cx,cy=v['intrinsics']
        intr=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
        hit=scene.cast_rays(o3d.t.geometry.RaycastingScene.create_rays_pinhole(intr,np.linalg.inv(pose),v['width'],v['height']))
        valid=np.isfinite(hit['t_hit'].numpy());counts=np.bincount(labels[hit['primitive_ids'].numpy()[valid]],minlength=len(names))
        for n,count in zip(names,counts):visible[n].append((int(count),v['id']))
    report=json.loads((out/'partition.json').read_text());proposal=[]
    for r in report['parts']:
        selected=sorted(visible[r['name']],key=lambda x:(-x[0],x[1]))[:3]
        proposal.append(dict(name=r['name'].split('_',2)[2],description=r['description'],evidence_status='Original authored group; no retained image hypothesis mask',views=[dict(view_id=v,rendered_pixels=n) for n,v in selected]))
    (out/'proposal.json').write_text(json.dumps(dict(parts=proposal,uncertainty='Authored names are hypotheses, not verified identities. Existing estimated poses; no GT.'),indent=2))
    run([blender,'-b','-t','2','--python-exit-code','3','--python',ROOT/'scripts/blender_audit_part_edits.py','--','--source',out/'scene.blend','--output',out/'edit_audit.json'],out/'edits.log')
    run([sys.executable,ROOT/'scripts/package_semantic_part_review.py','--partition',out,'--inputs',a.inputs,'--output',out/'review'],out/'review.log')
    print(json.dumps(dict(groups=len(parts),edits=json.loads((out/'edit_audit.json').read_text())['passed'],model_calls=0)))


if __name__=='__main__':main()
