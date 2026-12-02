"""Export editable fitted Blender/SCAD programs for every frozen diagnostic."""
from _bootstrap import ROOT
import argparse,concurrent.futures,json,os,subprocess,time
from pathlib import Path
from project_paths import WORKSPACE


def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);a=p.parse_args()
    rows=json.loads(a.protocol.read_text())['cases']
    def run(row):
        source=Path(row['source']);out=Path(row['output']);start=time.monotonic()
        if (out/'native_scene_audit.json').exists():
            return dict(object=row['object'],method=row['method'],state='completed',existing_export_reused=True)
        fit=json.loads((out/'fit.json').read_text())
        env=os.environ.copy();env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
        if row['method']=='procedura':
            code=(source/'final_painted.scad').read_text()
            if 'include <' in code or 'use <' in code:raise ValueError('SCAD has unresolved relative dependencies')
            matrix=fit['native_frame_transform']
            for axis in range(3):matrix[axis][3]*=1000
            program=out/'depth_fit.scad'
            program.write_text('module preserved_program() {\n'+code+'\n}\nmultmatrix('+json.dumps(matrix)+') preserved_program();\n')
            command=[str(ROOT/'scripts/openscad_local.sh'),'-o',str(out/'native_mesh_mm.stl'),str(program)]
        else:
            command=[str(WORKSPACE/'omnisugar/software/blender-4.5.3-linux-x64/blender'),
                '--background','--factory-startup','--threads','2','--python-exit-code','2',
                '--python',str(ROOT/'scripts/blender_apply_dimension_fit.py'),'--','--source',str(source/'scene.blend'),
                '--fit',str(out/'fit.json'),'--output',str(out/'scene.blend')]
        with (out/'native_program.log').open('a') as log:
            result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        if result.returncode:raise RuntimeError(f'Native program failed: {out}')
        if row['method']=='procedura':
            import numpy as np,trimesh
            compiled=trimesh.load(out/'native_mesh_mm.stl',force='mesh',process=False);compiled.apply_scale(.001)
            frozen=trimesh.load(out/'mesh.ply',force='mesh',process=False)
            difference=float(np.max(np.abs(compiled.bounds-frozen.bounds)))
            (out/'native_scene_audit.json').write_text(json.dumps(dict(source=str(source/'final_painted.scad'),
                compiled=True,source_modules_retained=True,bounds_max_difference_m=difference,
                semantic_scores_recomputed=False),indent=2))
            if difference>1e-5:raise ValueError(f'Compiled SCAD bounds do not match the fitted export: {difference}')
        return dict(object=row['object'],method=row['method'],state='completed',elapsed_s=time.monotonic()-start)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(run,rows))
    (a.protocol.parent/'native_depth_programs.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
