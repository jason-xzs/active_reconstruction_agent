"""Exercise the real reconstruct/compare executors without a model or GT."""
from _bootstrap import ROOT
import argparse,hashlib,json,shutil,time
from pathlib import Path
from types import SimpleNamespace
from harness.uncalibrated_workspace import UncalibratedWorkspace
from harness.workflows import preflight


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--effective',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);release=preflight();rows=[]
    objects={r['object']:r for r in json.loads(a.effective.read_text())['objects']}
    for identity in ['ycb_035_power_drill','ycb_025_mug','ycb_024_bowl']:
        case=out/identity;case.mkdir();w=UncalibratedWorkspace(case,None,max_versions=6,fixed_input=True)
        source=Path(json.loads((Path(objects[identity]['run'])/'metadata.json').read_text())['selected_asset'])/'source_inputs.json'
        shutil.copy2(source,w.root/'inputs.json');w.records=json.loads(source.read_text())['records']
        agent=SimpleNamespace(latest_asset=None,asset_rounds=0,observation={});start=time.monotonic()
        result=w.handle('reconstruct',{},agent);pair=result['comparison_required']
        assert pair and len(pair)==2 and w.latest.name.endswith('_joint')
        comparison=w.handle('compare_asset_versions',dict(first=pair[0],second=pair[1]),agent)
        assert comparison.get('_images')
        row=dict(object=identity,state='completed',source_inputs_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            candidates=pair,tool_output_comparison_required=True,comparison_images=len(comparison['_images']),
            workflow_version=release['version'],elapsed_s=time.monotonic()-start,model_calls=0,GT_read=False,
            agent_selection_verified=False,actual_full_model_run=False)
        rows.append(row);(case/'validation.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
        (out/'status.json').write_text(json.dumps(dict(state='running',objects=rows),indent=2))
    (out/'status.json').write_text(json.dumps(dict(state='completed',objects=rows,release=release,scope='Real default executor validation; no claim of a new agent-controlled result'),indent=2))


if __name__=='__main__':main()
