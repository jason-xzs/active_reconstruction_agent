"""Real Blender + original VIGA loops, with a synthetic seed and zero API calls."""
from _bootstrap import ROOT
(ROOT/'outputs/_control/validation').mkdir(parents=True,exist_ok=True)
import asyncio,hashlib,json,tempfile,types
from pathlib import Path
import numpy as np
import trimesh
from openai.types.chat import ChatCompletionMessage
from check_viga import fixture_calibration
from geometry.measurement_geometry import SEED_CODE
from policy.viga_adapter import run_viga,validate_scene_code


class Fixture:
    calls=0
    def __init__(self,calibration,reject_staged=False):
        self.calibration=calibration;self.reject_staged=reject_staged
    def call(self,role,client,args,num_candidates):
        self.calls+=1
        payload=json.dumps(args['messages'])
        if role=='generator':
            assert 'Initial current RGB measurement mesh' in payload
            assert 'Generated GEOMETRY ONLY' in payload
        else:
            assert 'Current generated GEOMETRY ONLY view 0' in payload
            assert 'Initial current RGB measurement mesh' not in payload,'Verifier must not reuse the initial baseline gray mesh'
        if role=='generator':
            name='execute_and_evaluate';arguments={'thought':'Preserve measured fixture','code_diff':'Smooth display only','code':SEED_CODE}
            if self.reject_staged:
                self.calibration['_pending_part_fits']=['synthetic_unaccepted_part.json']
                arguments['code']+='\nobj.scale = (0.2, 0.2, 0.2)\n'
        else:
            name='end';arguments={'visual_difference':'Synthetic integration fixture only','edit_suggestion':'None',
                'missing_views':'Not a model quality evaluation','visible_geometry_acceptable':False,'complete':False,
                'next_view':{'azimuth_deg':0,'elevation_deg':0,'distance_m':.3,'holding_tilt_deg':0,'holding_yaw_deg':0,'reason':'Fixture'}}
        message=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':f'measured_fixture_{self.calls}',
            'type':'function','function':{'name':name,'arguments':json.dumps(arguments)}}])
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])]


def main():
    validate_scene_code(SEED_CODE)
    with tempfile.TemporaryDirectory(prefix='measurement-seed-check-') as temporary:
        output=Path(temporary);calibration=fixture_calibration(output)
        path=output/'inputs/measurement_mesh.ply';trimesh.creation.box(extents=[.06]*3).export(path)
        calibration['measurement_mesh']={'filename':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        (output/'inputs/cameras.json').write_text(json.dumps(calibration))
        fixture=Fixture(calibration)
        result=asyncio.run(run_viga(output,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,transport=fixture,seed_code=SEED_CODE,online_context={'mode':'online','round':0}))
        mesh=trimesh.load(output/'mesh.ply',force='mesh',process=False)
        assert np.allclose(mesh.extents,.06,atol=1e-6),mesh.extents
        assert len(mesh.faces)==12 and result['successful_executions']==2
        assert result['verifications'][-1]['complete'] is False
        assert result['accepted_pending_part_fits']==[]
        rejected_output=output/'rollback';rejected_output.mkdir()
        rejected_calibration=fixture_calibration(rejected_output)
        rejected_path=rejected_output/'inputs/measurement_mesh.ply'
        trimesh.creation.box(extents=[.06]*3).export(rejected_path)
        rejected_calibration['measurement_mesh']={'filename':rejected_path.name,'sha256':hashlib.sha256(rejected_path.read_bytes()).hexdigest()}
        (rejected_output/'inputs/cameras.json').write_text(json.dumps(rejected_calibration))
        rejected=asyncio.run(run_viga(rejected_output,rejected_calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,transport=Fixture(rejected_calibration,True),seed_code=SEED_CODE,online_context={'mode':'online','round':0}))
        assert rejected['checkpoint_history'][-1]['accepted'] is False
        assert rejected['accepted_pending_part_fits']==[],'Rejected part was incorrectly published as accepted'
        assert np.allclose(trimesh.load(rejected_output/'mesh.ply',force='mesh',process=False).extents,.06,atol=1e-6)
        report={'api_calls':0,'real_Blender_render':True,'measured_mesh_preloaded_and_preserved':True,
            'measurement_render_reached_agent':True,'verified_geometry_updates':1,
            'untextured_geometry_feedback_reached_agent':True,
            'rejected_part_not_published':True,'rejected_geometry_restored':True,
            'no_quality_claim':True,'synthetic_fixture_only':True}
        report_path=ROOT/'outputs/_control/validation/measurement_validation.json'
        previous=json.loads(report_path.read_text()) if report_path.exists() else {}
        report_path.write_text(json.dumps({**previous,**report},indent=2))
        print(json.dumps(report))


if __name__=='__main__':main()
