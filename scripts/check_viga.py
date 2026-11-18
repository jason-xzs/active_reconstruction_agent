"""Exercise real upstream loops and Blender with explicitly mocked model replies.

No API call and no claim of model reconstruction quality. Uses a temporary output.
"""
from _bootstrap import ROOT
(ROOT/'outputs/_control/validation').mkdir(parents=True,exist_ok=True)
import asyncio
import json
from pathlib import Path
import tempfile
import types
import numpy as np
from PIL import Image
from openai.types.chat import ChatCompletionMessage
from policy.viga_adapter import run_viga


def fixture_calibration(output):
    """Independent metric camera fixture; never depends on retained experiments."""
    inputs=output/'inputs';inputs.mkdir()
    views=[]
    for i,eye in enumerate(([.12,.08,.18],[-.12,.07,.18])):
        eye=np.asarray(eye);forward=-eye/np.linalg.norm(eye)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
        down=np.cross(forward,right)
        Image.new('RGB',(320,320),'white').save(inputs/f'view_{i}.png')
        views.append({'id':i,'image':f'view_{i}.png','phase':'pregrasp','mask':f'mask_{i}.png',
            'width':320,'height':320,'intrinsics':[400,400,160,160],
            'camera_position_object':eye.tolist(),
            'camera_rotation_ros_to_object':np.column_stack((right,down,forward)).tolist()})
        from itertools import product
        from scipy.spatial import ConvexHull
        from PIL import ImageDraw
        corners=np.array(list(product((-.03,.03),repeat=3)))
        xyz=(corners-eye)@np.column_stack((right,down,forward))
        uv=xyz[:,:2]/xyz[:,2,None]*400+160
        mask=Image.new('L',(320,320));ImageDraw.Draw(mask).polygon([tuple(p) for p in uv[ConvexHull(uv).vertices]],fill=255)
        mask.save(inputs/f'mask_{i}.png')
    calibration={'views':views,'constant_color_fastpath':False,'coordinate_system':'object frame, metres, Z up',
        'input_protocol':'Synthetic camera wiring fixture only; no model-quality claim'}
    (inputs/'cameras.json').write_text(json.dumps(calibration))
    return calibration


class MockTransport:
    def __init__(self):self.calls=0;self.generations=0;self.verifications=0;self.saw_feedback=False;self.inspection_calls=0
    def call(self,role,client,args,num_candidates):
        self.calls+=1
        if role=='generator':
            self.generations+=1
            if self.generations<=2:
                if self.generations==2:
                    self.saw_feedback='TEST_FEEDBACK_CHANGE_SHAPE' in json.dumps(args['messages'])
                    if not self.saw_feedback:
                        for message in args['messages']:
                            if message['role']=='tool':print('Tool diagnostic:',str(message['content'])[-5000:])
                    assert self.saw_feedback,'Verifier feedback did not reach the upstream generator'
                    assert 'Observed clean-view fit' in json.dumps(args['messages']) and 'observed_bbox_pixels' in json.dumps(args['messages']), 'Quantitative RGB residual was dropped from image/tool memory'
                name='execute_and_evaluate'
                arguments={'thought':'Local test fixture','code_diff':'Change size',
                           'code':f"import bpy\nbpy.ops.mesh.primitive_cube_add(size={0.04 if self.generations==1 else 0.06})\nobj=bpy.context.object\nmat=bpy.data.materials.new('fixture')\nmat.diffuse_color=(0.1,0.7,0.2,1)\nobj.data.materials.append(mat)\nmod=obj.modifiers.new('Test polygon export','BEVEL');mod.width=0.0002;mod.segments=1"}
            else:name='end';arguments={'summary':'Mock test finished','missing_views':'Not a model quality test'}
        else:
            phase=self.inspection_calls%3;self.inspection_calls+=1
            if phase==0:
                end_schema=next(t['function']['parameters'] for t in args['tools'] if t['function']['name']=='end')
                assert 'visible_part_checks' in end_schema['required'] and 'appearance_checks' in end_schema['required'],'Static and online routes need the same staged appearance audit'
                payload=json.dumps(args['messages'])
                assert 'Local test fixture' not in payload,'Generator claims leaked into independent geometry verification'
                assert 'Current generated GEOMETRY ONLY view 0' in payload,'Current gray execution was omitted'
                assert 'Localized silhouette disagreement in clean view 0' in payload,'Current silhouette witness was omitted'
                assert 'rendered_outside_observed_pixels' in payload,'Signed clean-mask errors were omitted'
                content=args['messages'][-1]['content']
                label=next(i for i,item in enumerate(content) if item.get('text','').startswith('Current generated GEOMETRY ONLY view 0'))
                current_gray=content[label+1]['image_url']['url']
                if hasattr(self,'previous_gray') and self.generations>1:assert current_gray!=self.previous_gray,'Verifier reused a stale gray mesh'
                self.previous_gray=current_gray
            tools={tool['function']['name'] for tool in args['tools']}
            if phase<2:
                assert 'inspect_view' in tools,'New mesh did not reset the inspection allowance'
                if phase==0:
                    name='inspect_view';arguments={'view_id':phase}
                else:
                    assert 'inspect_generated_surface' in tools,'Generated-mesh numerical query is missing'
                    name='inspect_generated_surface';arguments={'positions_m':[[0,0,0]],'toward_observer':[0,0,1]}
            else:
                assert tools=={'end'},'Final verifier call must return feedback instead of another inspection'
                assert 'surface_coordinate_along_direction_mm' in json.dumps(args['messages']),'Numerical mesh probe was not delivered to verifier memory'
                self.verifications+=1
                name='end';arguments={'visual_difference':'TEST_FEEDBACK_CHANGE_SHAPE','edit_suggestion':'Change the generated mesh size','missing_views':'Unknown hidden sides','visible_geometry_acceptable':False,'complete':False,'next_view':{'azimuth_deg':0,'elevation_deg':0,'distance_m':.3,'holding_tilt_deg':0,'holding_yaw_deg':0,'reason':'Mock transport fixture'}}
        msg=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':f'fixture_{self.calls}','type':'function',
            'function':{'name':name,'arguments':json.dumps(arguments)}}])
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])]


class RepairTransport:
    """Reject the first generated program, then require actual tool feedback."""
    def __init__(self,always_invalid=False):
        self.calls=0;self.generations=0;self.always_invalid=always_invalid
    def call(self,role,client,args,num_candidates):
        self.calls+=1
        if role=='generator':
            self.generations+=1
            if self.generations>1:
                assert 'Code rejected: invalid syntax' in json.dumps(args['messages'])
            code='import bpy\nbpy.ops.mesh.primitive_cube_add(size=0.04)'
            if self.generations==1 or self.always_invalid:code+='\ninvalid = 0. thirty'
            name='execute_and_evaluate'
            arguments={'thought':'Repair test fixture','code_diff':'Fix invalid literal','code':code}
        else:
            name='end';arguments={'visual_difference':'Fixture verified','edit_suggestion':'None','missing_views':'Fixture only'}
        msg=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':f'repair_{self.calls}','type':'function',
            'function':{'name':name,'arguments':json.dumps(arguments)}}])
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])]


class AcceptedTransport(MockTransport):
    def __init__(self,inferred=False):
        super().__init__();self.inferred=inferred
    def call(self, role, client, args, num_candidates):
        replies=super().call(role,client,args,num_candidates)
        call=replies[0].choices[0].message.tool_calls[0]
        if role=='verifier' and call.function.name=='end':
            feedback=json.loads(call.function.arguments)
            feedback.update(visible_geometry_acceptable=True,
                visible_part_checks=[{'part':'Fixture box','view_ids':[0,1],
                    'observed_shape':'Synthetic fixture','generated_gray_shape':'Synthetic fixture',
                    'matches_visible_evidence':True}],
                appearance_checks=[{'part':'Fixture color','view_ids':[0,1],
                    'observed_appearance':'Synthetic fixture','generated_appearance':'Synthetic fixture',
                    'matches_visible_evidence':True}])
            if self.inferred:
                feedback['visible_part_checks'].append({'part':'Contact patch','view_ids':[],
                    'evidence_status':'occluded','observed_shape':'Unseen','generated_gray_shape':'Plausible continuous surface',
                    'matches_visible_evidence':False})
                feedback['completion_assessment']={'next_action':'finish','useful_asset_ready':True,
                    'critical_ambiguity':False,'inferred_regions':['Contact patch'],'reason':'Small local completion fixture'}
            call.function.arguments=json.dumps(feedback)
        return replies


def check_online_acquisition_return(inferred=False):
    with tempfile.TemporaryDirectory(prefix='viga-acquisition-check-') as tmp:
        output=Path(tmp);transport=AcceptedTransport(inferred)
        result=asyncio.run(run_viga(output,fixture_calibration(output),key='local-test-not-a-key',
            endpoint='http://127.0.0.1:1/v1',rounds=4,transport=transport,
            online_context={'mode':'online','round':0}))
        assert transport.generations==1 and transport.verifications==1
        assert result['cycle_stop_reason']==('asset_ready_with_inference' if inferred else 'visible_geometry_accepted_acquire_view')
        assert result['verifications'][-1]['complete'] is False
        assert result['verifications'][-1]['artifact_ready'] is inferred
        assert (output/'scene.blend').is_file() and (output/'mesh.ply').is_file()
        return {'generator_budget':4,'actual_generator_calls':1,
            'visible_acceptance_returns_to_acquisition':not inferred,'declared_inference_can_finish':inferred,
            'complete_remains_false':True,'quality_claim':False}


def check_online_repair():
    for always_invalid in (False,True):
        with tempfile.TemporaryDirectory(prefix='viga-repair-check-') as tmp:
            output=Path(tmp);calibration=fixture_calibration(output)
            transport=RepairTransport(always_invalid)
            try:
                result=asyncio.run(run_viga(output,calibration,key='local-test-not-a-key',
                    endpoint='http://127.0.0.1:1/v1',rounds=1,transport=transport,
                    online_context={'mode':'online','round':0}))
            except RuntimeError as exc:
                assert always_invalid and 'did not produce a rendered and verified mesh' in str(exc)
                assert transport.generations==3 and not (output/'mesh.ply').exists()
            else:
                assert not always_invalid and transport.generations==2
                assert result['successful_executions']==1 and len(result['verifications'])==1
                assert len(result['generation_attempts'])==2
    return {'syntax_error_feedback_repaired':True,'failed_attempt_limit':3,'verified_updates_after_repair':1}


class NoOpTransport:
    """Actual repeated Blender assets must end acquisition edits as a no-op."""
    def __init__(self):self.calls=0;self.generations=0
    def call(self,role,client,args,num_candidates):
        self.calls+=1
        if role=='generator':
            self.generations+=1;name='execute_and_evaluate'
            arguments={'thought':'No-op fixture','code_diff':'Same candidate',
                'code':'import bpy\nbpy.ops.mesh.primitive_cube_add(size=0.04)'}
        else:
            name='end';arguments={'visual_difference':'Fixture still mismatched','edit_suggestion':'More evidence needed',
                'missing_views':'Unknown surface','visible_geometry_acceptable':False,'complete':False,
                'visible_part_checks':[{'part':'Fixture','view_ids':[0],'evidence_status':'visible',
                    'observed_shape':'Known fixture','generated_gray_shape':'Unchanged wrong fixture','matches_visible_evidence':False}],
                'next_view':{'azimuth_deg':0,'elevation_deg':0,'distance_m':.3,'holding_tilt_deg':0,'holding_yaw_deg':0,'reason':'Fixture'}}
        msg=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':f'noop_{self.calls}','type':'function',
            'function':{'name':name,'arguments':json.dumps(arguments)}}])
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])]


class CodeSeedContextTransport(NoOpTransport):
    def call(self, role, client, args, num_candidates):
        payload=json.dumps(args['messages'])
        if role=='observation_inventory':
            self.calls+=1
            arguments={'features':[{'description':'Fixture hypothetical relief','visible_geometry':'concave','view_ids':[0,1],
                'observed_evidence':'Synthetic fixture only','uncertainty':'Not real RGB',
                'image_regions':[{'view_id':v,'bbox_xyxy_1000':[490,490,510,510]} for v in (0,1)]}],'unresolved_surfaces':'Fixture only'}
            message=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':'inventory_fixture','type':'function',
                'function':{'name':'report_observed_features','arguments':json.dumps(arguments)}}])
            return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])]
        if role=='generator':
            assert 'CURRENT accepted paired render for calibrated view 0' in payload,'Code seed current gray render missing from generator request'
            assert any(p.get('type')=='image_url' for p in args['messages'][-1]['content'])
            assert 'Independent observation-only inventory' not in payload,'Inventory hypotheses directly biased geometry generation'
        if role=='verifier':
            assert 'Independent observation-only inventory' in payload
            assert 'Local candidate geometry, independent of projected color' in payload
            schema=next(t for t in args['tools'] if t['function']['name']=='end')['function']['parameters']
            assert 'inventory_checks' in schema['required']
        result=super().call(role,client,args,num_candidates)
        if role=='verifier':
            call=result[0].choices[0].message.tool_calls[0].function
            answer=json.loads(call.arguments)
            answer.update(visible_geometry_acceptable=True)
            for check in answer['visible_part_checks']:check['matches_visible_evidence']=True
            answer['inventory_checks']=[{'feature_id':'f00','judgment':'matches_visible_evidence','view_ids':[0,1],
                'observed_evidence':'Fixture observation','current_gray_evidence':'Intentionally false claimed recess','remaining_uncertainty':'Fixture only'}]
            call.arguments=json.dumps(answer)
        return result


def check_code_seed_render_context():
    with tempfile.TemporaryDirectory(prefix='viga-code-seed-check-') as tmp:
        output=Path(tmp);calibration=fixture_calibration(output);calibration.update(observation_inventory=True,inventory_geometry_diagnostics=True)
        transport=CodeSeedContextTransport()
        result=asyncio.run(run_viga(output,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,transport=transport,seed_code='import bpy\nbpy.ops.mesh.primitive_cube_add(size=0.04)',
            online_context={'mode':'online','round':1}))
        assert transport.generations==1
        assert result['checkpoint_history'][0]['source']=='previous_online_checkpoint_rerender'
        assert result['verifications'][-1]['inventory_audit']['all_features_addressed']
        assert result['verifications'][-1]['visible_geometry_acceptable'] is False
        assert result['verifications'][-1]['inventory_audit']['candidate_flat_patch_contradictions']==['f00']
        return {'real_Blender_and_upstream':True,'API_mocked':True,'code_seed_gray_images_reach_first_generator':True,
                'observation_inventory_role':'verification_only','inventory_mismatch_not_accepted':True,
                'flat_candidate_vetoes_false_API_relief_claim':True,'quality_claim':False}


def check_online_noop_return():
    with tempfile.TemporaryDirectory(prefix='viga-noop-check-') as tmp:
        output=Path(tmp);transport=NoOpTransport()
        result=asyncio.run(run_viga(output,fixture_calibration(output),key='local-test-not-a-key',
            endpoint='http://127.0.0.1:1/v1',rounds=4,transport=transport,online_context={'mode':'online','round':0}))
        assert transport.generations==3,result['generation_attempts']
        assert result['cycle_stop_reason']=='repeated_edit_contract_rejection'
        assert len(result['verifications'])==1
        assert result['verifications'][-1]['visible_geometry_acceptable'] is False
        assert 'mesh.ply' in result['accepted_asset_sha256']
        assert any(k.startswith('render/') for k in result['accepted_asset_sha256'])
        return {'actual_rendered_generations':1,'noops_rejected_before_render_and_verifier':2,'quality_remains_failed':True,
            'cycle_stop_reason':result['cycle_stop_reason']}


def check_solid_helper_wiring():
    class SolidTransport(NoOpTransport):
        def call(self,role,client,args,num_candidates):
            replies=super().call(role,client,args,num_candidates)
            if role=='generator':
                assert 'Checked metric mesh and solid helpers' in json.dumps(args['messages'])
                call=replies[0].choices[0].message.tool_calls[0]
                arguments=json.loads(call.function.arguments)
                arguments['code']=("body=solid_box('body',[-.02,-.015,-.01],[.02,.015,.01])\n"
                    "cutter=solid_cylinder('aperture','Z',.003,-.012,.012)\nsolid_boolean(body,cutter)\n")
                call.function.arguments=json.dumps(arguments)
            return replies
    with tempfile.TemporaryDirectory(prefix='viga-solid-check-') as tmp:
        output=Path(tmp);calibration=fixture_calibration(output);calibration['solid_tools']=True
        result=asyncio.run(run_viga(output,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,transport=SolidTransport(),online_context={'mode':'online','round':0}))
        import trimesh
        mesh=trimesh.load(output/'mesh.ply',force='mesh',process=False);mesh.merge_vertices(merge_tex=True,merge_norm=True)
        assert mesh.is_watertight and mesh.euler_number==0 and mesh.volume>0
        return {'real_Blender_wrapper':True,'helper_prompt_present':True,'closed_through_aperture_exported':True,
            'verified_executions':result['successful_executions'],'API_calls':0,'quality_claim':False}


def check_solid_rollback():
    """Real Boolean failures and an injected solver postcondition failure."""
    import os,subprocess,textwrap
    from policy.viga_adapter import BLENDER
    program=textwrap.dedent('''
        import sys
        sys.path.insert(0, SCRIPTS)
        import bpy
        import blender_solid_tools as solids
        bpy.ops.wm.read_factory_settings(use_empty=True)
        def box(name,lo=-.01,hi=.01):
            return solids.solid_box(name,(lo,lo,lo),(hi,hi,hi))
        body=box('body');cutter=box('containing_cutter',-.02,.02)
        original=body.data;original_cutter=cutter.data
        original_vertices=[tuple(v.co) for v in body.data.vertices]
        try:solids.solid_boolean(body,cutter,'DIFFERENCE')
        except ValueError:pass
        else:raise AssertionError('Empty result accepted')
        assert body.data is original and cutter.data is original_cutter
        assert [tuple(v.co) for v in body.data.vertices]==original_vertices
        assert len(body.modifiers)==0 and cutter.name in bpy.data.objects
        # Test the exact solver transaction directly: the public wrapper may
        # legitimately recover this injected numerical failure with Manifold.
        cutter=box('union_cutter',0,.02);original_cutter=cutter.data
        volume=solids._closed_volume;calls=[]
        def corrupt_result(obj):
            value=volume(obj);calls.append(value)
            return value*.01 if len(calls)==3 else value
        solids._closed_volume=corrupt_result
        try:
            try:solids._solid_boolean_exact(body,cutter,'UNION')
            except ValueError as exc:assert 'volume bounds' in str(exc)
            else:raise AssertionError('Shrinking union accepted')
        finally:solids._closed_volume=volume
        assert body.data is original and cutter.data is original_cutter
        assert len(body.modifiers)==0
        # A legitimate edit still commits and leaves a shared original mesh intact.
        peer=bpy.data.objects.new('shared_peer',original);bpy.context.collection.objects.link(peer)
        before=volume(body);solids.solid_boolean(body,cutter,'UNION',False)
        assert volume(body)>before and volume(body)<=before+volume(cutter)+1e-12
        assert peer.data is original and [tuple(v.co) for v in peer.data.vertices]==original_vertices
        assert cutter.data is original_cutter
        import numpy as np
        local=box('local_displacement',-.005,.005)
        coordinates=np.array([v.co[:] for v in local.data.vertices]);proposed=coordinates.copy();proposed[0]=coordinates[1]
        report=solids.safe_displace(local,proposed,max_displacement_m=.02)
        assert report['retracted_vertices']>0 and solids._closed_volume(local)>0
        assert np.allclose([v.co[:] for v in local.data.vertices],coordinates)
        # A split seam must retract as a group; partial retraction creates a
        # crack even though each individual triangle remains valid.
        seam=bpy.data.meshes.new('split_seam');seam.from_pydata(
            [(0,0,0),(.01,0,0),(0,.01,0),(0,0,0),(-.01,0,0),(0,-.01,0)],[],[(0,1,2),(3,4,5)])
        seam.update();seam_obj=bpy.data.objects.new('seam_object',seam);bpy.context.collection.objects.link(seam_obj)
        old=np.array([v.co[:] for v in seam.vertices]);move=old.copy();move[[0,3]]=old[1]
        solids.safe_displace(seam_obj,move,max_displacement_m=.02)
        assert np.array_equal(seam.vertices[0].co[:],seam.vertices[3].co[:])
        saved=np.array([v.co[:] for v in seam.vertices]);move=saved.copy();move[3,2]+=.001
        try:solids.safe_displace(seam_obj,move,max_displacement_m=.02)
        except ValueError as exc:assert 'seam' in str(exc)
        else:raise AssertionError('Cracked seam proposal accepted')
        assert np.array_equal(saved,np.array([v.co[:] for v in seam.vertices]))
        # Lock a group's open boundary while allowing its measured interior
        # to move; otherwise a shaft edit can tear its interface with a peer.
        grid=bpy.data.meshes.new('open_grid')
        xyz=[(x*.01,y*.01,0) for y in range(3) for x in range(3)]
        tri=[]
        for y in range(2):
            for x in range(2):
                k=y*3+x;tri.extend([(k,k+1,k+3),(k+1,k+4,k+3)])
        grid.from_pydata(xyz,[],tri);grid.update()
        patch=bpy.data.objects.new('boundary_locked_patch',grid);bpy.context.collection.objects.link(patch)
        before=np.array([v.co[:] for v in grid.vertices]);proposal=before.copy();proposal[:,2]+=.001
        report=solids.safe_displace(patch,proposal,preserve_open_boundaries=True)
        after=np.array([v.co[:] for v in grid.vertices]);outer=np.arange(9)!=4
        assert report['open_boundary_vertices_locked']==8
        assert np.array_equal(before[outer],after[outer]) and after[4,2]>.0009
        print('SOLID_TRANSACTION_OK')
    ''').replace('SCRIPTS',repr(str(ROOT/'scripts')))
    env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
    result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2',
        '--python-exit-code','1','--python-expr',program],capture_output=True,text=True,env=env,timeout=90)
    assert result.returncode==0 and 'SOLID_TRANSACTION_OK' in result.stdout,(result.stdout+result.stderr)[-4000:]
    return {'real_Blender':True,'API_calls':0,'empty_difference_restored':True,
        'collapsed_local_faces_retracted':True,
        'open_boundary_locked_with_interior_edit':True,
        'shrinking_union_fault_injection_restored':True,'valid_union_committed':True,
        'shared_mesh_preserved':True,'quality_claim':False}


def check_material_prior():
    """Unknown RGB regions retain UV image and procedural base color."""
    import os,subprocess,textwrap
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='texture-prior-check-') as directory:
        program=textwrap.dedent('''            import sys,json
            from pathlib import Path
            sys.path.insert(0,SCRIPTS)
            import bpy,numpy as np
            from blender_observed_texture import bake_material_prior,bake_observed_texture
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_plane_add(size=.04)
            obj=bpy.context.object
            prior=obj.data.uv_layers.active;prior.name='OriginalUV'
            for loop in prior.data:loop.uv=(.25,.5)
            material=bpy.data.materials.new('UV_prior');material.use_nodes=True
            obj.data.materials.append(material)
            image=bpy.data.images.new('PriorImage',width=16,height=16)
            pixels=np.ones((16,16,4),np.float32);pixels[:,:,:3]=[0,0,1];pixels[:,:8,:3]=[1,0,0]
            image.pixels.foreach_set(pixels.ravel())
            node=material.node_tree.nodes.new('ShaderNodeTexImage');node.image=image;node.interpolation='Closest'
            material.node_tree.links.new(node.outputs['Color'],material.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
            # Destination UV is deliberately unrelated to the authored image UV.
            dest=obj.data.uv_layers.new(name='Destination');obj.data.uv_layers.active=dest;prior.active_render=True
            for loop,uv in zip(dest.data,((0,0),(1,0),(1,1),(0,1))):loop.uv=uv
            rgb,audit=bake_material_prior([obj],'Destination',32)
            assert np.max(np.abs(rgb[3:-3,3:-3]-[1,0,0]))<.02,('original UV lost',rgb[16,16])
            # Procedural color is preserved, even though diffuse_color is gray.
            material.node_tree.links.remove(material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].links[0])
            checker=material.node_tree.nodes.new('ShaderNodeTexChecker');checker.inputs['Scale'].default_value=4
            checker.inputs['Color1'].default_value=(0,1,0,1);checker.inputs['Color2'].default_value=(1,1,0,1)
            uvnode=material.node_tree.nodes.new('ShaderNodeUVMap');uvnode.uv_map='Destination'
            material.node_tree.links.new(uvnode.outputs['UV'],checker.inputs['Vector'])
            material.node_tree.links.new(checker.outputs['Color'],material.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
            rgb,audit=bake_material_prior([obj],'Destination',32)
            assert rgb[3:-3,3:-3,0].std()>.3 and rgb[3:-3,3:-3,1].mean()>.98
            # Full projector with no observed pixels must retain this pattern.
            out=Path(OUTPUT);np.save(out/'mask.npy',np.zeros((16,16),bool))
            image.filepath_raw=str(out/'input.png');image.file_format='PNG';image.save()
            observation={'rgb':str(out/'input.png'),'mask_npy':str(out/'mask.npy'),
                'intrinsics':[20,20,8,8],'camera_pos_xyz':[0,0,.2],'camera_quat_wxyz':[0,1,0,0],
                'object_pos_xyz':[0,0,0],'object_quat_wxyz':[1,0,0,0]}
            report=bake_observed_texture([obj],[observation],out,quality='gutters')
            assert report['observed_texel_fraction']==0
            result=bpy.data.images.load(str(out/'texture.png'),check_existing=False)
            values=np.array(result.pixels[:]).reshape(result.size[1],result.size[0],4)
            assert values[...,0].std()>.2 and values[...,1].max()>.98
            assert len(obj.data.uv_layers)==1 and obj.data.uv_layers[0].active_render
            # Material-slot identity must survive temporary baking materials.
            blue=bpy.data.materials.new('second_slot');blue.use_nodes=True
            blue.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0,0,1,1)
            obj.data.materials.append(blue);obj.data.polygons[1].material_index=1
            indices=[p.material_index for p in obj.data.polygons];original_slots=list(obj.data.materials)
            rgb,audit=bake_material_prior([obj],obj.data.uv_layers[0].name,44)
            assert [p.material_index for p in obj.data.polygons]==indices
            assert list(obj.data.materials)==original_slots
            assert rgb[5,27,2]>.98 and rgb[5,27,1]<.02,(rgb[5,27],indices)
            # Shader mixtures preserve their color factors and input-slot identity.
            out=blue.node_tree.nodes['Material Output'];mix=blue.node_tree.nodes.new('ShaderNodeMixShader')
            red=blue.node_tree.nodes.new('ShaderNodeEmission');red.inputs['Color'].default_value=(1,0,0,1)
            mix.inputs[0].default_value=.5
            blue.node_tree.links.new(blue.node_tree.nodes['Principled BSDF'].outputs[0],mix.inputs[1])
            blue.node_tree.links.new(red.outputs[0],mix.inputs[2])
            blue.node_tree.links.new(mix.outputs[0],out.inputs['Surface'])
            rgb,audit=bake_material_prior([obj],obj.data.uv_layers[0].name,44)
            assert np.max(np.abs(rgb[5,27]-[.735357,.0,.735357]))<.025,rgb[5,27]
            # Unsupported transmission still fails explicitly.
            glass=blue.node_tree.nodes.new('ShaderNodeBsdfGlass')
            blue.node_tree.links.new(glass.outputs[0],out.inputs['Surface'])
            old_engine=bpy.context.scene.render.engine
            try:bake_material_prior([obj],obj.data.uv_layers[0].name,44)
            except ValueError as exc:assert 'Unsupported agent prior shader' in str(exc)
            else:raise AssertionError('Unsupported shader silently flattened')
            assert list(obj.data.materials)==original_slots and bpy.context.scene.render.engine==old_engine
            # Dense 8-pixel triangle tiles must preserve color on raster edges.
            bpy.ops.wm.read_factory_settings(use_empty=True)
            mesh=bpy.data.meshes.new('edge_fixture');mesh.from_pydata([(0,0,0),(1,0,0),(0,1,0)],[],[(0,1,2)])
            triangle=bpy.data.objects.new('edge_fixture',mesh);bpy.context.collection.objects.link(triangle)
            uv=mesh.uv_layers.new(name='Destination')
            for loop,xy in zip(uv.data,((1.5/8,1.5/8),(6.5/8,1.5/8),(1.5/8,6.5/8))):loop.uv=xy
            white=bpy.data.materials.new('white');white.use_nodes=True
            white.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(1,1,1,1);mesh.materials.append(white)
            rgb,_=bake_material_prior([triangle],'Destination',8)
            edge=np.array([rgb[y,x] for y in range(1,7) for x in range(1,7) if x+y<=7])
            assert edge.min()>.98,('black triangle seams',edge.min())
            print('MATERIAL_PRIOR_OK')
        ''').replace('SCRIPTS',repr(str(ROOT/'scripts'))).replace('OUTPUT',repr(directory))
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2',
            '--python-exit-code','1','--python-expr',program],capture_output=True,text=True,env=env,timeout=120)
        assert result.returncode==0 and 'MATERIAL_PRIOR_OK' in result.stdout,(result.stdout+result.stderr)[-4500:]
        return {'real_Blender':True,'API_calls':0,'original_UV_image_preserved':True,
            'procedural_color_preserved':True,'mixed_shader_color_preserved':True,'triangle_bake_edges_preserved':True,
            'empty_observation_keeps_prior':True,'quality_claim':False}


def check_appearance_ownership():
    """A new blue material must survive export despite old red RGB evidence."""
    import os,subprocess
    from policy.viga_adapter import BLENDER,configure_appearance
    with tempfile.TemporaryDirectory(prefix='appearance-owner-') as d:
        root=Path(d);inputs=root/'inputs';inputs.mkdir()
        Image.new('RGB',(64,64),'red').save(inputs/'observed.png');np.save(inputs/'mask.npy',np.ones((64,64),bool))
        code=root/'build.py';code.write_text("import bpy\nbpy.ops.mesh.primitive_plane_add(size=.04)\nobj=bpy.context.object\nmat=bpy.data.materials.new('agent_blue');mat.use_nodes=True\nmat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0,0,1,1)\nmat.diffuse_color=(0,0,1,1);obj.data.materials.append(mat)\n")
        observation={'rgb':str(inputs/'observed.png'),'mask_npy':str(inputs/'mask.npy'),
            'intrinsics':[200,200,32,32],'camera_pos_xyz':[0,0,.2],'camera_quat_wxyz':[0,1,0,0],
            'object_pos_xyz':[0,0,0],'object_quat_wxyz':[1,0,0,0],'clean_geometry_reference':True}
        view={'id':0,'width':64,'height':64,'intrinsics':observation['intrinsics'],
            'camera_position_object':[0,0,.2],'camera_rotation_ros_to_object':[[1,0,0],[0,-1,0],[0,0,-1]]}
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        values={}
        for mode in ('authored','observed_rgb'):
            output=root/mode;output.mkdir()
            cal={'appearance_mode':mode,'texture_quality':'gutters','views':[view],'color_observations':[observation]}
            configure_appearance(cal);path=inputs/'cameras.json';path.write_text(json.dumps(cal))
            result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1',
                '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(code),str(output/'renders'),str(output/'scene.blend'),str(path)],
                capture_output=True,text=True,env=env,timeout=120)
            assert result.returncode==0,(result.stdout+result.stderr)[-2500:]
            pixel=np.array(Image.open(output/'renders/view_0.png'))[32,32,:3];values[mode]=pixel.tolist()
        assert values['authored'][2]>240 and values['authored'][0]<10,values
        assert values['observed_rgb'][0]>240 and values['observed_rgb'][2]<10,values
        # Export baking must not collapse the editable checkpoint to its one
        # atlas material. A continuation needs the actual agent shader graph.
        state=json.loads((root/'authored/checkpoint_state.json').read_text())
        assert state['objects'][0]['materials']==['agent_blue'],state
        inspect="import bpy\nbpy.ops.wm.open_mainfile(filepath="+repr(str(root/'authored/scene.blend'))+")\nobj=next(o for o in bpy.context.scene.objects if o.type=='MESH')\nassert obj.data.materials[0].name=='agent_blue'\nassert obj.data.materials[0].node_tree.nodes.get('Principled BSDF') is not None\nprint('EDITABLE_SHADER_PRESERVED')\n"
        check=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python-expr',inspect],capture_output=True,text=True,env=env,timeout=60)
        assert check.returncode==0 and 'EDITABLE_SHADER_PRESERVED' in check.stdout,(check.stdout+check.stderr)[-2500:]
        # A visible material failure can be repaired while a separate shape
        # failure stays pending. The real executor must still freeze geometry.
        import hashlib,shutil
        from policy.geometry_feedback import edit_contract,modeling_finished
        feedback={'visible_geometry_acceptable':False,'next_edit_domain':'appearance',
            'visible_part_checks':[{'part':'shape','view_ids':[0],'matches_visible_evidence':False}],
            'appearance_checks':[{'part':'color','view_ids':[0],'matches_visible_evidence':False}]}
        contract=edit_contract(feedback);assert contract['stage']=='appearance' and not modeling_finished(feedback)
        retained=inputs/'prior_scene.blend';shutil.copy2(root/'authored/scene.blend',retained)
        cal={'appearance_mode':'authored','scene_edit_mode':'incremental','texture_quality':'gutters','views':[view],
            'edit_contract':contract,'retained_scene':{'filename':retained.name,'sha256':hashlib.sha256(retained.read_bytes()).hexdigest()}}
        path=inputs/'priority.json';path.write_text(json.dumps(cal));edited=root/'edit_color.py'
        green="import bpy\nobj=next(o for o in bpy.context.scene.objects if o.type=='MESH')\nobj.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0,1,0,1)\n"
        for bad in (False,True):
            output=root/('forbidden_shape' if bad else 'material_priority');output.mkdir()
            edited.write_text(green+("obj.location.x += .001\n" if bad else ''))
            process=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1',
                '--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(edited),str(output/'renders'),str(output/'scene.blend'),str(path)],
                capture_output=True,text=True,env=env,timeout=120)
            if bad:
                assert process.returncode!=0 and not (output/'scene.blend').exists(),(process.stdout+process.stderr)[-1500:]
            else:
                assert process.returncode==0,(process.stdout+process.stderr)[-1500:]
                pixel=np.array(Image.open(output/'renders/view_0.png'))[32,32,:3]
                assert pixel[1]>240 and pixel[2]<10,pixel
        # Thin nearby surfaces: a sparse 2 mm z-buffer gate can paint both
        # layers, even though only the front one is visible to this camera.
        program='''import bpy,sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,SCRIPTS)
from blender_observed_texture import bake_observed_texture
results={}
for quality in ('protected_clean','adaptive_clean'):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh=bpy.data.meshes.new('two_layers');mesh.from_pydata([(-.02,-.02,0),(.02,-.02,0),(0,.02,0),(-.02,-.02,.001),(.02,-.02,.001),(0,.02,.001)],[],[(0,1,2),(3,4,5)])
    obj=bpy.data.objects.new('two_layers',mesh);bpy.context.collection.objects.link(obj)
    material=bpy.data.materials.new('blue');material.diffuse_color=(0,0,1,1);mesh.materials.append(material)
    out=Path(OUTPUT)/quality;out.mkdir()
    results[quality]=bake_observed_texture([obj],[OBSERVATION],out,quality=quality)
assert results['protected_clean']['observed_texel_fraction']>.95,results['protected_clean']['observed_texel_fraction']
assert .45<results['adaptive_clean']['observed_texel_fraction']<.55,results['adaptive_clean']['observed_texel_fraction']
assert results['adaptive_clean']['model_ray_visibility']['occluded_or_missed']>0
print('VISIBILITY_RESULT',json.dumps({q:{k:r[k] for k in ('observed_texel_fraction','model_ray_visibility')} for q,r in results.items()}))
'''.replace('SCRIPTS',repr(str(ROOT/'scripts'))).replace('OUTPUT',repr(str(root))).replace('OBSERVATION',repr(observation))
        process=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python-expr',program],capture_output=True,text=True,env=env,timeout=120)
        assert process.returncode==0,(process.stdout+process.stderr)[-3500:]
        visibility=json.loads(next(x.split('VISIBILITY_RESULT ',1)[1] for x in process.stdout.splitlines() if x.startswith('VISIBILITY_RESULT ')))
        return {'real_Blender':True,'API_calls':0,'edited_color_after_export':values,
            'material_priority_with_unresolved_geometry':True,'priority_cannot_change_frozen_geometry':True,
            'default_authored_preserves_edit':True,'projection_ablation_reproduces_overwrite':True,
            'editable_checkpoint_preserves_material_names_and_shader_nodes':True,
            'thin_surface_visibility':visibility,'target_asset_quality_claim':False}


def check_fresh_incremental_material_state():
    """First generation becomes editable state; failed baking rolls back it all."""
    from policy.viga_adapter import configure_appearance,BLENDER
    import subprocess,os,hashlib
    class Incremental:
        def __init__(self):self.calls=0;self.generations=0
        def call(self,role,client,args,num_candidates):
            self.calls+=1
            if role=='generator':
                self.generations+=1;name='execute_and_evaluate'
                if self.generations>=2:
                    # Check actual pixels presented to the next code writer,
                    # not just the presence of a reassuring prompt string.
                    import base64,io
                    last=args['messages'][-1]['content']
                    assert 'CURRENT ACCEPTED ASSET' in last[0]['text']
                    images=[p['image_url']['url'] for p in last if p.get('type')=='image_url']
                    assert len(images)==2
                    panel=Image.open(io.BytesIO(base64.b64decode(images[0].split(',',1)[1]))).convert('RGB')
                    expected=Image.open(output/'renders'/str(self.generations-1)/'geometry/view_0.png').convert('RGB')
                    w,h=expected.size
                    assert np.array_equal(np.array(panel)[24:24+h,w:2*w],np.array(expected)),'Generator saw stale geometry'
                    assert not any(p.get('type')=='image_url' for m in args['messages'][2:-1]
                        if isinstance(m.get('content'),list) for p in m['content']),'Historical generated pictures leaked into current input'
                if self.generations==1:
                    code="import bpy\nbpy.ops.mesh.primitive_cube_add(size=.04)\nobj=bpy.context.object;obj.name='Body'\nmat=bpy.data.materials.new('BodyFur');mat.use_nodes=True\nmat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.2,.1,.02,1)\nobj.data.materials.append(mat)\nobj['stable_part_id']='body'\n"
                elif self.generations==2:
                    assert 'only the NEW incremental edit' in json.dumps(args['messages'])
                    code="import bpy\nobj=bpy.data.objects['Body']\nassert obj['stable_part_id']=='body'\nassert obj.data.materials[0].name=='BodyFur'\nassert obj.data.materials[0].node_tree.nodes.get('Principled BSDF') is not None\nobj.dimensions=(.06,.06,.06)\n"
                else:
                    code="import bpy\nobj=bpy.data.objects['Body']\nmat=obj.data.materials[0]\nnode=mat.node_tree.nodes.new('ShaderNodeBsdfGlass')\nmat.node_tree.links.new(node.outputs[0],mat.node_tree.nodes['Material Output'].inputs['Surface'])\n"
                fields={'thought':'Fixture incremental edit','code_diff':'Fixture state check','code':code}
            else:
                from utils.common import get_image_base64
                context_image=get_image_base64(str(output/'inputs/qualitative_fixture.png'))
                assert any(p.get('type')=='image_url' and p['image_url']['url']==context_image
                    for m in args['messages'] if isinstance(m.get('content'),list) for p in m['content']),'Verifier lost qualitative RGB seen by generator'
                name='end';fields={'visible_geometry_acceptable':self.generations>=2,'complete':False,
                    'visible_part_checks':[{'part':'Body','view_ids':[0,1],'matches_visible_evidence':self.generations>=2}],
                    'appearance_checks':[{'part':'BodyFur','view_ids':[0,1],'matches_visible_evidence':False}],
                    'completion_assessment':{'next_action':'edit','critical_ambiguity':False,'useful_asset_ready':False,'inferred_regions':[]},
                    'visual_difference':'Fixture discrepancy','edit_suggestion':'Continue editing the same named part','missing_views':'none'}
            msg=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':'incremental_'+str(self.calls),'type':'function','function':{'name':name,'arguments':json.dumps(fields)}}])
            return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])]
    with tempfile.TemporaryDirectory(prefix='fresh-incremental-') as d:
        output=Path(d);cal=fixture_calibration(output);configure_appearance(cal);cal['texture_quality']='gutters'
        Image.new('RGB',(96,64),(173,23,41)).save(output/'inputs/qualitative_fixture.png')
        cal['semantic_context_views']=[{'id':'context_0','image':'qualitative_fixture.png',
            'role':'Fixture qualitative RGB only; no metric pose or calibrated view ID.'}]
        transport=Incremental()
        result=asyncio.run(run_viga(output,cal,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',rounds=3,transport=transport,online_context={'mode':'online','round':0}))
        assert result['successful_executions']==2 and result['accepted_execution']==2,result['generation_attempts']
        for file in ('scene.blend','mesh.obj','mesh.ply','texture.png','checkpoint_state.json','editable_geometry.npz'):
            assert hashlib.sha256((output/file).read_bytes()).digest()==hashlib.sha256((output/'renders/2'/file).read_bytes()).digest(),file
        assert not (output/'.candidate_scene.blend').exists()
        assert not (output/'.candidate_editable_geometry.npz').exists()
        inspect="import bpy\nbpy.ops.wm.open_mainfile(filepath="+repr(str(output/'scene.blend'))+")\nobj=bpy.data.objects['Body']\nassert obj.data.materials[0].name=='BodyFur'\nassert obj.data.materials[0].node_tree.nodes.get('Principled BSDF') is not None\nassert all(abs(d-.06)<1e-6 for d in obj.dimensions)\nassert not any(n.type=='BSDF_GLASS' for n in obj.data.materials[0].node_tree.nodes)\n"
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        p=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python-expr',inspect],capture_output=True,text=True,env=env,timeout=60)
        assert p.returncode==0,(p.stdout+p.stderr)[-2500:]
        return {'real_Blender_and_upstream':True,'API_calls':0,'fresh_initialization_then_incremental_edit':True,
            'named_material_nodes_preserved_across_two_executions':True,'unsupported_material_bake_restores_all_accepted_files':True,
            'current_gray_pixels_reached_next_generator_twice':True,'verifier_receives_qualitative_RGB':True,
            'quality_claim':False}


def check_surface_patch():
    """Local cap/dent edits preserve UV, outside vertices and named state."""
    import os,subprocess,textwrap
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='surface-patch-check-') as directory:
        code=textwrap.dedent('''
            import sys,json
            sys.path.insert(0,SCRIPTS)
            import bpy,numpy as np
            from blender_solid_tools import shape_surface_patch
            bpy.ops.wm.read_factory_settings(use_empty=True)
            n=81;xy=np.linspace(-.025,.025,n)
            vertices=[(x,y,0) for y in xy for x in xy];faces=[]
            for y in range(n-1):
                for x in range(n-1):
                    a=y*n+x;faces.extend([(a,a+1,a+n+1),(a,a+n+1,a+n)])
            mesh=bpy.data.meshes.new('fixture');mesh.from_pydata(vertices,[],faces);mesh.update()
            obj=bpy.data.objects.new('Body',mesh);bpy.context.collection.objects.link(obj)
            uv=mesh.uv_layers.new(name='PreservedUV')
            for face in mesh.polygons:
                for li in face.loop_indices:
                    v=mesh.vertices[mesh.loops[li].vertex_index].co;uv.data[li].uv=(v.x*10+.5,v.y*10+.5)
            before=np.array([v.co[:] for v in mesh.vertices]);old_uv=np.array([v.uv[:] for v in uv.data])
            material=bpy.data.materials.new('PreservedMaterial');mesh.materials.append(material)
            kwargs=dict(name='muzzle',center_xyz=[0,0,0],normal_xyz=[0,0,1],tangent_xyz=[1,0,0],
                radii_uv=[.012,.008],depth_interval_m=[-.001,.001],height_m=.003,max_displacement_m=.004)
            report=shape_surface_patch(obj,**kwargs)
            after=np.array([v.co[:] for v in mesh.vertices]);center=(n*n)//2
            assert abs(after[center,2]-.003)<1e-8
            outside=(before[:,0]/.012)**2+(before[:,1]/.008)**2>=1
            assert np.array_equal(after[outside],before[outside])
            assert np.array_equal(old_uv,np.array([v.uv[:] for v in uv.data])) and mesh.materials[0]==material
            mesh.vertices[0].co.z=.001
            stable=np.array([v.co[:] for v in mesh.vertices]);shape_surface_patch(obj,**kwargs)
            assert np.max(np.abs(stable-np.array([v.co[:] for v in mesh.vertices])))<1e-8
            bpy.ops.wm.save_as_mainfile(filepath=CHECKPOINT)
            bpy.ops.wm.open_mainfile(filepath=CHECKPOINT);obj=bpy.data.objects['Body']
            shape_surface_patch(obj,**kwargs)
            assert np.max(np.abs(stable-np.array([v.co[:] for v in obj.data.vertices])))<1e-8
            kwargs['height_m']=-.001;shape_surface_patch(obj,**kwargs)
            assert abs(obj.data.vertices[center].co.z+.001)<1e-8
            assert abs(obj.data.vertices[0].co.z-.001)<1e-8
            # A face-safe but mostly unapplied profile must not be committed.
            import blender_solid_tools as tools
            saved=np.array([v.co[:] for v in obj.data.vertices]);original=tools.safe_displace
            def incomplete(*args,**kw):
                obj.data.vertices[center].co.z+=.0002
                return {'retracted_vertices':500,'maximum_displacement_m':.0002}
            tools.safe_displace=incomplete;kwargs['height_m']=.003
            try:
                try:shape_surface_patch(obj,**kwargs)
                except ValueError as exc:assert 'input restored' in str(exc)
                else:raise AssertionError('Partially applied profile accepted')
            finally:tools.safe_displace=original
            assert np.array_equal(saved,np.array([v.co[:] for v in obj.data.vertices]))
            print('SURFACE_PATCH_OK',json.dumps(report))
        ''').replace('SCRIPTS',repr(str(ROOT/'scripts'))).replace('CHECKPOINT',repr(str(Path(directory)/'state.blend')))
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.getenv('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2',
            '--python-exit-code','1','--python-expr',code],env=env,capture_output=True,text=True,timeout=120)
        assert result.returncode==0 and 'SURFACE_PATCH_OK' in result.stdout,(result.stdout+result.stderr)[-4000:]
        return {'real_Blender':True,'API_calls':0,'convex_and_concave_profile':True,'UV_materials_and_outside_vertices_preserved':True,
                'repeat_and_saved_scene_no_drift':True,'incomplete_profile_rolled_back':True,'new_target_accuracy_claim':False}


def check_scene_continuation():
    """Real rendering across two online cycles; no model/network calls."""
    from online_model_step import prepare_geometry_context
    import hashlib,trimesh
    class StateTransport(NoOpTransport):
        def __init__(self,code):super().__init__();self.code=code
        def call(self,role,client,args,num_candidates):
            result=super().call(role,client,args,num_candidates)
            if role=='generator':
                call=result[0].choices[0].message.tool_calls[0].function
                fields=json.loads(call.arguments);fields['code']=self.code;call.arguments=json.dumps(fields)
            return result
    initial_code=("import bpy\nbpy.ops.mesh.primitive_cube_add(size=.04)\nbody=bpy.context.object\nbody.name='Body'\n"
        "parent=bpy.data.objects.new('AssetRoot',None)\nbpy.context.collection.objects.link(parent)\n"
        "body.parent=parent\nparent.location.x=.002\n"
        "m=bpy.data.materials.new('AuthoredPattern');m.use_nodes=True\nbody.data.materials.append(m)\n"
        "tex=m.node_tree.nodes.new('ShaderNodeTexImage')\nim=bpy.data.images.new('AuthoredImage',width=16,height=16)\n"
        "im.pixels.foreach_set([c for y in range(16) for x in range(16) for c in ((.8,.1,.02,1) if x<8 else (.02,.2,.8,1))])\n"
        "tex.image=im\nchecker=m.node_tree.nodes.new('ShaderNodeTexChecker');checker.inputs['Scale'].default_value=9\n"
        "mix=m.node_tree.nodes.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.5\n"
        "m.node_tree.links.new(tex.outputs['Color'],mix.inputs[1]);m.node_tree.links.new(checker.outputs['Color'],mix.inputs[2])\n"
        "m.node_tree.links.new(mix.outputs[0],m.node_tree.nodes['Principled BSDF'].inputs['Base Color'])\n")
    with tempfile.TemporaryDirectory(prefix='scene-state-check-') as tmp:
        root=Path(tmp);first=root/'first';first.mkdir();calibration=fixture_calibration(first)
        initial=asyncio.run(run_viga(first,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,transport=StateTransport(initial_code),online_context={'mode':'online','round':0}))
        mesh=trimesh.load(first/'mesh.ply',force='mesh',process=False)
        originals=[np.array(Image.open(p)) for p in initial['latest_images']]
        second=root/'second';second.mkdir();calibration=fixture_calibration(second)
        historic='raise RuntimeError("Historical non-idempotent edits must not execute")'
        code,_=prepare_geometry_context(first,second,calibration,'code',historic,first/'mesh.ply')
        first.rename(root/'unavailable_original')
        result=asyncio.run(run_viga(second,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,seed_code=code,transport=StateTransport("import bpy\nbpy.data.objects['Body'].scale *= 4"),
            online_context={'mode':'online','round':1}))
        assert result['checkpoint_history'][0]['source']=='previous_online_checkpoint_rerender'
        assert result['checkpoint_history'][1]['accepted'] is False
        final=trimesh.load(second/'mesh.ply',force='mesh',process=False)
        np.testing.assert_allclose(mesh.vertices,final.vertices,atol=1e-7)
        errors=[float(np.abs(a.astype(float)-np.array(Image.open(b)).astype(float)).max()) for a,b in zip(originals,result['latest_images'])]
        assert max(errors)<=1,errors
        audit=json.loads((second/'state_import.json').read_text());names={o['name']:o for o in audit['objects']}
        assert 'AssetRoot' in names and names['Body']['UV_layers'] and names['Body']['materials']
        third=root/'corrupt';third.mkdir();bad_calibration=fixture_calibration(third)
        bad_calibration.update(retained_scene=calibration['retained_scene'],previous_code_is_context=True)
        checkpoint_name=calibration['retained_scene']['filename']
        (third/'inputs'/checkpoint_name).write_bytes((second/'inputs'/checkpoint_name).read_bytes()+b'corrupted')
        transport=StateTransport('import bpy')
        try:asyncio.run(run_viga(third,bad_calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,seed_code=code,transport=transport,online_context={'mode':'online','round':2}))
        except RuntimeError as exc:assert 'could not be re-rendered' in str(exc)
        else:raise AssertionError('Corrupt scene accepted')
        assert transport.calls==0
        class IncrementalTransport(NoOpTransport):
            def call(self,role,client,args,num_candidates):
                replies=super().call(role,client,args,num_candidates)
                if role=='generator':
                    fn=replies[0].choices[0].message.tool_calls[0].function
                    fields=json.loads(fn.arguments)
                    fields['code']=("import bpy\nbpy.data.objects['Body']['FirstAcceptedEdit']=7" if self.generations==1 else
                        "import bpy\nassert bpy.data.objects['Body']['FirstAcceptedEdit']==7\nbpy.data.objects['Body']['SecondAcceptedEdit']=9")
                    fn.arguments=json.dumps(fields)
                else:
                    fn=replies[0].choices[0].message.tool_calls[0].function;fields=json.loads(fn.arguments)
                    fields['visible_geometry_acceptable']=True
                    for check in fields['visible_part_checks']:check['matches_visible_evidence']=True
                    fields['completion_assessment']={'next_action':'edit','useful_asset_ready':False,'critical_ambiguity':False,
                        'inferred_regions':[],'reason':'Appearance still requires work in this state-continuation fixture.'}
                    fn.arguments=json.dumps(fields)
                return replies
        fourth=root/'incremental';fourth.mkdir();incremental_cal=fixture_calibration(fourth)
        original=root/'unavailable_original'
        incremental_seed,_=prepare_geometry_context(original,fourth,incremental_cal,'code',historic,original/'mesh.ply')
        incremental=asyncio.run(run_viga(fourth,incremental_cal,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=2,seed_code=incremental_seed,transport=IncrementalTransport(),online_context={'mode':'online','round':2}))
        assert len(incremental['verifications'])==2
        assert all(a['new_rendered_executions']==1 for a in incremental['generation_attempts'])
        fifth=root/'material_name_collision';fifth.mkdir();export_cal=fixture_calibration(fifth)
        export_cal.update(appearance_mode='authored',texture_quality='gutters')
        asyncio.run(run_viga(fifth,export_cal,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=1,transport=StateTransport(initial_code.replace('AuthoredPattern','ObservedRGB_Unlit'))))
        used={line[7:].strip() for line in (fifth/'mesh.obj').read_text().splitlines() if line.startswith('usemtl ')}
        defined={line[7:].strip() for line in (fifth/'mesh.mtl').read_text().splitlines() if line.startswith('newmtl ')}
        assert used==defined and len(used)==1 and next(iter(used))!='ObservedRGB_Unlit',(used,defined)
        assert 'map_Kd texture.png' in (fifth/'mesh.mtl').read_text()
        return {'real_Blender':True,'API_calls':0,'same_geometry_after_resume':True,
            'same_render_max_channel_difference':max(errors),'UV_image_procedural_color_and_parent_restored':True,
            'original_directory_unavailable':True,'rejected_edit_restores_scene':True,
            'corrupt_checkpoint_rejected_before_model_request':True,'next_edit_preserves_latest_accepted_edit':True,
            'OBJ_material_suffix_matches_after_bake':True,'quality_claim':False}


def check_rgb_support_rollback():
    class SupportTransport(NoOpTransport):
        def call(self,role,client,args,num_candidates):
            replies=super().call(role,client,args,num_candidates)
            if role=='generator' and self.generations==2:
                call=replies[0].choices[0].message.tool_calls[0];arguments=json.loads(call.function.arguments)
                arguments['code']='import bpy\nbpy.ops.mesh.primitive_cube_add(size=0.06)'
                call.function.arguments=json.dumps(arguments)
            return replies
    with tempfile.TemporaryDirectory(prefix='viga-support-check-') as tmp:
        import trimesh
        output=Path(tmp);calibration=fixture_calibration(output);cloud=output/'stereo';cloud.mkdir()
        points,_=trimesh.sample.sample_surface(trimesh.creation.box(extents=[.04]*3),15000,seed=4)
        np.savez(cloud/'target_points.npz',xyz=points)
        (cloud/'protocol.json').write_text(json.dumps({'GT_used_for_generation':False,'sensor_depth_used':False,'records':[{'step':0}]}))
        calibration['_measurement_io']={'mvs':str(cloud),'cutoff':0}
        result=asyncio.run(run_viga(output,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',
            rounds=2,transport=SupportTransport(),online_context={'mode':'online','round':0}))
        before,after=result['checkpoint_history']
        assert after['clean_reference_iou']>before['clean_reference_iou']
        assert not after['accepted'] and not after['RGB_support_preserved']
        assert np.allclose(trimesh.load(output/'mesh.ply',force='mesh',process=False).extents,.04,atol=1e-6)
        return {'real_Blender':True,'API_calls':0,'better_silhouette_but_worse_RGB_geometry_rejected':True,
            'previous_mesh_restored':True,'quality_claim':False}


def check_surface_edit_tools():
    """Real property-preserving solid edits and bounded material inference."""
    import subprocess,os,textwrap
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='local-asset-tools-') as directory:
        output=Path(directory)
        code=textwrap.dedent('''
            import sys,json
            from pathlib import Path
            sys.path.insert(0,SCRIPTS)
            import bpy,numpy as np
            from blender_solid_tools import solid_box,solid_cylinder,solid_boolean_manifold,solid_replace_region,remesh_surface,material_color_patch,scene_geometry_signature
            from blender_observed_texture import bake_observed_texture,linear_to_srgb
            bpy.ops.wm.read_factory_settings(use_empty=True)
            def color(name,rgb):
                m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;n.clear()
                emission=n.new('ShaderNodeEmission');emission.inputs['Color'].default_value=(*rgb,1)
                out=n.new('ShaderNodeOutputMaterial');m.node_tree.links.new(emission.outputs[0],out.inputs['Surface'])
                return m
            target=solid_box('Body',[-.02,-.02,-.02],[.02,.02,.02]);target.data.materials.append(color('Red',(1,0,0)))
            uv=target.data.uv_layers.new(name='SeamedUV');source_uv=[]
            for face in target.data.polygons:
                value=(.1+face.index*.1,.2+face.index*.05);source_uv.append(value)
                for li in face.loop_indices:uv.data[li].uv=value
            # Linked sibling and shared material must remain untouched.
            sibling=target.copy();sibling.data=target.data;bpy.context.collection.objects.link(sibling)
            sibling.hide_render=True;old_data=sibling.data
            cutter=solid_box('Patch',[.01,-.01,-.01],[.03,.01,.01]);cutter.data.materials.append(color('Blue',(0,0,1)))
            uv=cutter.data.uv_layers.new(name='SeamedUV')
            for p in uv.data:p.uv=(.9,.8)
            extra=target.data.uv_layers.new(name='UnsupportedSecondUV')
            try:solid_boolean_manifold(target,cutter,'UNION');raise AssertionError('Expected additional UV rejection')
            except ValueError as error:assert 'one UV layer' in str(error),str(error)
            assert target.data==old_data and cutter.name in bpy.data.objects
            target.data.uv_layers.remove(extra)
            solid_boolean_manifold(target,cutter,'UNION')
            assert sibling.data==old_data and target.data!=old_data
            assert len(target.data.materials)==2 and target['last_volume_after_m3']>target['last_volume_before_m3']
            for face in target.data.polygons:
                values=np.array([target.data.uv_layers.active.data[i].uv[:] for i in face.loop_indices])
                assert np.allclose(values,values[0],atol=1e-5)
                expected=[(.9,.8)] if face.material_index==1 else source_uv
                assert any(np.allclose(values[0],v,atol=1e-5) for v in expected),'UV/material seam lost'
            failed=solid_box('EmptyingCutter',[-.1]*3,[.1]*3);failed.data.materials.append(target.data.materials[0])
            accepted=target.data;unchanged=failed.data
            try:solid_boolean_manifold(target,failed,'DIFFERENCE');raise AssertionError('Expected empty edit rejection')
            except ValueError as error:assert 'empty' in str(error),str(error)
            assert target.data==accepted and failed.data==unchanged
            bpy.data.objects.remove(failed,do_unlink=True);bpy.data.objects.remove(sibling,do_unlink=True)
            cut=solid_box('Notch',[.025,-.005,-.03],[.04,.005,.03]);cut.data.materials.append(target.data.materials[0])
            solid_boolean_manifold(target,cut,'DIFFERENCE')
            assert target['last_volume_after_m3']<target['last_volume_before_m3'],'Sequential union/difference failed'
            body=solid_box('ReplaceBody',[-.02]*3,[.02]*3);body.data.materials.append(target.data.materials[0])
            region=solid_box('Region',[-.01,-.01,.015],[.01,.01,.03]);region.data.materials.append(target.data.materials[0])
            replacement=solid_box('Replacement',[-.012,-.012,-.02],[.012,.012,.018]);replacement.data.materials.append(target.data.materials[1])
            old=body.data
            try:solid_replace_region(body,region,replacement,'too_large',max_removed_fraction=.0001);raise AssertionError('Expected replacement budget rejection')
            except ValueError as error:assert 'bound' in str(error),str(error)
            assert body.data==old and region.name in bpy.data.objects and replacement.name in bpy.data.objects
            solid_replace_region(body,region,replacement,'LocalPad')
            from mathutils import Vector
            hit,point,normal,index=body.ray_cast(Vector((0,0,.1)),Vector((0,0,-1)))
            assert hit and abs(point.z-.018)<1e-6,'Old enclosing surface was not removed'
            hit,point,normal,index=body.ray_cast(Vector((.015,0,.1)),Vector((0,0,-1)))
            assert hit and abs(point.z-.020)<1e-6,'Outside region changed'
            for face in body.data.polygons:
                for li in face.loop_indices:
                    assert body.data.corner_normals[li].vector.dot(face.normal)>.99,'Subtraction shading normal has wrong orientation'
            bpy.data.objects.remove(body,do_unlink=True)
            # A true through-hole survives topology rebuilding. This is a
            # geometry tool fixture, not an observed teddy leg-gap claim.
            body=solid_box('HoleBody',[-.01]*3,[.01]*3);body.data.materials.append(target.data.materials[0])
            body.data.uv_layers.new(name='FixtureUV')
            drill=solid_cylinder('Drill','z',.003,-.02,.02,segments=32);drill.data.materials.append(target.data.materials[1])
            solid_boolean_manifold(body,drill,'DIFFERENCE')
            old=body.data
            body.scale=(2,1,1);bpy.context.view_layer.update()
            try:remesh_surface(body);raise AssertionError('Expected metric scale rejection')
            except ValueError as error:assert 'scale' in str(error),str(error)
            assert body.data==old
            body.scale=(1,1,1);bpy.context.view_layer.update()
            repaired=remesh_surface(body,voxel_m=.0005,max_sample_distance_m=.001,max_volume_change_fraction=.05)
            assert repaired['defects_after']=={'boundary':0,'nonmanifold':0,'degenerate':0},repaired
            hit,*_=body.ray_cast(Vector((0,0,.03)),Vector((0,0,-1)));assert not hit,'Hole was filled'
            hit,*_=body.ray_cast(Vector((.007,0,.03)),Vector((0,0,-1)));assert hit,'Surrounding body was removed'
            # Packed image patch remains an inferred placement, with original
            # geometry and UV intact and without node stacking on re-edit.
            image=bpy.data.images.new('PatchFixture',width=4,height=4);image.pixels[:]=[0.,1.,0.,1.]*16
            image.filepath_raw=str(Path(OUTPUT)/'detail.png');image.file_format='PNG';image.save()
            patch=material_color_patch(body,'image_patch',[0,0,0],[0,0,1],[-.02,.02],[[0,0,0],[1,1,1]],detail_image=image.filepath_raw)
            assert patch['inferred_image_placement']
            counts=[len(m.node_tree.nodes) for m in body.data.materials]
            material_color_patch(body,'image_patch',[0,0,0],[0,0,1],[-.02,.02],[[0,0,0],[1,1,1]],detail_image=image.filepath_raw)
            assert counts==[len(m.node_tree.nodes) for m in body.data.materials]
            assert all(n.image.packed_file for m in body.data.materials for n in m.node_tree.nodes if n.type=='TEX_IMAGE')
            bpy.data.objects.remove(body,do_unlink=True)
            gain=solid_box('GainCase',[-.01]*3,[.01]*3);gain.data.materials.append(color('GainSource',(.2,.1,.05)))
            material_color_patch(gain,'gain',[0,0,0],[0,0,1],[-.1,.1],[[2,2,2],[2,2,2]],blend_mode='MULTIPLY',feather_m=.005)
            cap=solid_box('GainCap',[.009,-.005,-.005],[.012,.005,.005]);cap.data.materials.append(target.data.materials[1])
            solid_boolean_manifold(gain,cap,'UNION')
            assert gain.data.attributes.get('ColorPatch_gain') is not None,'Material patch lost on later geometry edit'
            bake_observed_texture([gain],[],Path(OUTPUT),quality='gutters',prior_only=True)
            gain_image=bpy.data.images.load(str(Path(OUTPUT)/'texture.png'),check_existing=False)
            gain_pixels=np.array(gain_image.pixels[:]).reshape(-1,4)[:,:3]
            expected=linear_to_srgb(np.array([.4,.2,.1]))
            assert (np.max(np.abs(gain_pixels-expected),axis=1)<.025).sum()>20,'Texture gain was clipped or lost'
            bpy.data.objects.remove(gain,do_unlink=True)
            signature=scene_geometry_signature();before_uv=np.array([v.uv[:] for v in target.data.uv_layers.active.data])
            kwargs=dict(name='rear',center_xyz=[0,0,0],normal_xyz=[0,0,1],depth_interval_m=[-.04,-.005],
                colors_linear=[[0,1,0],[0,1,0]],match_color_linear=[1,0,0],match_tolerance=.001)
            material_color_patch(target,**kwargs)
            counts=[len(m.node_tree.nodes) for m in target.data.materials]
            material_color_patch(target,**kwargs)
            assert counts==[len(m.node_tree.nodes) for m in target.data.materials]
            assert scene_geometry_signature()==signature
            assert np.array_equal(before_uv,np.array([v.uv[:] for v in target.data.uv_layers.active.data]))
            bpy.ops.wm.save_as_mainfile(filepath=str(Path(OUTPUT)/'editable.blend'))
            bpy.ops.wm.open_mainfile(filepath=str(Path(OUTPUT)/'editable.blend'));target=bpy.data.objects['Body']
            assert target.data.attributes.get('ColorPatch_rear') is not None
            report=bake_observed_texture([target],[],Path(OUTPUT),quality='gutters',prior_only=True)
            im=bpy.data.images.load(str(Path(OUTPUT)/'texture.png'),check_existing=False)
            rgb=np.array(im.pixels[:]).reshape(-1,4)[:,:3]
            counts={name:int((np.max(np.abs(rgb-np.array(color)),axis=1)<.03).sum())
                for name,color in [('red',[1,0,0]),('green',[0,1,0]),('blue',[0,0,1])]}
            assert all(n>0 for n in counts.values()),counts
            Path(OUTPUT,'report.json').write_text(json.dumps({'real_Blender':True,'API_calls':0,
                'UV_and_material_seams_preserved':True,'unsupported_extra_UV_rejected_without_mutation':True,'linked_sibling_unchanged':True,'failed_boolean_atomic':True,'sequential_union_then_difference':True,
                'bounded_replacement_first_surface_and_rollback':True,'voxel_repair_preserves_through_hole':repaired,'packed_inferred_image_patch':True,'linear_texture_gain_baked':True,'material_patch_survives_later_topology_edit':True,'color_edit_preserves_geometry_and_UV':True,'repeat_and_saved_material_state':True,
                'baked_original_replacement_and_protected_material_pixels':counts,'quality_claim':False}))
        ''').replace('SCRIPTS',repr(str(ROOT/'scripts'))).replace('OUTPUT',repr(str(output)))
        script=output/'check.py';script.write_text(code)
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        process=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python',str(script)],env=env,capture_output=True,text=True,timeout=180)
        assert process.returncode==0,(process.stdout+process.stderr)[-5000:]
        return json.loads((output/'report.json').read_text())


def check_retained_part_tool_registration():
    """Exercise the actual exposed tool list and dispatch without a seed PLY."""
    import os,subprocess,hashlib
    from policy.viga_adapter import BLENDER
    class PartTransport(NoOpTransport):
        reached=False
        reached_patch=False
        def call(self,role,client,args,num_candidates):
            if role=='generator':
                names={t['function']['name'] for t in args['tools']}
                assert {'fit_visible_part','plan_surface_part','plan_rgb_patch'}<=names,'Retained scene lost its part tools'
                if not self.reached_patch:
                    self.reached_patch=True;self.calls+=1
                    msg=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':'rgb_patch_fixture','type':'function','function':{'name':'plan_rgb_patch','arguments':json.dumps({'object_name':'Cube','reference_view_id':-1,'target_view_id':0,'roi_xyxy':[10,10,50,50],'max_displacement_m':.003})}}])
                    return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])]
                assert 'Invalid calibrated view ID' in json.dumps(args['messages']),'RGB patch call did not reach its handler'
                if not self.reached:
                    self.reached=True;self.calls+=1
                    msg=ChatCompletionMessage(role='assistant',content='',tool_calls=[{'id':'part_tool_fixture','type':'function','function':{'name':'fit_visible_part','arguments':json.dumps({'target_description':'Visible fixture pad'})}}])
                    return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])]
                assert 'latest measurement was rejected' in json.dumps(args['messages']),'Part call did not reach its handler'
            response=super().call(role,client,args,num_candidates)
            if role=='generator':
                call=response[0].choices[0].message.tool_calls[0].function;fields=json.loads(call.arguments);fields['code']='import bpy\n# Keep the restored fixture.';call.arguments=json.dumps(fields)
            return response
    with tempfile.TemporaryDirectory(prefix='retained-tools-check-') as d:
        output=Path(d);cal=fixture_calibration(output);prior=output/'inputs/prior_scene.blend'
        script=output/'make_scene.py';script.write_text("import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add(size=.04)\nbpy.ops.wm.save_as_mainfile(filepath="+repr(str(prior))+")\n")
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        made=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python',str(script)],env=env,capture_output=True,text=True,timeout=60)
        assert made.returncode==0,(made.stdout+made.stderr)[-2000:]
        cal.update(retained_scene={'filename':prior.name,'sha256':hashlib.sha256(prior.read_bytes()).hexdigest()},_measurement_io={'surface_backend':'previous_checkpoint'})
        transport=PartTransport();asyncio.run(run_viga(output,cal,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',rounds=3,transport=transport))
        assert transport.reached and not (output/'inputs/measurement_mesh.ply').exists()
        return {'real_upstream_and_Blender':True,'API_calls':0,'retained_part_tools_exposed_without_PLY':True,'fit_dispatch_reached':True,'RGB_patch_registration_and_dispatch':True,'quality_claim':False}


def check_named_surface_part():
    """A saved named patch remains editable; outside UV/geometry stay intact."""
    import subprocess,os,textwrap,trimesh
    from geometry.local_surface import prepare_surface_part
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='named-surface-check-') as directory:
        output=Path(directory);path=output/'sphere.ply'
        trimesh.creation.icosphere(subdivisions=3,radius=.02).export(path)
        mesh=trimesh.load(path,force='mesh',process=False)
        plan=prepare_surface_part(mesh,[0,0,.02],radius_m=.014,spacing_m=.001);plan.pop('audit')
        np.savez_compressed(output/'plan.npz',**plan)
        code=textwrap.dedent('''
            import sys,json,numpy as np,bpy
            from pathlib import Path
            sys.path.insert(0,SCRIPTS)
            from blender_solid_tools import surface_part_from_plan,edit_surface_part,scene_geometry_signature
            sys.path.insert(0,str(Path(SCRIPTS).parent/'src'))
            from geometry.local_surface import triangle_keys
            out=Path(OUTPUT);bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.wm.ply_import(filepath=str(out/'sphere.ply'));body=bpy.context.object;body.name='Body'
            body.data.materials.append(bpy.data.materials.new('original'));layer=body.data.uv_layers.new(name='original_uv')
            for loop in body.data.loops:layer.data[loop.index].uv=(loop.vertex_index*.001,loop.vertex_index*.002)
            body.data.calc_loop_triangles();xyz=np.array([v.co[:] for v in body.data.vertices]);faces=np.array([t.vertices[:] for t in body.data.loop_triangles]);loops=np.array([t.loops[:] for t in body.data.loop_triangles])
            with np.load(out/'plan.npz') as plan:removed=plan['removed_triangle_keys']
            keys=triangle_keys(xyz,faces);dtype=np.dtype((np.void,72));selected=np.isin(keys.view(dtype).ravel(),removed.view(dtype).ravel())
            expected_uv=np.array([p.uv[:] for p in layer.data])[loops[~selected]].reshape(-1,2)
            part=surface_part_from_plan(body,str(out/'plan.npz'),'NamedPad')
            np.testing.assert_array_equal(np.array([p.uv[:] for p in body.data.uv_layers.active.data]),expected_uv)
            control={'name':'pad','center_object_m':[0,0,.014],'radii_m':[.01,.01,.003],'rotation_part_to_object':np.eye(3).tolist()}
            edit_surface_part(part,[control]);signature=scene_geometry_signature()
            bpy.ops.wm.save_as_mainfile(filepath=str(out/'saved.blend'))
            bpy.ops.wm.open_mainfile(filepath=str(out/'saved.blend'))
            part=bpy.data.objects['NamedPad'];body=bpy.data.objects['Body'];edit_surface_part(part,[control])
            assert scene_geometry_signature()==signature
            try:surface_part_from_plan(body,str(out/'plan.npz'),'Stale');raise AssertionError('stale plan accepted')
            except ValueError as e:assert 'checkpoint' in str(e)
            assert scene_geometry_signature()==signature and bpy.data.objects.get('Stale') is None
            invalid=dict(control,center_object_m=[0,0,.04])
            try:edit_surface_part(part,[invalid]);raise AssertionError('unbounded edit accepted')
            except ValueError:pass
            assert scene_geometry_signature()==signature
            (out/'report.json').write_text(json.dumps({'real_Blender':True,'API_calls':0,'outside_UV_unchanged':True,'saved_controls_idempotent':True,'stale_plan_rejected_without_mutation':True,'displacement_rejection_atomic':True,'quality_claim':False}))
        ''').replace('SCRIPTS',repr(str(ROOT/'scripts'))).replace('OUTPUT',repr(str(output)))
        (output/'check.py').write_text(code)
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python',str(output/'check.py')],env=env,capture_output=True,text=True,timeout=90)
        assert result.returncode==0,(result.stdout+result.stderr)[-5000:]
        return json.loads((output/'report.json').read_text())


def check_object_surface_plans():
    """Actual render -> named plan -> retained scene edit, with no API or GT."""
    import subprocess,os,hashlib,textwrap,trimesh
    from geometry.local_surface import load_editable_object,surface_signature
    from policy.part_repair_tool import plan_surface_part,landmark_observation_signature,part_observation_signature
    from policy.viga_adapter import BLENDER,ASSET_FILES
    assert 'editable_geometry.npz' in ASSET_FILES
    with tempfile.TemporaryDirectory(prefix='object-plan-check-') as d:
        output=Path(d);cal=fixture_calibration(output)
        cal.update(appearance_mode='authored',solid_tools=True)
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        def render(code):
            (output/'edit.py').write_text(code);(output/'inputs/cameras.json').write_text(json.dumps(cal))
            result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(output/'edit.py'),str(output/'renders'),str(output/'scene.blend'),str(output/'inputs/cameras.json')],env=env,capture_output=True,text=True,timeout=180)
            assert result.returncode==0,(result.stdout+result.stderr)[-4000:]
        render(textwrap.dedent('''
            import bpy
            for name,x in [('Body',0.),('Other',.06),('Unapplied',-.06)]:
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4,radius=.02)
                obj=bpy.context.object;obj.name=name
                if name=='Unapplied':obj.location.x=x
                else:
                    for v in obj.data.vertices:v.co.x+=x
                mat=bpy.data.materials.new(name+'Material');mat.diffuse_color=(.3,.4,.5,1);obj.data.materials.append(mat)
        '''))
        vertices,faces,binding=load_editable_object(output,'Body')
        _,_,other=load_editable_object(output,'Other')
        combined=trimesh.load(output/'mesh.ply',force='mesh',process=False)
        assert surface_signature(combined.vertices,combined.faces)!=binding['surface_signature'],'Fixture must expose the old combined-mesh bug'
        try:load_editable_object(output);raise AssertionError('ambiguous target accepted')
        except ValueError as error:assert 'explicitly' in str(error)
        try:load_editable_object(output,'Unapplied');raise AssertionError('wrong coordinate frame accepted')
        except ValueError as error:assert 'transforms' in str(error)
        directory=output/'part_repairs/request_00';directory.mkdir(parents=True)
        fit={'target':'fixture pad','accepted_observation_fit':True,'center_object_m':[0,0,.017],
             'radii_m':[.02,.02,.003],'rotation_part_to_object':np.eye(3).tolist()}
        (directory/'part_fit.json').write_text(json.dumps(fit))
        mask=np.ones((128,128),bool);mask[[0,-1],:]=False;mask[:,[0,-1]]=False;np.save(output/'mask.npy',mask)
        record={'mask_npy':str(output/'mask.npy'),'object_pos_xyz':[0,0,0],'object_quat_wxyz':[1,0,0,0],
                'camera_pos_xyz':[0,0,.3],'camera_quat_wxyz':[0,1,0,0],'intrinsics':[800,800,64,64]}
        (directory/'observations.jsonl').write_text(json.dumps(record)+'\n')
        def refresh_visibility():
            (directory/'current_part_visibility.json').write_text(json.dumps({'checkpoint_sha256':hashlib.sha256((output/'mesh.ply').read_bytes()).hexdigest(),
                'observation_signature':landmark_observation_signature(output,cal),'part_observation_signature':part_observation_signature(directory)}))
        refresh_visibility()
        plan_surface_part(output,'fixture pad',.014,object_name='Body')
        plan=str(directory/'surface_plan.npz')
        old_state=(output/'scene.blend').read_bytes();(output/'inputs/prior_scene.blend').write_bytes(old_state)
        cal['retained_scene']={'filename':'prior_scene.blend','sha256':hashlib.sha256(old_state).hexdigest()}
        render(textwrap.dedent('''
            import bpy
            body=bpy.data.objects['Body']
            twin=bpy.data.objects.new('IdenticalGeometryWrongName',body.data.copy());bpy.context.collection.objects.link(twin)
            try:
                surface_part_from_plan(twin,PLAN,'ShouldNotExist')
                raise RuntimeError('Wrong object accepted despite identity binding')
            except ValueError as error:
                assert 'named object' in str(error)
            bpy.data.objects.remove(twin,do_unlink=True)
            part=surface_part_from_plan(body,PLAN,'NamedPad')
            part.data.materials.append(body.data.materials[0])
        ''').replace('PLAN',repr(plan)))
        _,_,after_other=load_editable_object(output,'Other')
        assert other['surface_signature']==after_other['surface_signature']
        _,_,after_body=load_editable_object(output,'Body')
        assert binding['surface_signature']!=after_body['surface_signature']
        with np.load(output/'editable_geometry.npz',allow_pickle=False) as data:manifest=json.loads(str(data['manifest']))
        assert any(r['name']=='NamedPad' and r['partition_block_reason'] for r in manifest['objects'])
        # A fresh plan targets the open Body object, not Body + NamedPad + Other.
        fit['center_object_m']=[0,0,-.023];(directory/'part_fit.json').write_text(json.dumps(fit))
        # Bottom patch needs a bottom-facing calibrated mask for semantic support.
        record.update(camera_pos_xyz=[0,0,-.3],camera_quat_wxyz=[1,0,0,0])
        (directory/'observations.jsonl').write_text(json.dumps(record)+'\n')
        refresh_visibility()
        plan_surface_part(output,'fixture pad',.014,object_name='Body')
        with np.load(plan,allow_pickle=False) as data:assert str(data['source_signature'])==after_body['surface_signature']
        mask[10,10]=False;np.save(output/'mask.npy',mask)
        try:plan_surface_part(output,'fixture pad',.014,object_name='Body');raise AssertionError('Changed part mask was silently reused')
        except ValueError as error:assert 'part masks changed' in str(error)
        assert not Path(plan).exists(),'Rejected replan left an executable stale plan'
        return {'real_Blender':True,'API_calls':0,'combined_export_cannot_match_individual_body':True,
            'named_plan_and_retained_edit_succeeded':True,'unrelated_object_geometry_unchanged':True,
            'wrong_name_identical_geometry_rejected':True,'unapplied_transform_rejected':True,
            'second_plan_uses_updated_body_not_combined_export':True,'changed_part_mask_invalidates_plan':True,'snapshot_in_checkpoint_rollback':True,'quality_claim':False}


def check_calibrated_pixel_centres(enforce=True):
    """Measure an actual Blender alpha centroid against the declared pinhole K."""
    import subprocess,os
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='pixel-centre-check-') as d:
        output=Path(d);(output/'renders').mkdir()
        cal={'views':[{'id':0,'width':320,'height':240,'intrinsics':[400,430,150.25,110.75],
            'camera_position_object':[0,0,-.3],'camera_rotation_ros_to_object':np.eye(3).tolist()}]}
        (output/'cal.json').write_text(json.dumps(cal))
        (output/'code.py').write_text('import bpy\nbpy.ops.mesh.primitive_uv_sphere_add(segments=96,ring_count=64,radius=.007)\n')
        env=os.environ.copy();env['LD_LIBRARY_PATH']=os.environ.get('BLENDER_LIBRARY_PATH','/share/personal/xiangzishang/omnisugar/envs/isaac/lib')
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2','--python-exit-code','1','--python',str(ROOT/'scripts/blender_viga_render.py'),'--',str(output/'code.py'),str(output/'renders'),str(output/'scene.blend'),str(output/'cal.json')],env=env,capture_output=True,text=True,timeout=120)
        assert result.returncode==0,(result.stdout+result.stderr)[-2500:]
        alpha=np.asarray(Image.open(output/'renders/view_0.png').getchannel('A'),float)
        yy,xx=np.indices(alpha.shape);centroid=np.array([(xx*alpha).sum(),(yy*alpha).sum()])/alpha.sum()
        error=centroid-np.array(cal['views'][0]['intrinsics'][2:])
        spread=np.sqrt(np.array([((xx-centroid[0])**2*alpha).sum(),((yy-centroid[1])**2*alpha).sum()])/alpha.sum())
        if enforce:
            assert np.abs(error).max()<.08,{'centroid':centroid,'error':error}
            assert abs(spread[1]/spread[0]-430/400)<.015,spread
        return {'actual_Blender_raster':True,'expected_uv':cal['views'][0]['intrinsics'][2:],
            'measured_centroid_uv':centroid.tolist(),'error_pixels_xy':error.tolist(),
            'measured_y_over_x_spread':float(spread[1]/spread[0]),'expected_fy_over_fx':430/400,'API_calls':0,'GT_asset_read':False}


def check_robot_texture_occlusion():
    """Real Blender + official robot CAD: choose another view, preserve foreground."""
    import os,subprocess
    from project_paths import WORKSPACE
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='robot-texture-check-') as tmp:
        root=Path(tmp);script=root/'check.py'
        for name,color in [('blocked',(255,0,0)),('clear',(0,0,255))]:
            Image.new('RGB',(64,64),color).save(root/(name+'.png'))
        np.save(root/'mask.npy',np.ones((64,64),bool))
        script.write_text('import sys\nsys.path[:0]='+repr([str(ROOT/'src'),str(ROOT/'scripts')])+'\n'+r'''
import bpy,numpy as np,json
from pathlib import Path
from blender_observed_texture import bake_observed_texture
root=Path(__file__).parent
hand=np.eye(4);hand[2,3]=.5
robot={'arm':'left','hand_pose_world':hand.tolist(),'finger_positions_m':[.03,.03]}
base={'mask_npy':str(root/'mask.npy'),'depth_npy':None,'intrinsics':[100,100,32,32],
      'camera_pos_xyz':[0,0,0],'camera_quat_wxyz':[1,0,0,0],
      'object_pos_xyz':[0,0,0],'object_quat_wxyz':[1,0,0,0],
      'phase':'held','tracking_confidence':1,'camera':'fixture'}
results={}
for name,z,enable in [('control',1.,False),('filtered',1.,True),('foreground',.3,True)]:
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    mesh=bpy.data.meshes.new('target');mesh.from_pydata([[-.01,-.01,z],[-.01,.01,z],[.01,.01,z],[.01,-.01,z]],[],[(0,1,2),(0,2,3)])
    obj=bpy.data.objects.new('target',mesh);bpy.context.collection.objects.link(obj)
    material=bpy.data.materials.new('plain');material.diffuse_color=(.1,.7,.1,1);obj.data.materials.append(material)
    a=dict(base,step=1,rgb=str(root/'blocked.png'),clean_geometry_reference=True)
    b=dict(base,step=2,rgb=str(root/'clear.png'),clean_geometry_reference=False)
    if enable:a.update(robot_grippers=[robot],robot_state_step=1)
    output=root/name;output.mkdir()
    report=bake_observed_texture([obj],[a,b],output,quality='coherent_clean')
    index=1 if name=='filtered' else 0
    assert report['source_assignments'][index]['all_texel_fraction']>.98,report['source_assignments']
    image=bpy.data.images['ObservedRGBAtlas'];values=np.empty(len(image.pixels),np.float32);image.pixels.foreach_get(values)
    tile=report['atlas_tile_pixels']
    color=values.reshape(image.size[1],image.size[0],4)[:tile,:tile,:3].mean(axis=(0,1))
    assert color[index*2]>.98 and color[2-index*2]<.02,color
    results[name]={'selected_source':index,'mean_texture_rgb':color.tolist(),'robot_occlusion':report['robot_occlusion']}
    bpy.data.images.remove(image)
(root/'result.json').write_text(json.dumps(results))
''')
        env=os.environ.copy();env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4',
            '--python-exit-code','2','--python',str(script)],env=env,capture_output=True,text=True,timeout=120)
        if result.returncode:raise AssertionError(result.stdout[-4000:]+result.stderr[-2000:])
        return {'checks':json.loads((root/'result.json').read_text()),'API_calls':0,'quality_claim':False}


def check_constant_material_fastpath():
    """Real Blender: retain per-face colors/UV and refuse linked color atomically."""
    import subprocess,os
    from project_paths import WORKSPACE
    from policy.viga_adapter import BLENDER
    with tempfile.TemporaryDirectory(prefix='constant-material-check-') as tmp:
        output=Path(tmp)
        program='''import bpy,sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,SCRIPTS)
from blender_observed_texture import portable_constant_materials
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add();obj=bpy.context.object
colors=[(.1,.3,.7,1),(.8,.2,.1,1)]
for i,color in enumerate(colors):
 m=bpy.data.materials.new('Color'+str(i));m.use_nodes=True;m.diffuse_color=color
 m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=color
 obj.data.materials.append(m)
for p in obj.data.polygons:p.material_index=p.index%2
indices=[p.material_index for p in obj.data.polygons];uv=len(obj.data.uv_layers)
# A linked color must take the normal shader bake with no partial mutation.
material=obj.data.materials[1];nodes=material.node_tree.nodes
rgb=nodes.new('ShaderNodeRGB');material.node_tree.links.new(rgb.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color'])
original=list(obj.data.materials)
assert not portable_constant_materials([obj],Path(OUTPUT))
assert list(obj.data.materials)==original and len(obj.data.uv_layers)==uv
nodes.remove(rgb)
assert portable_constant_materials([obj],Path(OUTPUT))
assert [p.material_index for p in obj.data.polygons]==indices and len(obj.data.uv_layers)==uv
for m,color in zip(obj.data.materials,colors):
 emit=next(n for n in m.node_tree.nodes if n.type=='EMISSION')
 np.testing.assert_allclose(emit.inputs['Color'].default_value[:],color,atol=1e-7)
 np.testing.assert_allclose(m.diffuse_color[:],color,atol=1e-7)
report=json.loads((Path(OUTPUT)/'texture_report.json').read_text());assert report['atlas_pixels']==0
# An existing direct UV image must survive without new unwrap/bake.
uv_before=[tuple(x.uv) for x in obj.data.uv_layers.active.data]
material=bpy.data.materials.new('Observed sample');material.use_nodes=True
tex=material.node_tree.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.new('ExistingUV',width=8,height=8)
tex.image.pixels[:]=[.3,.5,.7,1]*64
material.node_tree.links.new(tex.outputs['Color'],material.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
obj.data.materials.clear();obj.data.materials.append(material)
for poly in obj.data.polygons:poly.material_index=0
assert portable_constant_materials([obj],Path(OUTPUT),allow_uv_image=True)
assert uv_before==[tuple(x.uv) for x in obj.data.uv_layers.active.data]
report=json.loads((Path(OUTPUT)/'texture_report.json').read_text())
assert report['UV_image_materials']==1 and report['portable_materials'][0]['image']=='texture.png'
assert (Path(OUTPUT)/'texture.png').is_file()
# Observed RGB uses unit-strength Emission and can explicitly name a UV map.
# Export it again without resampling to a fixed eight-pixel triangle atlas.
import hashlib
image_hash=hashlib.sha256((Path(OUTPUT)/'texture.png').read_bytes()).hexdigest()
material=obj.data.materials[0];nodes=material.node_tree.nodes
emit=next(n for n in nodes if n.type=='EMISSION');tex=next(n for n in nodes if n.type=='TEX_IMAGE')
correct_layer=obj.data.uv_layers.active.name
uv_node=nodes.new('ShaderNodeUVMap');uv_node.uv_map=correct_layer
material.node_tree.links.new(uv_node.outputs['UV'],tex.inputs['Vector'])
obj.data.uv_layers.new(name='UnusedUV');obj.data.uv_layers.active_index=1
assert portable_constant_materials([obj],Path(OUTPUT),allow_uv_image=True)
assert obj.data.uv_layers.active.name==correct_layer
assert uv_before==[tuple(x.uv) for x in obj.data.uv_layers.active.data]
assert hashlib.sha256((Path(OUTPUT)/'texture.png').read_bytes()).hexdigest()==image_hash
report=json.loads((Path(OUTPUT)/'texture_report.json').read_text())
assert report['existing_image_size_wh']==[8,8] and report['existing_image_resampled'] is False
material=obj.data.materials[0];emit=next(n for n in material.node_tree.nodes if n.type=='EMISSION')
emit.inputs['Strength'].default_value=2
original=list(obj.data.materials)
assert not portable_constant_materials([obj],Path(OUTPUT),allow_uv_image=True)
assert list(obj.data.materials)==original
print('CONSTANT_FASTPATH_CHECK_PASSED')
'''
        import textwrap
        program=textwrap.dedent(program)
        program=program.replace('SCRIPTS',repr(str(ROOT/'scripts'))).replace('OUTPUT',repr(str(output)))
        script=output/'check.py';script.write_text(program)
        env=os.environ.copy();env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
        result=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','2',
            '--python-exit-code','1','--python',str(script)],env=env,capture_output=True,text=True,timeout=60)
        assert result.returncode==0 and 'CONSTANT_FASTPATH_CHECK_PASSED' in result.stdout,(result.stdout+result.stderr)[-4000:]
        return {'real_Blender':True,'API_calls':0,'constant_color_and_material_indices_preserved':True,
            'no_atlas_allocation':True,'existing_UV_image_preserved':True,
            'linked_color_falls_back_without_mutation':True,'quality_claim':False}


def main():
    constant_material_report=check_constant_material_fastpath()
    robot_texture_report=check_robot_texture_occlusion()
    pixel_centre_report=check_calibrated_pixel_centres()
    object_plan_report=check_object_surface_plans()
    retained_tool_report=check_retained_part_tool_registration()
    named_part_report=check_named_surface_part()
    surface_edit_report=check_surface_edit_tools()
    code_seed_report=check_code_seed_render_context()
    repair_report=check_online_repair()
    acquisition_report=check_online_acquisition_return()
    inferred_report=check_online_acquisition_return(inferred=True)
    noop_report=check_online_noop_return()
    solid_report=check_solid_helper_wiring()
    solid_rollback_report=check_solid_rollback()
    material_prior_report=check_material_prior()
    appearance_ownership_report=check_appearance_ownership()
    fresh_incremental_report=check_fresh_incremental_material_state()
    patch_report=check_surface_patch()
    scene_state_report=check_scene_continuation()
    support_report=check_rgb_support_rollback()
    with tempfile.TemporaryDirectory(prefix='viga-online-feedback-check-') as tmp:
        output=Path(tmp);transport=MockTransport()
        online=asyncio.run(run_viga(output,fixture_calibration(output),key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',rounds=2,transport=transport,online_context={'mode':'online','round':0}))
        assert online['successful_executions']==2 and transport.saw_feedback
        assert len(online['verifications'])==2 and online['verifications'][-1]['visible_geometry_acceptable'] is False
    with tempfile.TemporaryDirectory(prefix='viga-framework-check-') as tmp:
        output=Path(tmp);calibration=fixture_calibration(output)
        transport=MockTransport()
        result=asyncio.run(run_viga(output,calibration,key='local-test-not-a-key',endpoint='http://127.0.0.1:1/v1',rounds=4,transport=transport))
        assert result['successful_executions']==2 and transport.verifications==2 and transport.saw_feedback
        assert (output/'scene.blend').is_file() and (output/'mesh.obj').is_file()
        import trimesh
        mesh=trimesh.load(output/'mesh.ply',force='mesh')
        assert np.allclose(mesh.extents,0.06,atol=1e-5),mesh.extents
        assert all(np.array(Image.open(path)).std()>1 for path in result['latest_images'])
        # Independently project the fixture corners with the recorded ROS K/R/t.
        # Catch camera-convention/shift bugs before assessing model quality.
        from itertools import product
        corners=np.array(list(product((-0.03,0.03),repeat=3)))
        projection_errors=[]
        for view,path in zip(calibration['views'],result['latest_images']):
            xyz=(corners-np.array(view['camera_position_object'])) @ np.array(view['camera_rotation_ros_to_object'])
            fx,fy,cx,cy=view['intrinsics']
            uv=xyz[:,:2]/xyz[:,2,None]*[fx,fy]+[cx,cy]
            expected=np.clip([*uv.min(axis=0),*uv.max(axis=0)],0,319)
            alpha=Path(path).with_name(Path(path).stem.replace('view_','alpha_')+'.png')
            yy,xx=np.where(np.array(Image.open(alpha))>127)
            measured=np.array([xx.min(),yy.min(),xx.max(),yy.max()])
            error=float(np.abs(expected-measured).max());projection_errors.append(error)
            assert error<3.0,(expected,measured,error)
        report={'test':'VIGA original generator/verifier/Executor + real Blender rendering',
                'api_calls':0,'mock_model_responses':transport.calls,'verified_executions':2,
                'verifier_feedback_reached_next_generation':transport.saw_feedback,
                'quantitative_RGB_feedback_reached_generator':True,
                'two_round_online_feedback_loop':True,
                'verifier_inspection_limit_resets_for_each_mesh':True,
                'mesh_extents_m':mesh.extents.tolist(),'upstream_commit':result['upstream_commit'],
                'camera_projection_bbox_error_pixels':projection_errors,
                'online_repair':repair_report,
                'online_acquisition_return':acquisition_report,
                'inferred_completion':inferred_report,
                'online_noop_return':noop_report,
                'solid_helper_wiring':solid_report,
                'solid_transaction':solid_rollback_report,
                'material_prior':material_prior_report,
                'appearance_ownership':appearance_ownership_report,
                'fresh_incremental_material_state':fresh_incremental_report,
                'local_surface_patch':patch_report,
                'local_asset_edit_tools':surface_edit_report,
                'named_surface_part':named_part_report,
                'object_surface_plans':object_plan_report,
                'calibrated_pixel_centres':pixel_centre_report,
                'robot_texture_occlusion':robot_texture_report,
                'retained_part_tools':retained_tool_report,
                'scene_continuation':scene_state_report,
                'RGB_support_rollback':support_report,
                'code_seed_gray_context':code_seed_report,
                'constant_material_fastpath':constant_material_report,
                'quality_claim':False}
        (ROOT/'outputs/_control/validation/viga_validation.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))


if __name__=='__main__':main()
