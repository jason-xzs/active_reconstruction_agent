"""Plan or execute the frozen development protocol with explicit method status.

Plan is the default. --execute runs the printed commands; selecting agentic
methods explicitly permits project model calls, subject to the shared ledger.
Formal reserved-test runs require --reserved-test and a finalized protocol.
"""
from _bootstrap import ROOT
from project_paths import WORKSPACE
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

# Keep experimental backends in the protocol, not in an unrecorded parent shell.
# Only these non-secret settings may be stored in a run manifest.
RECONSTRUCTION_SETTINGS = {
    'geometry_backend': ('RECONSTRUCTION_GEOMETRY', 'code'),
    'numeric_only': ('RGBD_NUMERIC_ONLY', '0'),
    'initial_appearance': ('RGBD_INITIAL_APPEARANCE', 'none'),
    'full_shape_review': ('RGBD_FULL_SHAPE_REVIEW', '0'),
    'generator_rounds': ('ONLINE_MODEL_GENERATOR_ROUNDS', '2'),
    'view_size': ('VIGA_VIEW_SIZE', '640'),
    'voxel_m': ('RGBD_FUSION_VOXEL_M', '.001'),
    'texture_mode': ('RGB_MVS_TEXTURE', 'adaptive_clean'),
    'experimental_local_c2': ('EXPERIMENTAL_LOCAL_C2', '0'),
}


def reconstruction_environment(config, inherited):
    declared = config.get('reconstruction', {})
    if not isinstance(declared, dict) or set(declared) - set(RECONSTRUCTION_SETTINGS):
        raise ValueError('Unknown reconstruction protocol setting')
    result = {}
    for name, (variable, default) in RECONSTRUCTION_SETTINGS.items():
        value = declared.get(name, inherited.get(variable, default))
        result[variable] = str(int(value)) if type(value) is bool else str(value)
    if result['RECONSTRUCTION_GEOMETRY'] not in ('code', 'rgb-code', 'rgb-mvs', 'rgbd-mesh'):
        raise ValueError('Unknown reconstruction backend')
    if not 1 <= int(result['ONLINE_MODEL_GENERATOR_ROUNDS']) <= 4:
        raise ValueError('Invalid reconstruction round allowance')
    if result['RGBD_INITIAL_APPEARANCE'] not in ('none', 'observed_rgb'):
        raise ValueError('Invalid initial appearance mode')
    if any(result[k] not in ('0', '1') for k in ('RGBD_NUMERIC_ONLY', 'RGBD_FULL_SHAPE_REVIEW', 'EXPERIMENTAL_LOCAL_C2')):
        raise ValueError('Invalid boolean reconstruction setting')
    if not 0 < float(result['RGBD_FUSION_VOXEL_M']) < .02 or int(result['VIGA_VIEW_SIZE']) < 64:
        raise ValueError('Invalid reconstruction resolution')
    return result

def plan(config,objects,track,methods,output,setup):
    viga=str(WORKSPACE/'omnisugar/envs/viga/bin/python');isaac=str(WORKSPACE/'omnisugar/envs/isaac/bin/python')
    commands=[]
    for name in objects:
        asset=ROOT/config.get('asset_root','data/benchmarks/ycb_sim_v1/isaac')/name/'asset.json'
        if not asset.is_file():raise ValueError('Asset not prepared: '+str(asset))
        base=output/name
        def add(label,argv,paid=False):commands.append(dict(object=name,stage=label,argv=[str(x) for x in argv],paid=paid))
        if track=='R1':
            if 'da3' in methods and 'colmap' not in methods:raise ValueError('DA3 currently reuses the COLMAP calibrated input adapter; include colmap')
            capture=base/'capture';inputs=base/'inputs'
            add('capture',[isaac,ROOT/'scripts/capture_sim_fixture.py','--asset',asset,'--output',capture,'--views','8',
                '--render-device',config.get('robot_protocol',{}).get('render_device','cuda:0')])
            add('inputs',[viga,ROOT/'scripts/prepare_fixture_baselines.py','--source',capture,'--output',inputs])
            for method in methods:
                dest=base/method
                if method in ('tsdf','project_tsdf','colmap'):
                    add(method,[viga,ROOT/'scripts/benchmark_frozen_reconstruction.py','--method','open3d_tsdf' if method=='tsdf' else method,
                        '--calibration',inputs/('cameras.json' if method=='colmap' else 'rgbd_calibration.json'),'--output',dest,'--voxel-m','.00075','--gpu','2'])
                elif method=='da3':add(method,[viga,ROOT/'scripts/benchmark_calibrated_da3.py','--input',base/'colmap','--output',dest,'--device','cuda:2','--voxel-m','.00075'])
                elif method in ('viga','pami'):
                    add(method,[viga,ROOT/'scripts/viga_reconstruct.py','--source',inputs,'--calibrated-inputs','--views','6','--max-rounds','3','--output-dir',dest]+(['--part-audit'] if method=='pami' else []),True)
                elif method=='procedura':add(method,[viga,ROOT/'scripts/procedura_reconstruct.py','--source',inputs,'--frozen-package','--views','6','--max-rounds','3','--output-dir',dest],True)
                else:raise ValueError('Unknown R1 method: '+method)
            evaluation=[viga,ROOT/'scripts/evaluate_backend_suite.py','--source',capture,'--runs',*[base/m for m in methods],'--output',base/'metrics.json']
            if config.get('body_instance_GT'):evaluation+=['--part-views',inputs/'cameras.json']
            add('evaluate',evaluation)
        else:
            robot=config['robot_protocol'];sensor=config['sensor']
            for method in methods:
                if method not in ('fixed','angular_nbv','agent'):raise ValueError('Full C2/third-party active systems are not implemented in this launcher: '+method)
                args=[isaac,ROOT/'scripts/run_single_rgbd_sim.py','--setup',setup,'--asset',asset,'--output',base/method,
                    '--views',str(robot['requested_inspection_views']),'--max-steps',str(robot['max_physics_steps']),
                    '--width',str(sensor['width']),'--height',str(sensor['height']),
                    '--render-device',robot.get('render_device','cuda:0'),
                    '--max-keyframes',str(robot.get('max_keyframes',32)),
                    '--pregrasp-views',str(robot.get('pregrasp_views',{}).get(setup,1)),
                    '--grasp-policy',robot.get('grasp_policy','legacy'),
                    '--initial-offset-xy',*[str(v) for v in robot.get('initial_offset_xy_m',[0.,0.])],
                    '--initial-yaw-deg',str(robot.get('initial_yaw_deg',0.)),
                    '--max-tracking-recoveries',str(robot.get('max_tracking_recoveries',2)),
                    '--view-policy','angular_nbv' if method=='angular_nbv' else 'fixed']
                if robot.get('max_inspection_attempts') is not None:
                    args+=['--max-inspection-attempts',str(robot['max_inspection_attempts'])]
                for setting,flag in [('contact_close_steps','--contact-close-steps'),('contact_observe_steps','--contact-observe-steps')]:
                    if setting in robot:args+=[flag,str(robot[setting])]
                for setting,flag in [('retain_motion_keyframes','--retain-motion-keyframes'),
                                     ('extended_views','--extended-views'),('prepare_lift_view','--prepare-lift-view'),
                                     ('precheck_held_visibility','--precheck-held-visibility'),
                                     ('track_contact_motion','--track-contact-motion'),
                                     ('adaptive_lift_height','--adaptive-lift-height'),('observer_detours','--observer-detours'),
                                     ('allow_early_first_review','--allow-early-first-review'),
                                     ('inspection_height_search','--inspection-height-search'),
                                     ('inspection_order_recovery','--inspection-order-recovery')]:
                    if robot.get(setting,setting=='retain_motion_keyframes'):args.append(flag)
                if setup=='moving_observer' and robot.get('low_observer_views',False):args.append('--low-observer-views')
                if setup=='moving_observer' and robot.get('close_observer_views',False):args.append('--close-observer-views')
                if method=='agent':
                    args+=['--agent-model',config['model']['name']]
                    if track=='R2':args+=['--fixed-grasp']
                if track=='R3':
                    args+=['--reconstruct-code','--reconstruction-model',config['model']['name'],
                           '--reconstruction-schedule',robot.get('reconstruction_schedule','milestones'),
                           '--initial-sweep-views',str(robot.get('initial_sweep_views',4)),
                           '--max-model-rounds',str(robot.get('max_model_rounds',10)),
                           '--same-evidence-edit-budget',str(robot.get('same_evidence_edit_budget',1))]
                    if method=='agent' and str(config.get('reconstruction',{}).get('experimental_local_c2',False)).lower() in ('true','1'):
                        args+=['--experimental-local-c2']
                add(method,args,method=='agent' or track=='R3')
                add(method+'_delivery',[viga,ROOT/'scripts/deliver_reconstruction.py','--run',base/method])
                if track=='R3':
                    add(method+'_asset',[viga,ROOT/'scripts/evaluate_single_rgbd.py','--run',base/method])
                add(method+'_tsdf',[viga,ROOT/'scripts/evaluate_single_rgbd.py','--run',base/method,'--tsdf'])
    return commands

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/experiments/ycb_sim_v1.json')
    p.add_argument('--track',choices=('R1','R2','R3'),required=True);p.add_argument('--objects',nargs='+')
    p.add_argument('--methods',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--setup',choices=('fixed_top','moving_observer'),default='moving_observer');p.add_argument('--execute',action='store_true')
    p.add_argument('--initial-condition',help='Named predeclared placement from config.initial_conditions; R2/R3 only')
    p.add_argument('--reserved-test',action='store_true');a=p.parse_args();config=json.loads(a.config.read_text())
    initial_condition=None
    if a.initial_condition:
        if a.track=='R1':p.error('R1 fixture does not apply physical initial conditions')
        matches=[row for row in config.get('initial_conditions',[]) if row['id']==a.initial_condition]
        if len(matches)!=1:p.error('Initial condition must identify one predeclared config entry')
        initial_condition=matches[0]
        config['robot_protocol']={**config['robot_protocol'],
            'initial_offset_xy_m':initial_condition['offset_xy_m'],'initial_yaw_deg':initial_condition['yaw_deg']}
    if a.objects is None:a.objects=config['development_ids'][:1]
    if any(o not in config['development_ids'] for o in a.objects):
        if not a.reserved_test or not config['formal_test_ready']:p.error('Reserved testing requires an explicitly finalized protocol; readiness work uses development objects')
        if any(o not in config['reserved_test_ids'] for o in a.objects):p.error('Object outside declared split')
    if 'da3' in a.methods and 'colmap' in a.methods and a.methods.index('da3')<a.methods.index('colmap'):p.error('Place colmap before da3')
    output=a.output.resolve();commands=plan(config,a.objects,a.track,a.methods,output,a.setup)
    report=dict(protocol_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),commands=commands,execution_requested=a.execute,
        initial_condition=initial_condition,
        scope='R1 is a fixture/backend diagnostic. R2 holds grasp/backend fixed and physically compares view policies. R3 includes agent grasp/modeling. Full C2 is not implemented here.')
    if a.track == 'R3':
        report['reconstruction_environment'] = reconstruction_environment(config, os.environ)
        report['reconstruction_settings_source'] = 'Explicit protocol overrides; legacy undeclared settings resolved and recorded before execution'
    if not a.execute:print(json.dumps(report,indent=2));return
    output.mkdir(parents=True,exist_ok=False);(output/'plan.json').write_text(json.dumps(report,indent=2))
    env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',LD_LIBRARY_PATH=str(WORKSPACE/'omnisugar/envs/isaac/lib'),
        AGENT_MODEL=config['model']['name'],AGENT_RECONSTRUCTION_MODEL=config['model']['name'],AGENT_RECONSTRUCTION_REASONING_EFFORT='high',
        GPT6_ASTRA_BASE_URL='https://ai2robcowork.site/openai/v1')
    env.update(report.get('reconstruction_environment', {}))
    results=[]
    for i,command in enumerate(commands):
        child=env.copy()
        if not command['paid']:child['AGENT_OFFLINE_ONLY']='1'
        log=output/f'{i:02d}_{command["object"]}_{command["stage"]}.log'
        with log.open('w') as stream:result=subprocess.run(command['argv'],cwd=ROOT,env=child,stdout=stream,stderr=stream)
        results.append(dict(**command,exit_code=result.returncode,log=str(log)))
        (output/'execution.json').write_text(json.dumps(results,indent=2))
        # Preserve completed generations and failed task denominators; do not
        # skip all later methods just because one reconstruction method fails.
        if result.returncode and command['stage'] in ('capture','inputs'):break
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
