"""Offline inspection only: does not import an SDK or connect/move hardware."""
from _bootstrap import ROOT
import argparse,json,math
from pathlib import Path


def inspect_config(path):
    path=Path(path).resolve();data=json.loads(path.read_text());issues=[]
    def issue(key,message):issues.append({'field':key,'issue':message})
    if data.get('schema_version')!=1 or data.get('backend')!='real':issue('schema','Expected real backend schema_version 1')
    if data.get('units')!={'length':'m','angle':'rad','time':'s'}:issue('units','Use metres, radians, seconds in the adapter boundary')
    for name in ('left','right'):
        arm=data.get('robot',{}).get(name,{})
        if not isinstance(arm.get('dof'),int) or isinstance(arm.get('dof'),bool) or arm['dof']<1:issue('robot.'+name+'.dof','Set actual joint count; do not assume Franka/7 DoF')
        elif len(arm.get('joint_names',[]))!=arm['dof']:issue('robot.'+name+'.joint_names','Names/order must match SDK and URDF')
        if arm.get('sdk_angle_unit') not in ('rad','deg'):issue('robot.'+name+'.sdk_angle_unit','Declare SDK units and convert to radians')
    cameras=data.get('cameras',{})
    sensor_mode=data.get('sensor_mode','rgb')
    if sensor_mode not in ('rgbd','top_rgbd','rgb'):issue('sensor_mode','Expected rgbd, top_rgbd or rgb')
    for name,mode in [('top','rgbd' if sensor_mode in ('rgbd','top_rgbd') else 'rgb'),
                      ('wrist_left','rgb'),('wrist_right','rgbd' if sensor_mode=='rgbd' else 'rgb')]:
        if cameras.get(name,{}).get('modality')!=mode:issue('cameras.'+name+'.modality','Expected '+mode)
        if mode=='rgbd':
            value=cameras.get(name,{}).get('depth_scale_m_per_unit')
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
                issue('cameras.'+name+'.depth_scale_m_per_unit','RGB-D requires a measured positive finite depth scale')
    for name,arm in [('wrist_left','left'),('wrist_right','right')]:
        if cameras.get(name,{}).get('parent_arm')!=arm:issue('cameras.'+name+'.parent_arm','Wrong flange parent')
    # Compare against the template so omitted fields cannot silently pass.
    template=json.loads((ROOT/'configs/real_dual_arm.example.json').read_text())
    def walk(expected,actual,prefix=''):
        for key,value in expected.items():
            full=f'{prefix}.{key}'.lstrip('.');v=actual.get(key) if isinstance(actual,dict) else None
            if key=='depth_scale_m_per_unit' and prefix.startswith('cameras.') and cameras.get(prefix.split('.')[-1],{}).get('modality')=='rgb':continue
            if isinstance(value,dict):walk(value,v if isinstance(v,dict) else {},full)
            elif value is None and (v is None or v==''):issue(full,'Not configured')
            elif key.endswith('_file') or key=='urdf':
                if isinstance(v,str):
                    file=Path(v);file=file if file.is_absolute() else path.parent/file
                    if not file.is_file():issue(full,'Referenced file does not exist')
                    elif key.startswith('T_'):
                        try:
                            matrix=json.loads(file.read_text())
                            if len(matrix)!=4 or any(len(row)!=4 for row in matrix) or not all(math.isfinite(float(x)) for row in matrix for x in row) or any(abs(float(a)-b)>1e-6 for a,b in zip(matrix[3],[0,0,0,1])):raise ValueError()
                            r=[row[:3] for row in matrix[:3]]
                            for i in range(3):
                                for j in range(3):
                                    if abs(sum(r[k][i]*r[k][j] for k in range(3))-(1 if i==j else 0))>1e-4:raise ValueError()
                            det=r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])-r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])+r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0])
                            if abs(det-1)>1e-4:raise ValueError()
                        except (ValueError,TypeError,KeyError):issue(full,'Expected a proper SE(3) 4x4 JSON matrix, metres')
            if key in ('depth_scale_m_per_unit','minimum_tracking_confidence') or full.startswith('execution.') and key.endswith(('_s','_m','_rad_s','_m_s')):
                if v is not None and (not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0):issue(full,'Expected a positive finite value from hardware/calibration')
    walk(template,data)
    return {'configuration_complete':not issues,'issues':issues,'sdk_imported':False,'hardware_connected':False,
        'mainline_camera_roles':{'grasp':['top','wrist_left'],'reconstruction':['top','wrist_right']},
        'mainline_depth_contract_satisfied':sensor_mode=='rgbd' and not any(i['field'].startswith(('cameras.','sensor_mode')) for i in issues),
        'motion_implemented':False,'note':'Configuration completeness is not device readiness. The new SDK, checked executor, perception and watchdog still need integration and validation; this command never enables motion.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    try:report=inspect_config(a.config)
    except (OSError,ValueError,TypeError):raise SystemExit('Invalid configuration file (no SDK loaded)')
    print(json.dumps(report,ensure_ascii=False,indent=2));raise SystemExit(0 if report['configuration_complete'] else 2)
