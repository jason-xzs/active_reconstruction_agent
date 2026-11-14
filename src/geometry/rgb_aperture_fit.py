"""Bounded fitting of existing cylindrical CSG cuts to clean RGB silhouettes.

This deliberately small AST reader does not execute a generated Python program.
It supports literal metric solids and simple loops, not general Blender scenes.
Material/bevel appearance is excluded from the proxy; actual Blender renders
must independently pass the same observation checks before a result is adopted.
"""
from project_paths import WORKSPACE
import ast
import operator
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, label
from scipy.optimize import minimize
from geometry.rgb_silhouette_fit import silhouette


def bind_parameter(code, binding, value):
    """Edit a named primitive argument without scaling its containing solid.

    The binding addresses calls in the GENERATED program, never target CAD.
    Every matching literal must agree with the declared initial value; ambiguous
    or stale bindings fail instead of silently changing an unrelated parameter.
    """
    tree=ast.parse(code);count=0
    if not np.isfinite([value,binding['initial'],binding['lower'],binding['upper']]).all():
        raise ValueError('Nonfinite parameter')
    if not binding['lower']<=value<=binding['upper'] or binding['lower']>=binding['upper']:
        raise ValueError('Parameter outside declared bounds')
    for node in ast.walk(tree):
        if not (isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
                and node.func.id==binding['function'] and node.args
                and isinstance(node.args[0],ast.Constant) and node.args[0].value==binding['label']):continue
        index=binding['argument']
        if type(index) is not int or index<1 or index>=len(node.args):raise ValueError('Invalid parameter argument')
        if binding.get('mode')=='multiply_expression':
            if ast.unparse(node.args[index])!=binding['expression'] or binding['initial']!=1.:
                raise ValueError('Stale argument expression')
            node.args[index]=ast.copy_location(ast.BinOp(left=node.args[index],op=ast.Mult(),right=ast.Constant(float(value))),node.args[index])
        else:
            old=ast.literal_eval(node.args[index])
            if type(old) not in (int,float) or abs(old-binding['initial'])>1e-12:
                raise ValueError('Stale or ambiguous parameter binding')
            node.args[index]=ast.copy_location(ast.Constant(float(value)),node.args[index])
        count+=1
    if count!=binding.get('call_count',1):raise ValueError('Parameter call count changed')
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


def fit_program_parameter(source, output, binding, holdout_ids=(6,7), samples=9):
    """Bounded actual CSG search using RGB boundaries in changed regions.

    Executes all candidate programs once in Blender, then scores their actual
    triangulated surfaces. Reuses fixed cameras and model-derived edit regions;
    target segmentation/depth/CAD are never loaded. This is a proposal, not a
    topology/asset certificate, and requires a retained-source render check.
    """
    import json,hashlib,os,subprocess
    from PIL import Image
    from scipy.ndimage import binary_dilation
    from policy.viga_adapter import BLENDER,validate_scene_code
    source=Path(source);output=Path(output)
    code=(source/'model.py').read_text();cal=json.loads((source/'inputs/cameras.json').read_text())
    views=cal['views']
    if not 3<=len(views)<=8 or any(v.get('phase') not in ('pregrasp','pregrasp_auxiliary') for v in views):
        raise ValueError('Parameter fit requires static calibrated views')
    if not 3<=samples<=17:raise ValueError('Use a bounded 3..17 sample search')
    from itertools import product
    bindings=binding.get('parameters',[binding])
    if not 1<=len(bindings)<=3:raise ValueError('At most three coupled local parameters')
    n=samples if len(bindings)==1 else 5
    baseline=[b['initial'] for b in bindings]
    values=[baseline]+[list(x) for x in product(*[np.linspace(b['lower'],b['upper'],n) for b in bindings])
        if not np.allclose(x,baseline,atol=1e-12,rtol=0)]
    programs=[]
    for row in values:
        candidate=code
        if row!=baseline:
            for b,x in zip(bindings,row):candidate=bind_parameter(candidate,b,float(x))
        programs.append(candidate)
    for text in programs:validate_scene_code(text)
    output.mkdir(parents=True,exist_ok=False)
    (output/'candidates.json').write_text(json.dumps({'values':values,'programs':programs}))
    # One isolated Blender process, no imported target file and no API.
    batch='''import bpy,json,numpy as np,sys
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--')+1]);data=json.loads((out/'candidates.json').read_text());arrays={}
for i,code in enumerate(data['programs']):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 exec(compile(code,'generated_parameter_candidate','exec'),{'__name__':'__generated_scene__','bpy':bpy})
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();vv=[];ff=[];offset=0
 for obj in sorted([o for o in bpy.context.scene.objects if o.type=='MESH'],key=lambda o:o.name):
  evaluated=obj.evaluated_get(deps);mesh=evaluated.to_mesh();mesh.calc_loop_triangles();m=np.array(obj.matrix_world)
  v=np.array([x.co[:] for x in mesh.vertices]);f=np.array([x.vertices[:] for x in mesh.loop_triangles],dtype=np.int64)
  vv.append(v@m[:3,:3].T+m[:3,3]);ff.append(f+offset);offset+=len(v);evaluated.to_mesh_clear()
 arrays[str(i)+'_vertices']=np.concatenate(vv);arrays[str(i)+'_faces']=np.concatenate(ff)
np.savez_compressed(out/'candidate_geometry.npz',**arrays)
'''
    (output/'evaluate_programs.py').write_text(batch)
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','AUTH'))}
    env['LD_LIBRARY_PATH']=str(WORKSPACE/'omnisugar/envs/isaac/lib')
    with (output/'geometry.log').open('w') as log:
        subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','2',
            '--python',str(output/'evaluate_programs.py'),'--',str(output)],env=env,stdout=log,stderr=log,check=True,timeout=300)
    geometry=np.load(output/'candidate_geometry.npz',allow_pickle=False)
    predicted=[[silhouette(geometry[str(i)+'_vertices'],geometry[str(i)+'_faces'],v) for v in views] for i in range(len(values))]
    scores=[];regions=[];usable=[]
    for j,v in enumerate(views):
        changed=np.logical_or.reduce([row[j]^predicted[0][j] for row in predicted])
        roi=binary_dilation(changed,iterations=4)
        rgb=np.array(Image.open(source/'inputs'/v['image']).convert('RGB'))
        if binding.get('boundary_mode')=='uniform_background':
            border=np.concatenate((rgb[:3].reshape(-1,3),rgb[-3:].reshape(-1,3),rgb[:,:3].reshape(-1,3),rgb[:,-3:].reshape(-1,3)))
            background=np.median(border,axis=0)
            if np.percentile(np.abs(border-background),99)>3:raise ValueError('Background is not uniform; request observed segmentation')
            foreground=np.max(np.abs(rgb.astype(float)-background),axis=2)>12
            edge=(foreground&~cv2.erode(foreground.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool))&roi
        else:edge=(cv2.Canny(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),45,100)>0)&roi
        usable.append(bool(edge.sum()>=8 and roi.sum()>=20))
        distance=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,5)
        regions.append(roi);values_j=[]
        for row in predicted:
            boundary=(row[j]&~cv2.erode(row[j].astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool))&roi
            if edge.sum()<8 or boundary.sum()<8:values_j.append(None);continue
            reverse=cv2.distanceTransform((~boundary).astype(np.uint8),cv2.DIST_L2,5)
            values_j.append(float(.5*(np.minimum(distance[boundary],8).mean()+np.minimum(reverse[edge],8).mean())))
        scores.append(values_j)
    # Candidate-dependent visibility must not turn an unavailable baseline
    # score into infinity and then manufacture an improvement. Compare the
    # exact same finite, observable views for every candidate.
    common=[usable[j] and all(x is not None for x in row) for j,row in enumerate(scores)]
    train=[j for j,v in enumerate(views) if v['id'] not in holdout_ids and common[j]]
    held=[j for j,v in enumerate(views) if v['id'] in holdout_ids and common[j]]
    if len(train)<2 or not held:raise ValueError('Need edit evidence in two training and one withheld view')
    errors=np.array([[np.inf if x is None else x for x in row] for row in scores]).T
    best=int(np.argmin(errors[:,train].mean(1)))
    accepted=bool(best!=0 and errors[best,train].mean()<errors[0,train].mean()*.95
        and errors[best,held].mean()<=errors[0,held].mean() and np.max(errors[best,held]-errors[0,held])<.1)
    (output/'model.py').write_text(programs[best])
    serial_errors=[[float(x) if np.isfinite(x) else None for x in row] for row in errors]
    report={'binding':binding,'values':values,'scores_by_candidate':serial_errors,'view_ids':[v['id'] for v in views],
        'training_views':[views[j]['id'] for j in train],'holdout_views':[views[j]['id'] for j in held],
        'selected_value':values[best],'selected_index':best,'accepted_by_RGB_geometry':accepted,
        'source_code_sha256':hashlib.sha256(code.encode()).hexdigest(),
        'source_calibration_sha256':hashlib.sha256((source/'inputs/cameras.json').read_bytes()).hexdigest(),
        'RGB_sha256':{v['image']:hashlib.sha256((source/'inputs'/v['image']).read_bytes()).hexdigest() for v in views},
        'API_calls':0,'target_CAD_read':False,'sensor_depth_used':False,'observed_segmentation_loaded':False,
        'generated_silhouettes_used':True,
        'known_fixture_pose_used':any(v.get('object_pose_source')=='known_static_fixture_calibration' for v in views),
        'scope':'Actual Blender CSG changed independently of body transforms. RGB boundary selection in generated edit regions; no GT selection. Geometry heldout views were seen by initial model generation.'}
    (output/'parameter_fit.json').write_text(json.dumps(report,indent=2));return report


def rendered_mask(path):
    """Read a saved alpha channel, including VIGA's separate alpha artifact."""
    from PIL import Image
    path=Path(path)
    with Image.open(path) as image:
        if 'A' in image.getbands():return np.asarray(image.getchannel('A'))>127
    alpha=path.with_name(path.name.replace('view_', 'alpha_', 1))
    if alpha==path or not alpha.is_file():raise ValueError('No recorded alpha mask for rendered image')
    with Image.open(alpha) as image:
        if image.mode not in ('1','L'):raise ValueError('Separate alpha mask must be single channel')
        return np.asarray(image.convert('L'))>127


def prism_outline(points, low, high):
    """Validate the same simple bounded polygon contract as the Blender helper."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 128:
        raise ValueError('Prism needs 3..128 planar vertices')
    if not np.isfinite(p).all() or np.max(np.abs(p)) > 2 or not np.isfinite([low, high]).all() or max(abs(low), abs(high)) > 2 or high-low <= 1e-6:
        raise ValueError('Invalid metric prism bounds')
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError('Repeated prism vertex')
    def cross(a,b,c):
        u,v=b-a,c-a
        return float(u[0]*v[1]-u[1]*v[0])
    def on(a,b,c):
        return abs(cross(a,b,c)) < 1e-12 and np.all(c >= np.minimum(a,b)-1e-12) and np.all(c <= np.maximum(a,b)+1e-12)
    for i in range(len(p)):
        a,b=p[i],p[(i+1)%len(p)]
        for j in range(i+1,len(p)):
            if j==(i+1)%len(p) or i==(j+1)%len(p):continue
            c,d=p[j],p[(j+1)%len(p)]
            if (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0) or any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b))):
                raise ValueError('Prism polygon self-intersects')
    area=sum(p[i,0]*p[(i+1)%len(p),1]-p[(i+1)%len(p),0]*p[i,1] for i in range(len(p)))
    if abs(area)<1e-10:raise ValueError('Prism polygon has negligible area')
    return p if area>0 else p[::-1]


class _SolidReference(int):
    """Keep mutable Blender object references distinct from numeric literals."""


class SolidProgram:
    def __init__(self, code):
        self.nodes = []; self.env = {}; self.root = None; self.live_roots = []
        tree = ast.parse(code)
        if any(isinstance(n, ast.Attribute) and n.attr in ('primitive_cube_add', 'primitive_cylinder_add', 'from_pydata', 'matrix_world') for n in ast.walk(tree)):
            raise ValueError('Use explicit solid helpers without scene transforms')
        self.statements(tree.body)
        if self.root is None: raise ValueError('No supported solid program')
        self.cuts = sorted({n['args'][1] for n in self.nodes if n['kind'] == 'solid_boolean'
                            and n['operation'] == 'DIFFERENCE'
                            and self.nodes[n['args'][1]]['kind'] == 'solid_cylinder'})
        if not self.cuts: raise ValueError('No existing cylindrical subtraction to fit')
        names = [self.nodes[i]['name'] for i in self.cuts]
        if len(set(names)) != len(names): raise ValueError('Cutter names must be unique')

    @staticmethod
    def contains_solid(node):
        return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id.startswith('solid_') for n in ast.walk(node))

    def value(self, n):
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.Name): return self.env[n.id]
        if isinstance(n, (ast.Tuple, ast.List)): return tuple(self.value(x) for x in n.elts)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(n.op, ast.USub) else 1) * self.value(n.operand)
        if isinstance(n, ast.BinOp):
            op = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
                  ast.Div:operator.truediv, ast.Mod:operator.mod}.get(type(n.op))
            if op: return op(self.value(n.left), self.value(n.right))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            name = n.func.id; args = [self.value(x) for x in n.args]
            kw = {x.arg:self.value(x.value) for x in n.keywords}
            if name == 'enumerate': return tuple(enumerate(*args))
            if name == 'range': return tuple(range(*args))
            if name in ('solid_box', 'solid_prism', 'solid_cylinder', 'solid_boolean'):
                if name == 'solid_box':
                    node = dict(kind=name, name=args[0], lower=args[1], upper=args[2])
                elif name == 'solid_prism':
                    outline=prism_outline(args[1],args[2],args[3])
                    node=dict(kind=name,name=args[0],outline=outline.tolist(),low=args[2],high=args[3])
                elif name == 'solid_cylinder':
                    node = dict(kind=name, name=args[0], axis=args[1], radius=args[2],
                                low=args[3], high=args[4], center=kw.get('center_uv', args[5] if len(args)>5 else (0,0)),
                                segments=kw.get('segments', args[6] if len(args)>6 else 64))
                else:
                    operation = kw.get('operation', args[2] if len(args)>2 else 'DIFFERENCE')
                    if operation not in ('DIFFERENCE', 'UNION', 'INTERSECT'): raise ValueError('Unsupported Boolean')
                    if len(args)<2 or not all(isinstance(x,_SolidReference) for x in args[:2]):
                        raise ValueError('Boolean operands must be existing solids')
                    if args[0] == args[1] or any(x not in self.live_roots for x in args[:2]):
                        raise ValueError('Boolean operands must be distinct live solids')
                    remove_cutter = kw.get('remove_cutter', args[3] if len(args)>3 else True)
                    if type(remove_cutter) is not bool:
                        raise ValueError('remove_cutter must be a Boolean literal')
                    node = dict(kind=name, args=args[:2], operation=operation)
                self.nodes.append(node); self.root = len(self.nodes)-1
                result = _SolidReference(self.root)
                if name == 'solid_boolean':
                    self.live_roots[self.live_roots.index(args[0])] = result
                    if remove_cutter:self.live_roots.remove(args[1])
                    # The Blender helper edits its first object in place. A
                    # generated program may ignore its return value or keep
                    # several names for that same object. Preserve all aliases,
                    # without changing an integer loop counter equal to its id.
                    for key,value in list(self.env.items()):
                        if isinstance(value,_SolidReference) and value == args[0]:
                            self.env[key] = result
                else:
                    self.live_roots.append(result)
                return result
        raise ValueError('Unsupported geometry expression: '+ast.dump(n)[:140])

    def bind(self, target, value):
        if isinstance(target, ast.Name): self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if len(target.elts) != len(value): raise ValueError('Invalid tuple assignment')
            for t,v in zip(target.elts,value): self.bind(t,v)
        else: raise ValueError('Unsupported assignment')

    def statements(self, nodes):
        for n in nodes:
            has = self.contains_solid(n)
            if isinstance(n, ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0], (ast.Name,ast.Tuple,ast.List)):
                if has: self.bind(n.targets[0], self.value(n.value))
                else:
                    try: value = self.value(n.value)
                    except (KeyError, ValueError, TypeError): continue
                    self.bind(n.targets[0], value)
            elif isinstance(n, ast.For) and has:
                sequence = self.value(n.iter)
                if len(sequence)>32: raise ValueError('Geometry loop exceeds fixed limit')
                for value in sequence: self.bind(n.target,value); self.statements(n.body)
            elif isinstance(n, ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='solid_boolean':
                self.value(n.value)
            elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute):
                attr = n.targets[0]
                if attr.attr in ('location','rotation_euler','scale') and isinstance(attr.value,ast.Name) and attr.value.id in self.env:
                    expected = (1,1,1) if attr.attr=='scale' else (0,0,0)
                    if self.value(n.value)!=expected: raise ValueError('Nonidentity object transform unsupported')
            elif has: raise ValueError('Unsupported geometry control flow')

    def initial(self):
        return np.array([[self.nodes[i]['radius'], *self.nodes[i]['center']] for i in self.cuts],float).ravel()*1000

    def mesh(self, x):
        dependency=str(WORKSPACE/'omnisugar/software/geometry-deps')
        if dependency not in sys.path: sys.path.insert(0,dependency)
        import manifold3d as m
        params = dict(zip(self.cuts,np.asarray(x).reshape(-1,3)/1000)); cache = {}
        def build(i):
            if i in cache: return cache[i]
            n = self.nodes[i]
            if n['kind']=='solid_box':
                lo=np.array(n['lower']); hi=np.array(n['upper'])
                if np.any(hi<=lo): raise ValueError('Invalid box bounds')
                result=m.Manifold.cube(hi-lo).translate(lo)
            elif n['kind']=='solid_prism':
                result=m.CrossSection([np.asarray(n['outline'])]).extrude(n['high']-n['low']).translate((0,0,n['low']))
            elif n['kind']=='solid_cylinder':
                radius,u,v=params.get(i,[n['radius'],*n['center']]); axis=n['axis']
                if axis not in 'XYZ' or radius<=0 or n['high']<=n['low']: raise ValueError('Invalid cylinder')
                result=m.Manifold.cylinder(n['high']-n['low'],radius,circular_segments=n['segments'],center=True)
                if axis=='X': result=result.rotate((0,90,0))
                if axis=='Y': result=result.rotate((-90,0,0))
                center=[]; uv=iter([u,v])
                for j in range(3):center.append((n['low']+n['high'])/2 if j=='XYZ'.index(axis) else next(uv))
                result=result.translate(center)
            else:
                a,b=map(build,n['args'])
                result={'UNION':operator.add,'DIFFERENCE':operator.sub,'INTERSECT':operator.xor}[n['operation']](a,b)
            cache[i]=result; return result
        # Blender exports EVERY remaining mesh object, not just the last
        # Boolean target. Concatenate independent bodies; never invent a union.
        vertices=[]; faces=[]; offset=0
        for root in self.live_roots:
            result=build(root)
            if result.is_empty() or result.volume()<=0: raise ValueError('Empty or invalid CSG')
            mesh=result.to_mesh(); v=np.asarray(mesh.vert_properties)[:,:3]
            vertices.append(v);faces.append(np.asarray(mesh.tri_verts)+offset);offset+=len(v)
        return np.concatenate(vertices),np.concatenate(faces)


def interior_holes(mask):
    mask=np.asarray(mask,bool); holes=binary_fill_holes(mask)&~mask; ids,count=label(holes)
    sizes=np.bincount(ids.ravel()); keep=sizes>=16; keep[0]=False
    return keep[ids]


def overlap_scores(rendered, observed):
    def iou(a,b):
        union=(a|b).sum(); return float((a&b).sum()/union) if union else 1.
    return iou(rendered,observed),iou(interior_holes(rendered),interior_holes(observed))


def fit(program, views, masks, transform=None, max_evaluations=1200):
    if len(views)<2 or len(views)!=len(masks): raise ValueError('Need multiple clean calibrated views')
    for v,m in zip(views,masks):
        if v.get('phase')!='pregrasp' or m.shape!=(v['height'],v['width']) or m.sum()<30:
            raise ValueError('Invalid clean silhouette')
        if m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():raise ValueError('Truncated clean silhouette')
    matrix=np.eye(4) if transform is None else np.asarray(transform)
    hole_views=np.array([bool(interior_holes(m).any()) for m in masks])
    if not hole_views.any():raise ValueError('No observed enclosed aperture to constrain this fit')
    start=program.initial(); bounds=[]
    for r,u,v in start.reshape(-1,3):bounds.extend([(r*.6,r*1.6),(u-3,u+3),(v-3,v+3)])
    ranges=np.diff(bounds,axis=1).ravel(); calls=0
    def scores(x):
        vertices,faces=program.mesh(x);vertices=vertices@matrix[:3,:3].T+matrix[:3,3]
        return np.array([overlap_scores(silhouette(vertices,faces,v),m) for v,m in zip(views,masks)])
    baseline=scores(start)
    def objective(x):
        nonlocal calls
        calls+=1;s=scores(x)
        # Empty target-hole images have no aperture IoU denominator. Keep
        # their foreground constraint, without awarding a free perfect hole
        # score that jumps to zero when a tiny projected aperture appears.
        return .65*(1-s[:,0].mean())+.35*(1-s[hole_views,1].mean())+.001*np.mean(((x-start)/ranges)**2)
    result=minimize(objective,start,method='Powell',bounds=bounds,options={'maxfev':max_evaluations,'maxiter':12,'xtol':.005,'ftol':1e-5})
    candidate=scores(result.x)
    accepted=bool(candidate[hole_views,1].mean()>baseline[hole_views,1].mean()+.02 and np.min(candidate[:,0]-baseline[:,0])>=-.01)
    override={program.nodes[i]['name']:{'radius':float(p[0]/1000),'center_uv':(p[1:]/1000).tolist()} for i,p in zip(program.cuts,result.x.reshape(-1,3))}
    return {'accepted_by_proxy':accepted,'baseline_scores':baseline.tolist(),'candidate_scores':candidate.tolist(),
            'score_columns':['foreground_iou','interior_hole_iou'],'view_ids':[v['id'] for v in views],
            'hole_evidence_view_ids':[v['id'] for v,h in zip(views,hole_views) if h],
            'overrides':override,'baseline_parameters_mm':start.tolist(),'fitted_parameters_mm':result.x.tolist(),
            'bounds_mm':bounds,'evaluations':calls,'optimizer':'Powell; one fixed initial point',
            'max_evaluations':max_evaluations,'transform':matrix.tolist(),'GT_used_for_fitting':False,'api_calls':0,
            'scope':'Existing cylindrical cuts only; fixed axes, endpoints, boxes/prism outlines, topology and cameras. Circular-cut hypothesis and predicted masks may be wrong. No texture/hidden-surface claim.'}
