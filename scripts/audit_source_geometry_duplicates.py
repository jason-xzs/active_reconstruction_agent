"""Source-only near-duplicate screening; never reads reconstruction outcomes."""
from _bootstrap import ROOT
import argparse,datetime,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from project_paths import WORKSPACE


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def rigid_fit(x,y):
    a=x.mean(0);b=y.mean(0);u,_,vt=np.linalg.svd((x-a).T@(y-b));r=vt.T@u.T
    if np.linalg.det(r)<0:vt[-1]*=-1;r=vt.T@u.T
    return r,b-r@a


def align(source,target):
    tree=cKDTree(target);small=source[::8];candidates=[]
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            r=np.eye(3)[:,order]*np.array(signs)
            if np.linalg.det(r)<0:continue
            candidates.append((float(tree.query(small@r.T)[0].mean()),r))
    outcomes=[]
    for _,r in sorted(candidates,key=lambda x:x[0])[:3]:
        t=np.zeros(3)
        for _ in range(25):
            moved=source@r.T+t;distance,ids=tree.query(moved);keep=distance<=np.quantile(distance,.95)
            nr,nt=rigid_fit(moved[keep],target[ids[keep]]);r=nr@r;t=nr@t+nt
            if np.linalg.norm(nt)<1e-7 and np.linalg.norm(nr-np.eye(3))<1e-6:break
        moved=source@r.T+t
        score=float(tree.query(moved)[0].mean()+cKDTree(moved).query(target)[0].mean())
        outcomes.append((score,r,t))
    return min(outcomes,key=lambda x:x[0])[1:]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inventory','split','exposure','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_calls=0,test_images_read=False,
        generated_assets_read=False,split_changed=False,surface_samples=10000,seed=41,
        normalization='Area-sampled centroid and RMS surface radius; rigid rotations plus uniform size normalization; no reflections.',
        candidate_gate='Normalized D2 quantiles within 0.10 and PCA variance fractions within 0.10; this screen is not an exhaustive equivalence proof.',
        flag_rule='After rigid alignment, both directions have >= 97% sampled surface within 0.02 RMS radius and symmetric mean triangle distance <= 0.008 RMS radius.',
        flag_meaning='Similar source geometry requiring family review; not automatic evidence of identical semantics or appearance. No automatic exclusions.',
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [a.inventory,a.split,a.exposure,Path(__file__)]})
    save(out/'protocol.json',protocol)
    split=json.loads(a.split.read_text());test={r['id'] for r in split['objects']}
    exposed=set(json.loads(a.exposure.read_text())['exposed_or_not_audited_ids']);library=json.loads(a.inventory.read_text())['objects']
    sys.path.insert(0,str(WORKSPACE/'omnisugar/software/open3d-baseline-py311'));import open3d as o3d
    data=[];rng=np.random.default_rng(41);ia=rng.integers(0,10000,20000);ib=rng.integers(0,10000,20000)
    for row in library:
        config=Path(row['asset_json']);cfg=json.loads(config.read_text());mesh=trimesh.load(config.parent/cfg['reference_mesh'],force='mesh',process=False)
        points=trimesh.sample.sample_surface(mesh,10000,seed=41)[0];center=points.mean(0);radius=float(np.sqrt(((points-center)**2).sum(1).mean()))
        points=(points-center)/radius;vals,axes=np.linalg.eigh(points.T@points/len(points));axes=axes[:,::-1]
        if np.linalg.det(axes)<0:axes[:,-1]*=-1
        points=points@axes;vertices=(mesh.vertices-center)@axes/radius
        canonical=trimesh.Trimesh(vertices=vertices,faces=mesh.faces,process=False)
        scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(mesh.faces))))
        data.append(dict(id=row['identity'],points=points,scene=scene,eigen=vals[::-1]/sum(vals),radius=radius,
            descriptor=np.quantile(np.linalg.norm(points[ia]-points[ib],axis=1),[.1,.25,.5,.75,.9]),
            role='test' if row['identity'] in test else 'exposed' if row['identity'] in exposed else 'reserve',mesh_sha256=row['mesh_sha256']))
    pairs=[]
    for i,x in enumerate(data):
        for j,y in enumerate(data[:i]):
            if np.max(np.abs(x['descriptor']-y['descriptor']))<=.10 and np.max(np.abs(x['eigen']-y['eigen']))<=.10:pairs.append((i,j))
    # Known rigid/scale-equivalent control, independent of any benchmark pair.
    x=data[0]['points'][::4];rotation=trimesh.transformations.rotation_matrix(.6,[.4,.7,.2])[:3,:3]
    y=x@rotation.T+np.array([.1,-.04,.02]);rr,tt=align(x,y)
    control=float(cKDTree(y).query(x@rr.T+tt)[0].mean())
    if control>1e-5:raise ValueError('Synthetic identity control failed: '+str(control))
    rows=[]
    for number,(i,j) in enumerate(pairs):
        x,y=data[i],data[j];rotation,translation=align(x['points'][::4],y['points'][::4])
        forward=y['scene'].compute_distance(o3d.core.Tensor((x['points']@rotation.T+translation).astype(np.float32))).numpy()
        backward=x['scene'].compute_distance(o3d.core.Tensor(((y['points']-translation)@rotation).astype(np.float32))).numpy()
        f=float((forward<=.02).mean());b=float((backward<=.02).mean());mean=float((forward.mean()+backward.mean())/2)
        row=dict(a=x['id'],b=y['id'],roles=[x['role'],y['role']],forward_coverage=f,backward_coverage=b,
            symmetric_distance_RMS=mean,flagged=min(f,b)>=.97 and mean<=.008,
            raw_mesh_hash_equal=x['mesh_sha256']==y['mesh_sha256'],uniform_scale_ratio=y['radius']/x['radius'])
        rows.append(row)
        save(out/'status.json',dict(state='running',screened_objects=len(data),all_possible_pairs=len(data)*(len(data)-1)//2,candidate_pairs=len(pairs),completed_pairs=len(rows),flagged=[r for r in rows if r['flagged']]))
    result=dict(state='completed',screened_objects=len(data),all_possible_pairs=len(data)*(len(data)-1)//2,candidate_pairs=len(pairs),completed_pairs=len(rows),
        synthetic_rigid_control_distance=control,flagged=[r for r in rows if r['flagged']],pairs=rows,protocol=protocol,split_changed=False)
    save(out/'status.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('pairs','protocol')}))


if __name__=='__main__':main()
