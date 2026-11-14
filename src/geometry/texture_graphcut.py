"""Bounded alpha-expansion for the existing measured-source Potts objective.

This changes only source labels. Invalid observations stay forbidden; it does
not adjust poses, invent colors, or make an unobserved surface observed.
"""
import numpy as np


def optimize_labels(unary, pairs, initial, penalty=.2, cycles=3):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow, breadth_first_order
    unary=np.asarray(unary,float);pairs=np.asarray(pairs,int);labels=np.asarray(initial,int).copy()
    if unary.ndim!=2 or labels.shape!=(unary.shape[1],) or pairs.ndim!=2 or pairs.shape[1]!=2:
        raise ValueError('Invalid source graph shape')
    if np.isnan(unary).any() or np.isneginf(unary).any() or (unary<0).any() or not 0<=penalty<=1 or not 1<=cycles<=5:
        raise ValueError('Invalid source costs')
    active=labels>=0
    if (labels>=len(unary)).any() or (labels < -1).any() or not np.isfinite(unary[labels[active],np.flatnonzero(active)]).all():
        raise ValueError('Initial labels must have measured support')
    if pairs.size and ((pairs<0).any() or (pairs>=len(labels)).any()):raise ValueError('Invalid adjacency')
    edges=pairs[active[pairs].all(1)]
    def energy(x):
        return float(unary[x[active],np.flatnonzero(active)].sum()+penalty*(x[edges[:,0]]!=x[edges[:,1]]).sum())
    history=[energy(labels)];accepted=0;attempted=0
    for cycle in range(cycles):
        changed=0
        for alpha in range(len(unary)):
            ids=np.flatnonzero(active&(labels!=alpha)&np.isfinite(unary[alpha]))
            if not len(ids):continue
            attempted+=1;n=len(ids);mapping=np.full(len(labels),-1,int);mapping[ids]=np.arange(n)
            d0=unary[labels[ids],ids].copy();d1=unary[alpha,ids].copy()
            left,right=edges.T;li,ri=mapping[left],mapping[right]
            both=(li>=0)&(ri>=0)
            # An edge to a fixed node becomes a unary term; fixed nodes never
            # acquire an invalid source merely to improve graph smoothness.
            for movable,fixed,local in ((left,right,li),(right,left,ri)):
                boundary=(local>=0)&(mapping[fixed]<0)
                np.add.at(d0,local[boundary],penalty*(labels[movable[boundary]]!=labels[fixed[boundary]]))
                np.add.at(d1,local[boundary],penalty*(alpha!=labels[fixed[boundary]]))
            p,q=li[both],ri[both];lp,lq=labels[left[both]],labels[right[both]]
            e00=penalty*(lp!=lq);e01=penalty*(lp!=alpha);e10=penalty*(alpha!=lq)
            coupling=(e01+e10-e00)/2
            np.add.at(d1,p,e10-e00-coupling);np.add.at(d1,q,e01-e00-coupling)
            minimum=np.minimum(d0,d1);d0-=minimum;d1-=minimum
            # x=0 is source-reachable (keep); x=1 is sink-side (alpha).
            source,sink=n,n+1;scale=10000.
            rr=np.r_[np.full(n,source),np.arange(n),p,q]
            cc=np.r_[np.arange(n),np.full(n,sink),q,p]
            capacity=np.rint(np.r_[d1,d0,coupling,coupling]*scale).astype(np.int64)
            graph=csr_matrix((capacity,(rr,cc)),shape=(n+2,n+2));graph.eliminate_zeros()
            flow=maximum_flow(graph,source,sink,method='dinic')
            residual=graph-flow.flow;residual.data=(residual.data>0).astype(np.int64);residual.eliminate_zeros()
            reached=breadth_first_order(residual,source,directed=True,return_predecessors=False)
            keep=np.zeros(n+2,bool);keep[reached]=True
            proposal=labels.copy();proposal[ids[~keep[:n]]]=alpha
            value=energy(proposal)
            # Integer capacities approximate costs; accept against the exact
            # original floating-point objective, not the quantized surrogate.
            if value < history[-1]-1e-9:
                changed+=int((proposal!=labels).sum());labels=proposal;accepted+=1;history.append(value)
        if not changed:break
    return labels,dict(optimizer='Potts alpha-expansion / SciPy Dinic',cycles=cycle+1,
        attempted_moves=attempted,accepted_moves=accepted,energy=history,
        invalid_sources_revived=0,GT_read=False,API_calls=0,
        scope='Improves the same conditional label energy; not image correspondence, intrinsic color, or quality acceptance.')


def run_external(unary,pairs,initial,penalty,output):
    """Keep SciPy outside Blender's Python/NumPy binary environment."""
    import hashlib,json,os,subprocess
    from pathlib import Path
    from project_paths import WORKSPACE
    root=Path(__file__).resolve().parents[2];out=Path(output)/'label_optimization';out.mkdir(exist_ok=True)
    src=out/'input.npz';np.savez_compressed(src,unary=unary,pairs=pairs,initial=initial,penalty=penalty)
    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','AUTH'))}
    env.update(AGENT_OFFLINE_ONLY='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    python=os.getenv('VIGA_PYTHON',str(WORKSPACE/'omnisugar/envs/viga/bin/python'))
    with (out/'execution.log').open('w') as stream:
        subprocess.run([python,str(root/'scripts/optimize_texture_labels.py'),'--input',str(src),'--output',str(out)],
            env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=900)
    report=json.loads((out/'report.json').read_text())
    if report['input_sha256']!=hashlib.sha256(src.read_bytes()).hexdigest():raise ValueError('Source-label input changed')
    return np.load(out/'labels.npy'),report
