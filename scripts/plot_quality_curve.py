"""Plot every completed checkpoint, without selecting the best GT-scored round."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    a=parser.parse_args();run=a.run.resolve();state=json.loads((run/'status.json').read_text())['state']
    if state not in ('completed','failed'):raise ValueError('Plot only ended experiments')
    meta=json.loads((run/'metadata.json').read_text());source=run/'online_metrics.json'
    report=json.loads(source.read_text());rounds=report['rounds']
    actions=json.loads((run/'actions.json').read_text())
    captures=[r['step'] for r in actions if r.get('tool')=='capture_verified_view']
    x=np.array([sum(step<=r['simulation_step'] for step in captures) for r in rounds],float)
    if len(x)<2 or np.any(np.diff(x)<=0):raise ValueError('Need distinct completed acquisition checkpoints')
    f2=np.array([r['fscore_at_2mm'] for r in rounds]);f5=np.array([r['fscore_at_5mm'] for r in rounds]);cd=np.array([r['chamfer_mean_m']*1000 for r in rounds])
    output=run/'evaluation';output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained')
    axes[0].plot(x,cd,'o-',color='#b95e28',label='Symmetric sampled CD')
    axes[0].set_ylabel('CD (mm, lower is better)');axes[0].set_ylim(bottom=0)
    axes[1].plot(x,f2,'o-',color='#2766a5',label='F@2 mm')
    axes[1].plot(x,f5,'s-',color='#297b63',label='F@5 mm');axes[1].set_ylim(0,1.03)
    axes[1].set_ylabel('F-score (higher is better)');axes[1].legend(frameon=False,loc='lower right')
    for ax in axes:
        ax.set_xlabel('Accepted held-view captures (0 = pregrasp model)');ax.set_xticks(x);ax.grid(alpha=.18)
    fig.suptitle(run.name+' | all completed checkpoints',fontsize=11)
    for suffix in ('png','svg','pdf'):fig.savefig(output/('quality_curve.'+suffix),dpi=180)
    plt.close(fig)
    curve={'run':str(run),'episode_state':state,'requested_held_capture_budget':meta.get('explore_views'),
        'observed_capture_prefix':[int(v) for v in x],
        'normalization':'Trapezoidal integral over accepted held captures from first to last completed checkpoint, divided by that observed interval. No extrapolation, failed tail padding, best-round selection, or comparison across unequal budgets.',
        'F2_AUC_observed_prefix':float(np.trapz(f2,x)/(x[-1]-x[0])),
        'F5_AUC_observed_prefix':float(np.trapz(f5,x)/(x[-1]-x[0])),
        'checkpoints':[{'round':r['round'],'held_captures':int(n),'CD_mm':float(c),'F2':float(a),'F5':float(b),'model_compute_elapsed_s':r['elapsed_s']} for r,n,c,a,b in zip(rounds,x,cd,f2,f5)],
        'source_metrics_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'plotter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'GT_evaluation_only':True,'online_feedback_allowed':False,'quality_pass':None,
        'scope':'Single development episode, not a multi-seed benchmark or isolated causal ablation of the active policy.'}
    (output/'quality_curve.json').write_text(json.dumps(curve,indent=2))
    print(json.dumps({k:curve[k] for k in ['run','F2_AUC_observed_prefix','F5_AUC_observed_prefix']}),flush=True)


if __name__=='__main__':main()
