"""Offline LPIPS on shared canonical renders; never used for model selection."""
from _bootstrap import ROOT
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
import torch


def image_tensor(path):
    rgba=np.asarray(Image.open(path).convert('RGBA'),dtype=np.float32)/255
    rgb=rgba[:,:,:3]*rgba[:,:,3:]+1-rgba[:,:,3:]
    # LPIPS requires RGB NCHW in [-1, 1]. Same full canvas for both assets;
    # no individual crop, object recentering, or silhouette alignment.
    return torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0)*2-1


def evaluate(runs):
    torch.set_num_threads(4)
    model=lpips.LPIPS(net='alex',version='0.1',verbose=False).eval()
    learned=Path(lpips.__file__).parent/'weights/v0.1/alex.pth'
    backbone=Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth'
    provenance={'package':'lpips','package_version':version('lpips'),'network':'alex','lpips_version':'0.1',
        'learned_weights_sha256':hashlib.sha256(learned.read_bytes()).hexdigest(),
        'backbone_weights_sha256':hashlib.sha256(backbone.read_bytes()).hexdigest(),
        'source':'https://github.com/richzhang/PerceptualSimilarity',
        'protocol':'Official pretrained LPIPS, full fixed canonical canvas, RGBA composited over white, RGB [-1,1], no resize/alignment/crop; lower is better. Offline only, never checkpoint selection.'}
    for run in runs:
        status=run/'status.json'
        if status.exists() and json.loads(status.read_text()).get('state') in ('running','queued','waiting_key','waiting_retry'):
            meta=json.loads((run/'metadata.json').read_text()) if (run/'metadata.json').exists() else {}
            if meta.get('episode_status')!='completed':
                raise ValueError('Evaluate only finished generation')
        views=[]
        with torch.inference_mode():
            for path in sorted((run/'comparison_frames').glob('original_*.png')):
                other=path.with_name(path.name.replace('original_','reconstructed_'))
                if not other.exists():raise ValueError('Missing paired reconstruction render')
                a,b=image_tensor(path),image_tensor(other)
                if a.shape!=b.shape:raise ValueError('Canonical render sizes differ')
                views.append({'view':path.stem.removeprefix('original_'),
                    'lpips_alex':float(model(a,b).item()),'canvas_wh':[a.shape[3],a.shape[2]],
                    'original_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'reconstructed_sha256':hashlib.sha256(other.read_bytes()).hexdigest()})
        if not views:raise ValueError('No independent paired renders; LPIPS not computed')
        camera_path=run/'comparison_frames/protocol.json'
        camera_protocol=json.loads(camera_path.read_text()) if camera_path.exists() else {'camera_fit':'unknown'}
        result={**provenance,'camera_protocol':camera_protocol,'views':views,'mean_lpips_alex':float(np.mean([v['lpips_alex'] for v in views]))}
        (run/'lpips.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({'run':run.name,'views':len(views),'mean_lpips_alex':result['mean_lpips_alex']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    evaluate([run.resolve() for run in parser.parse_args().runs])
