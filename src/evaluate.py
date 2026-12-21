"""Fixed-mask evaluation, with per-pulsar summaries. Default is validation only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import torch
from dataset import load,make_mask,inputs,CONDITIONS
from models import Reconstructor


def interpolate(y,observed,method):
    grid=np.arange(len(y)); known=grid[observed]
    if method=='linear':
        return np.interp(grid,known,y[observed])
    # Constant continuation outside observed interval for both baselines.
    return CubicSpline(known,y[observed],bc_type='natural')(np.clip(grid,known[0],known[-1]))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/processed/v1/profiles.npz'))
    p.add_argument('--out',type=Path,required=True); p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--mask-seed',type=int,help='Base seed, with condition index added')
    a=p.parse_args()
    mask_seed = a.mask_seed if a.mask_seed is not None else (9100 if a.split=='validation' else 19100)
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    torch.set_num_threads(4)
    profiles,split,groups=load(a.data); ids=np.flatnonzero(split==a.split)
    model=None
    if a.checkpoint:
        ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        import hashlib
        if ckpt['config']['dataset_sha256']!=hashlib.sha256(a.data.read_bytes()).hexdigest():
            raise ValueError('checkpoint dataset mismatch')
        model=Reconstructor(ckpt['config']['model'],not ckpt['config']['no_mask'])
        model.load_state_dict(ckpt['state_dict']); model.eval()
    rows=[]
    with torch.no_grad():
        for k,(kind,ratio) in enumerate(CONDITIONS):
            rng=np.random.default_rng(mask_seed+k)
            for idx in ids:
                y=profiles[idx]; m=make_mask(256,kind,ratio,rng)
                predictions={method:interpolate(y,m,method) for method in ('linear','spline')}
                if model is not None:
                    x,c,s=inputs(y,m)
                    predictions['model']=model(torch.from_numpy(x[None]))[0].numpy()*s+c
                for method,pred in predictions.items():
                    pred[m]=y[m]
                    rows.append(dict(index=int(idx),pulsar_id=int(groups[idx]),kind=kind,ratio=ratio,method=method,
                                     rmse=float(np.sqrt(np.mean((pred[~m]-y[~m])**2))),
                                     peak_absolute_error=float(abs(pred.max()-y.max())),
                                     mean_intensity_absolute_error=float(abs(pred.mean()-y.mean()))))
    with (a.out/'per_sample.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for kind,ratio in CONDITIONS:
        for method in sorted({r['method'] for r in rows}):
            subset=[r for r in rows if (r['kind'],r['ratio'],r['method'])==(kind,ratio,method)]
            record=dict(kind=kind,ratio=ratio,method=method)
            for metric in ('rmse','peak_absolute_error','mean_intensity_absolute_error'):
                record[metric]=float(np.mean([np.mean([r[metric] for r in subset if r['pulsar_id']==g]) for g in sorted({r['pulsar_id'] for r in subset})]))
            summary.append(record)
    (a.out/'summary.json').write_text(json.dumps(dict(split=a.split,mask_seed=mask_seed,units='uncalibrated digitized mean; resampled profiles',aggregation='equal weight per pulsar',metrics=summary),indent=2)+'\n')
    print(f'{a.split}: {len(ids)} profiles evaluated; {a.out}')

if __name__=='__main__': main()
