"""Masking and normalization using observed samples only (True = observed)."""
import numpy as np

CONDITIONS = [(kind,ratio) for kind in ('random','block') for ratio in (.1,.3,.5)]


def make_mask(length, kind, ratio, rng):
    n=int(round(length*ratio))
    if not 0<n<length:
        raise ValueError('mask must hide some but not all samples')
    observed=np.ones(length,dtype=bool)
    if kind=='random':
        observed[rng.choice(length,n,replace=False)]=False
    elif kind=='block':
        start=int(rng.integers(0,length-n+1)); observed[start:start+n]=False
    else:
        raise ValueError(kind)
    return observed


def inputs(profile, observed):
    visible=profile[observed]
    center=float(visible.mean()); scale=max(float(visible.std()),.01)
    normalized=np.zeros_like(profile,dtype=np.float32)
    normalized[observed]=(visible-center)/scale
    grid=np.arange(len(profile))
    linear=np.interp(grid,grid[observed],normalized[observed]).astype('float32')
    return np.stack([linear,observed.astype('float32')]),center,scale


def batch(profiles, seed, condition=None):
    rng=np.random.default_rng(seed)
    xs,ys,masks=[],[],[]
    for profile in profiles:
        kind,ratio=condition or CONDITIONS[int(rng.integers(len(CONDITIONS)))]
        mask=make_mask(len(profile),kind,ratio,rng)
        x,c,s=inputs(profile,mask)
        xs.append(x); ys.append((profile-c)/s); masks.append(mask)
    return np.array(xs,dtype='float32'),np.array(ys,dtype='float32'),np.array(masks)


def load(path):
    data=np.load(path,allow_pickle=False)
    x,split,groups=data['profiles'],data['split'],data['pulsar_id']
    if x.ndim!=2 or x.shape[1]!=256 or not np.isfinite(x).all():
        raise ValueError('invalid profiles')
    group_sets=[set(groups[split==s]) for s in ('train','validation','test')]
    if any(not s for s in group_sets) or any(group_sets[i]&group_sets[j] for i in range(3) for j in range(i)):
        raise ValueError('empty split or pulsar leakage')
    return x,split,groups
