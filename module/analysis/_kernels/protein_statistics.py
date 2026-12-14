"""Patient-level paired protein contrasts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
SEED=20261010


def bh(p):
    p=np.asarray(p,float);q=np.full(p.shape,np.nan);good=np.isfinite(p);v=p[good]
    order=np.argsort(v);r=np.empty(len(v));r[order]=np.minimum(1,np.minimum.accumulate((v[order]*len(v)/np.arange(1,len(v)+1))[::-1])[::-1]);q[good]=r
    return q


def paired_stats(delta,n_perm=10000,n_boot=5000):
    x=np.asarray(delta,float);x=x[np.isfinite(x)]
    if len(x)<10:return dict(n=len(x),effect=np.nan,p=np.nan,ci_low=np.nan,ci_high=np.nan)
    rng=np.random.default_rng(SEED);obs=x.mean()
    null=(rng.choice([-1.,1.],size=(n_perm,len(x)))@x)/len(x)
    boot=rng.choice(x,size=(n_boot,len(x)),replace=True).mean(1)
    return dict(n=len(x),effect=float(obs),p=float((1+(np.abs(null)>=abs(obs)-1e-12).sum())/(n_perm+1)),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))


def group_stats(x,group,n_perm=10000,n_boot=5000):
    x=np.asarray(x,float);group=np.asarray(group,bool);good=np.isfinite(x);x=x[good];group=group[good]
    a,b=x[group],x[~group]
    if min(len(a),len(b))<5:return dict(n_positive=len(a),n_negative=len(b),effect=np.nan,p=np.nan,ci_low=np.nan,ci_high=np.nan)
    rng=np.random.default_rng(SEED);obs=a.mean()-b.mean();hits=0
    for _ in range(n_perm):
        y=rng.permutation(group);d=x[y].mean()-x[~y].mean();hits+=abs(d)>=abs(obs)-1e-12
    boot=rng.choice(a,(n_boot,len(a))).mean(1)-rng.choice(b,(n_boot,len(b))).mean(1)
    return dict(n_positive=len(a),n_negative=len(b),mean_positive=float(a.mean()),mean_negative=float(b.mean()),effect=float(obs),p=(hits+1)/(n_perm+1),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))


def pair_means(values,anchors,min_n=10):
    d=pd.DataFrame(values);cols=list(d.columns)
    d['sample']=anchors['sample'].astype(str).to_numpy();d['donor']=anchors.donor.astype(str).to_numpy();d['S1']=anchors.state.eq('S1').to_numpy()
    counts=d.groupby(['sample','S1']).size().unstack(fill_value=0)
    eligible=counts.index[(counts.get(True,0)>=min_n)&(counts.get(False,0)>=min_n)]
    d=d[d['sample'].isin(eligible)]
    core=d.groupby(['sample','donor','S1'])[cols].mean()
    patient=core.groupby(['donor','S1'])[cols].mean()
    return core,patient
