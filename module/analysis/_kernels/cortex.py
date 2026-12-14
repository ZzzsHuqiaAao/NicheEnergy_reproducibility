"""Section-specific cortical niche marker tests."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
from .molecular import bh


def de_test(log,norm,det,groups,genes,min_in=50,min_rest=100):
    """Two-sided normal-approximation Mann-Whitney, pooled ranks + tie correction."""
    n,g=log.shape
    ranks=stats.rankdata(log,axis=0,method='average').astype(np.float64)
    tie=np.empty(g)
    for j in range(g):
        _,nums=np.unique(log[:,j],return_counts=True)
        tie[j]=1.-np.sum(nums.astype(float)**3-nums)/(n**3-n)
    rows=[]
    for group in sorted(np.unique(groups)):
        sel=groups==group; a=int(sel.sum()); b=n-a
        if a<min_in or b<min_rest: continue
        mean_in=norm[sel].mean(0); mean_out=norm[~sel].mean(0)
        di=det[sel].mean(0); do=det[~sel].mean(0)
        u=ranks[sel].sum(0)-a*(a+1)/2
        var=a*b*(n+1)/12*tie
        z=np.divide(u-a*b/2,np.sqrt(var),out=np.zeros(g),where=var>0)
        p=2*stats.norm.sf(np.abs(z))
        rows.append(pd.DataFrame(dict(niche=group,gene=genes,rank_z=z,p=p,q=bh(p),
             log2fc=np.log2((mean_in+.1)/(mean_out+.1)),detect_in=di,detect_out=do,
             mean_normalized_in=mean_in,mean_normalized_out=mean_out,n_in=a,n_out=b)))
    out=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    if len(out): out['qualified']=(out.q<.05)&(out.log2fc>=.5)&(out.detect_in>=.1)&((out.detect_in-out.detect_out)>=.05)
    return out


def select_markers(de,per_niche=2):
    selected=[]; used=set()
    for niche,g in de[de.qualified].groupby('niche',sort=True):
        picked=0
        for row in g.sort_values(['rank_z','gene'],ascending=[False,True]).to_dict('records'):
            if row['gene'] in used: continue
            row['selection_order']=picked+1; selected.append(row);used.add(row['gene']);picked+=1
            if picked>=per_niche:break
    return pd.DataFrame(selected)
