"""Niche and within-identity measured RNA contrasts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path


def bh(p):
    p=np.asarray(p,dtype=float); shape=p.shape; a=p.ravel(); order=np.argsort(a)
    adj=np.minimum.accumulate((a[order]*len(a)/np.arange(1,len(a)+1))[::-1])[::-1]
    ans=np.empty_like(a); ans[order]=np.minimum(1,adj)
    return ans.reshape(shape)


def grouped(x, codes, k):
    n=np.bincount(codes,minlength=k)
    g=sparse.csr_matrix((np.ones(len(codes)),(codes,np.arange(len(codes)))),shape=(k,len(codes)))
    return np.asarray(g@x)/n[:,None],g,n


def de(x,linear,codes,genes,groups):
    """Tie-corrected two-sided Wilcoxon rank sum, BH over genes per contrast."""
    ncell,p=x.shape; mean,g,n=grouped(x,codes,len(groups)); frac=np.asarray(g@(x>0))/n[:,None]
    lm=np.asarray(g@linear)/n[:,None]
    outside=(x.sum(0)[None,:]-mean*n[:,None])/(ncell-n[:,None])
    outfrac=((x>0).sum(0)[None,:]-frac*n[:,None])/(ncell-n[:,None])
    lmout=(linear.sum(0)[None,:]-lm*n[:,None])/(ncell-n[:,None])
    z=np.zeros_like(mean,dtype=float)
    for start in range(0,p,64):
        b=x[:,start:start+64]
        r=stats.rankdata(b,axis=0,method='average')
        sums=np.asarray(g@r)
        tie=np.array([np.sum((c.astype(float)**3-c)) for j in range(b.shape[1])
                      for _,c in [np.unique(b[:,j],return_counts=True)]])
        var=n[:,None]*(ncell-n[:,None])/12*(ncell+1-tie/(ncell*(ncell-1)))
        z[:,start:start+b.shape[1]]=np.divide(sums-n[:,None]*(ncell+1)/2,
                np.sqrt(np.maximum(var,0)),out=np.zeros_like(sums),where=var>0)
    pval=2*stats.norm.sf(np.abs(z)); q=np.vstack([bh(row) for row in pval])
    fc=np.log2((lm+1e-3)/(lmout+1e-3))
    frames=[]
    for j,name in enumerate(groups):
        f=pd.DataFrame(dict(niche=name,gene=genes,mean_in=mean[j],mean_out=outside[j],
            fraction_in=frac[j],fraction_out=outfrac[j],log2fc=fc[j],z=z[j],p=pval[j],q=q[j],
            n_in=int(n[j]),n_out=int(ncell-n[j])))
        f['marker']=(f.q<.05)&(f.log2fc>=.5)&(f.fraction_in>=.1)&((f.fraction_in-f.fraction_out)>=.05)
        frames.append(f)
    return pd.concat(frames,ignore_index=True),mean,frac
