"""All-cell float64 Euclidean silhouette; chunking changes storage, never sampling."""
import numpy as np
import pandas as pd
import torch
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False

def exact(X, label_sets, chunk=256, progress=None, device="cuda"):
    n=len(X)
    # The translation improves numerical conditioning; Euclidean distances are invariant.
    x=torch.as_tensor(np.array(X, dtype=np.float64),device=device)
    x-=x.mean(dim=0,keepdim=True)
    norms=(x*x).sum(1)
    codes=[]; freqs=[]; groups=[]; widths=[]
    for labels in label_sets:
        c=pd.Categorical(labels).codes.astype('int64')
        assert len(c)==n and c.min()>=0 and len(np.unique(c))>1
        ct=torch.as_tensor(c,device=device)
        f=torch.bincount(ct)
        codes.append(ct);freqs.append(f)
        groups.append(torch.nn.functional.one_hot(ct,len(f)).double())
        widths.append(len(f))
    indicator=torch.cat(groups,dim=1)
    results=[np.empty(n,dtype=np.float64) for _ in label_sets]
    for start in range(0,n,chunk):
        end=min(n,start+chunk)
        distances=x[start:end]@x.T
        distances.mul_(-2).add_(norms[start:end,None]).add_(norms[None,:])
        distances.clamp_min_(0).sqrt_()
        distances[torch.arange(end-start,device=device),torch.arange(start,end,device=device)]=0
        sums=distances@indicator
        offset=0
        for k,(c,f,w) in enumerate(zip(codes,freqs,widths)):
            sf=sums[:,offset:offset+w];offset+=w
            idx=torch.arange(end-start,device=device);own=c[start:end]
            a=sf[idx,own]/(f[own]-1)
            means=sf/f
            means[idx,own]=torch.inf
            b=means.min(1).values
            val=(b-a)/torch.maximum(a,b)
            val=torch.where(f[own]==1,0,val)
            results[k][start:end]=torch.nan_to_num(val).cpu().numpy()
        del distances,sums
        if progress and (start==0 or end==n or start//chunk%100==0):progress(end,n)
    del x,indicator,groups,norms
    torch.cuda.empty_cache()
    return results
