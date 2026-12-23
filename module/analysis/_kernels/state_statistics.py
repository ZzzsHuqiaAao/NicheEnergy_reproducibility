"""Patient-level state abundance and spatial neighbour calculations."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
from functools import lru_cache
from scipy.spatial import cKDTree
from scipy.stats import rankdata
SEED=20261009


def bh(p):
    p=np.asarray(p,float);q=np.full(p.shape,np.nan);good=np.isfinite(p);v=p[good];o=np.argsort(v)
    z=np.empty(len(v));z[o]=np.minimum(1,np.minimum.accumulate((v[o]*len(v)/np.arange(1,len(v)+1))[::-1])[::-1]);q[good]=z;return q


def broad_crc(t):
    if t in ('B cells','plasma cells'):return 'B / plasma'
    if 'T cells' in t or t in ('Tregs','NK cells'):return 'T / NK'
    if 'macrophag' in t:return 'Macrophage'
    if t=='granulocytes':return 'Granulocyte'
    if t=='tumor cells':return 'Tumour'
    if t in ('stroma','smooth muscle'):return 'Smooth / stroma'
    return 'Other'


@lru_cache(maxsize=32)
def permuted_labels(labels,nperm):
    y=np.array(labels,float);rng=np.random.default_rng(SEED)
    indices=np.argsort(rng.random((nperm,len(y))),axis=1)
    return y[indices]


def basic_test(mat,donors,endpoint='case',nperm=10000,bootstrap=False):
    """Patient-level unadjusted tests, complete-case per feature."""
    rows=[]; rng=np.random.default_rng(SEED)
    for col in mat:
        a=mat[col].dropna();a=a.loc[a.index.intersection(donors.index)];yy=donors.loc[a.index,endpoint].to_numpy(float)
        good=np.isfinite(yy);a=a.iloc[np.flatnonzero(good)];yy=yy[good];xx=a.to_numpy(float)
        row={'feature':col,'n':len(xx),'endpoint':endpoint,'n0':int((yy==0).sum()),'n1':int((yy==1).sum())}
        if len(xx)<16 or (endpoint=='case' and min(row['n0'],row['n1'])<8) or np.std(xx)<1e-14:
            row.update(p=np.nan,effect=np.nan,status='insufficient_or_constant');rows.append(row);continue
        if endpoint=='case':
            effect=xx[yy==1].mean()-xx[yy==0].mean();perms=permuted_labels(tuple(yy),nperm)
            null=(perms/yy.sum()-(1-perms)/(len(yy)-yy.sum()))@xx
            row.update(mean0=float(xx[yy==0].mean()),mean1=float(xx[yy==1].mean()))
            if bootstrap:
                r0=xx[yy==0];r1=xx[yy==1];b=rng.choice(r1,(2000,len(r1))).mean(1)-rng.choice(r0,(2000,len(r0))).mean(1)
                row.update(ci_low=float(np.quantile(b,.025)),ci_high=float(np.quantile(b,.975)))
        else:
            rx=rankdata(xx);ry=rankdata(yy);rx=(rx-rx.mean())/rx.std();ry=(ry-ry.mean())/ry.std()
            effect=np.mean(rx*ry);null=permuted_labels(tuple(ry),nperm)@rx/len(rx)
        row.update(effect=float(effect),p=float((1+(np.abs(null)>=abs(effect)-1e-12).sum())/(nperm+1)),status='tested')
        rows.append(row)
    return pd.DataFrame(rows)


def get_neighbors(obs,coords,indices):
    ans=np.empty((len(indices),10),int); lookup=pd.Series(np.arange(len(indices)),index=indices)
    sub=obs.iloc[indices]
    for sid,part in sub.groupby('sample',sort=True):
        full=np.flatnonzero(obs['sample'].to_numpy()==sid);target=part.row.to_numpy();out=lookup.loc[target].to_numpy()
        _,nn=cKDTree(coords[full]).query(coords[target],k=11,workers=4);nn=full[nn]
        # Explicit self exclusion also handles exact-coordinate ties.
        for j,(cell,cand) in enumerate(zip(target,nn)):ans[out[j]]=cand[cand!=cell][:10]
    return ans


def tumor_state_tests(fractions, donors):
    """Test all CRC states as one family, using fixed patient and feature order."""
    # Both orders affect the assignment of seeded permutations and bootstrap draws.
    fractions = fractions.sort_index(key=lambda index: index.astype(str)).sort_index(axis=1)
    if not fractions.index.is_unique or not donors.index.is_unique:
        raise ValueError("Expected a single row per patient.")
    if not fractions.index.isin(donors.index).all() or not np.isfinite(fractions).all().all():
        raise ValueError("Each patient must have an observed state fraction and phenotype.")
    tested = basic_test(fractions, donors, "case", nperm=10000, bootstrap=True)
    if not tested.status.eq("tested").all():
        raise ValueError("A complete family of testable CRC tumor states is required.")
    tested = tested.sort_values("feature", key=lambda names: names.str[1:].astype(int)).reset_index(drop=True)
    tested["q"] = stats.false_discovery_control(tested.p, method="bh")
    tested["family_size"] = len(tested)
    return tested
