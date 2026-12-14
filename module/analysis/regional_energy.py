"""Paired regional interface-minus-core bootstrap, Figure 4h.

Input is the frozen region table after applying invasive-cell, distance-band,
and minimum-support rules. This command preserves the 15 regions and all signs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import receipt

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--regions',type=Path,required=True);p.add_argument('--section',default='Rep_2');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 table=pd.read_csv(a.regions);table=table[table.replicate.eq(a.section)]
 table=table.assign(band=np.where(table.region_group.str.startswith('Interface'),'interface','core'))
 pairs=table.pivot(index='spatial_block_500um',columns='band',values='block_median_energy_percentile')
 if pairs.isna().any().any():raise ValueError('Every region must retain both interface and core.')
 differences=(pairs.interface-pairs.core).to_numpy()
 recorded=table.groupby('spatial_block_500um').interface_minus_core.first().reindex(pairs.index).to_numpy()
 if not np.allclose(differences,recorded,atol=1e-14,rtol=0):raise ValueError('Saved paired contrasts disagree with band medians.')
 rng=np.random.default_rng(20260902)
 boot=np.median(rng.choice(differences,size=(5000,len(differences)),replace=True),axis=1)
 result=dict(section=a.section,n_regions=len(differences),median_paired_difference=float(np.median(differences)),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))
 a.output.mkdir(parents=True,exist_ok=True);pd.DataFrame([result]).to_csv(a.output/'paired_interval.csv',index=False)
 receipt(a.output,[a.regions],result=result,seed=20260902,bootstrap_resamples=5000,statistical_unit='paired spatial regions within one section',note='No P value calculated; paired contrast differs from subtracting group medians.')

if __name__=='__main__':main()
