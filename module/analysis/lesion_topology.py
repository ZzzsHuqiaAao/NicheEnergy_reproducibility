"""Replay frozen lesion alpha persistence from membership/energy inputs.

Uses exact manuscript selection, deterministic 1e-6 um jitter and HomCloud.
Component membership and tissue-supported lesion envelopes are upstream inputs;
this command does not silently reselect components or estimate new envelopes.
"""
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from ._io import receipt
from .main_xenium import TOP_FRACTION


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--members',type=Path,required=True,help='CSV: lesion_id,row,x,y,lesion_area_mm2; majority-class cells only')
    p.add_argument('--energy',type=Path,required=True,help='NPZ energy_percentile: 5 x complete-cell-row; same frozen row order')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from ._kernels.topology import add_deterministic_jitter,exact_top_indices,alpha_metrics
    members=pd.read_csv(a.members);runs=np.asarray(np.load(a.energy,allow_pickle=False)['energy_percentile'],np.float32)
    if runs.ndim!=2 or runs.shape[0]!=5 or not np.isfinite(runs).all():raise ValueError('Require five complete finite percentile arrays.')
    rows=[]
    for lesion,group in members.groupby('lesion_id',sort=True):
        points=add_deterministic_jitter(group[['x','y']].to_numpy(float),lesion)
        radius=math.sqrt(float(group.lesion_area_mm2.iloc[0])*1e6/math.pi)
        idx=group.row.to_numpy(int)
        for name,values in [('ensemble',runs.mean(axis=0))]+[(f'seed_{s}',runs[s]) for s in range(5)]:
            pick = exact_top_indices(values[idx], TOP_FRACTION)
            rows.append(dict(lesion_id=lesion, technical_run=name, top_fraction=TOP_FRACTION,
                             n_selected=len(pick), equivalent_radius_um=radius,
                             **alpha_metrics(points[pick], radius)))
    a.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(a.output/'alpha_observed_metrics.csv', index=False)
    table[['lesion_id', 'technical_run', 'h1_max_norm']].to_csv(a.output/'component_endpoint.csv', index=False)
    receipt(a.output, [a.members, a.energy], model_seeds=list(range(5)), top_fractions=[TOP_FRACTION],
            jitter_um=1e-6, jitter_seed=20260914, statistical_unit='computational lesion components within one patient')


if __name__ == '__main__':
    main()
