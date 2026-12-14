"""Per-section malignant-population K=3 scoring for supplied representations.

Metadata contains cell_id, section and reference (DCIS_1, DCIS_2 or Invasive).
Each method/seed NPZ contains obs_names and embedding in exactly that row order.
The default uses the five joint NicheEnergy runs in Figure 4 and Figure S22.
Supply separate embeddings to repeat the analysis.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from ._io import embeddings, receipt
from ._notebook import require_inputs

METHODS = ('NicheEnergy',)
SEEDS = tuple(range(5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--representations', type=Path, required=True,
                        help='Directory with METHOD/seedN.npz files')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error('Duplicate methods or seeds')
    paths = {(method, seed): args.representations / method / f'seed{seed}.npz'
             for method in args.methods for seed in args.seeds}
    require_inputs(args.metadata, *paths.values())
    cells = pd.read_csv(args.metadata, dtype={'cell_id': str, 'section': str})
    if not {'cell_id', 'section', 'reference'}.issubset(cells) or not cells.cell_id.is_unique:
        raise ValueError('Metadata requires unique cell_id, section and reference.')
    if cells[['cell_id', 'section', 'reference']].isna().any().any():
        raise ValueError('Metadata cannot contain missing IDs, sections or references.')
    if set(cells.reference) != {'DCIS_1', 'DCIS_2', 'Invasive'}:
        raise ValueError('Supply malignant-only rows and the three stated reference categories.')
    if set(cells.section) != {'Rep_1', 'Rep_2'}:
        raise ValueError('Supply both Rep_1 and Rep_2, retaining their section labels.')
    records = []
    for (method, seed), path in paths.items():
        values = embeddings(path, cells.cell_id, key='embedding')
        for section, part in cells.groupby('section', sort=True):
            model = KMeans(n_clusters=3, random_state=20260819, n_init=50,
                           max_iter=300, tol=1e-4, algorithm='lloyd')
            labels = model.fit_predict(values[part.index.to_numpy()])
            records.append(dict(method=method, seed=seed, section=section, n_cells=len(part),
                                ARI=adjusted_rand_score(part.reference, labels),
                                NMI=normalized_mutual_info_score(part.reference, labels, average_method='arithmetic')))
    table = pd.DataFrame(records)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / 'population_seed_metrics.csv', index=False)
    table.groupby(['section', 'method'])[['ARI', 'NMI']].agg(['count', 'mean', 'std', 'sem']).to_csv(args.output / 'population_summary.csv')
    receipt(args.output, [args.metadata, *paths.values()], methods=args.methods, configured_seeds=args.seeds,
            downstream_seed=20260819, k=3, n_init=50, statistical_unit='two serial sections from one patient; seeds are technical repeats')


if __name__ == '__main__':
    main()
