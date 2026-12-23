"""Cluster aligned representations. MTG and STG use the layer count in each section."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from ._io import embeddings, receipt


PRESETS = {
    'mtg_main': dict(head='section_lloyd', seed=20260903),
    'stg': dict(head='section_lloyd', seed=20260903),
    'cosmx': dict(k=4, head='lloyd', seed=20260903),
    'wholebrain': dict(k=37, head='minibatch', seed=0),
    'crc': dict(k=9, head='minibatch', seed=0),
    'xenium': dict(k=3, head='lloyd', seed=20260819),
}


def lloyd(k, seed):
    return KMeans(n_clusters=k, init='k-means++', random_state=seed, n_init=50,
                  max_iter=300, tol=1e-4, algorithm='lloyd')


def scores(reference, labels):
    return dict(ARI=adjusted_rand_score(reference, labels),
                NMI=normalized_mutual_info_score(reference, labels, average_method='arithmetic'))


def cortical_clusters(obs, x, fit, seed):
    """Fit only the layer-eligible cells of each section. Never pool section labels."""
    if not {'section', 'reference'} <= set(obs) or obs.section.isna().any():
        raise ValueError('Cortical metadata need section and reference columns.')
    if 'cluster_L1' in obs:
        fit = fit & ~obs.cluster_L1.isin(['oENDO', 'oMURAL']).to_numpy()
    elif 'fit' not in obs:
        raise ValueError('Provide cluster_L1 or an explicit fit mask excluding oENDO and oMURAL.')
    fit = fit & obs.reference.notna().to_numpy()
    kept = obs.loc[fit].copy()
    if kept.section.nunique() != obs.section.nunique():
        raise ValueError('Every section must contain eligible cells.')
    kept['cluster'] = -1
    metrics = {}
    with threadpool_limits(limits=1):
        for section, part in kept.groupby('section', sort=True):
            k = part.reference.nunique()
            labels = lloyd(k, seed).fit_predict(x[part.index])
            if np.unique(labels).size != k:
                raise ValueError(f'{section} yielded fewer than {k} clusters.')
            kept.loc[part.index, 'cluster'] = labels
            metrics[str(section)] = dict(K=k, n_fit=len(part), **scores(part.reference, labels))
    return kept, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--embeddings', type=Path, required=True)
    parser.add_argument('--preset', choices=PRESETS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    obs = pd.read_csv(args.metadata, dtype={'cell_id': str})
    x = embeddings(args.embeddings, obs.cell_id)
    cfg = PRESETS[args.preset]
    fit = np.ones(len(obs), bool)
    if 'fit' in obs:
        v = obs['fit'].astype(str).str.lower()
        if not v.isin(['true', 'false', '1', '0']).all():
            raise ValueError('fit must be boolean.')
        fit = v.isin(['true', '1']).to_numpy()
    if cfg['head'] == 'section_lloyd':
        obs, metrics = cortical_clusters(obs, x, fit, cfg['seed'])
        n_fit = len(obs)
    else:
        n_fit = int(fit.sum())
        if n_fit < cfg['k']:
            raise ValueError('Not enough cells in the fit mask.')
        if args.preset == 'xenium' and ('section' not in obs or obs.section.nunique() != 1):
            raise ValueError('Fit Xenium K3 separately in each section, on malignant cells only.')
        if cfg['head'] == 'lloyd':
            model = lloyd(cfg['k'], cfg['seed'])
        else:
            model = MiniBatchKMeans(n_clusters=cfg['k'], random_state=cfg['seed'], n_init=10,
                                    batch_size=4096, max_iter=300, max_no_improvement=30)
        model.fit(x[fit])
        obs['cluster'] = model.predict(x)
        metrics = scores(obs.reference[fit], obs.cluster[fit]) if 'reference' in obs else {}

    obs['niche'] = obs.cluster.map(lambda v: f'N{v:02d}')
    args.output.mkdir(parents=True, exist_ok=True)
    obs.to_csv(args.output / 'assignments.csv.gz', index=False)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
        for section, part in obs.groupby('section' if 'section' in obs else lambda _: 'all', sort=True):
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(part.x, part.y, c=part.cluster, cmap='tab20', s=1, rasterized=True)
            ax.set_aspect('equal')
            ax.set(title='NicheEnergy niches', xlabel='x', ylabel='y')
            fig.savefig(args.output / f'map_{section}.pdf', bbox_inches='tight')
            plt.close(fig)
    receipt(args.output, [args.metadata, args.embeddings], preset=args.preset,
            configuration=cfg, n_cells=len(x), n_fit=n_fit, metrics=metrics,
            scope='Fixed native-s clustering and simple maps.')


if __name__ == '__main__':
    main()
