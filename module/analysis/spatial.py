"""Figure 3 and Supplementary Figures 6–18 from spatial assignments and coordinates."""
from pathlib import Path
from string import ascii_lowercase

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba_array
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


DATA = Path(__file__).resolve().parent / 'source_data/spatial'
METHODS = ['NicheEnergy', 'SIMVI', 'DECIPHER', 'SpiceMix', 'CellCharter',
           'STAGATE+Harmony', 'STAGATE', 'GraphST+Harmony', 'GraphST', 'NSF', 'scVI', 'Harmony']
MAIN = ['NicheEnergy', 'SIMVI', 'DECIPHER', 'GraphST', 'STAGATE', 'CellCharter',
        'Harmony', 'scVI', 'NSF', 'SpiceMix', 'STAGATE+Harmony', 'GraphST+Harmony']
CORES = ['4_8_B', '9_17_B', '18_36_A']
EXAMPLES = {'MTG': 'H18.06.006.MTG.4000.rep3', 'CRC': CORES[0], 'CosMx': 'single ROI'}


def load(dataset):
    with np.load(DATA / f'{dataset}.npz', allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def energy(data, section):
    mask = data['energy_section'] == section
    raw = data['energy_raw'][:, mask]
    np.testing.assert_array_equal(data['energy_run'], np.arange(3 if section in CORES else 10))
    percentiles = (rankdata(raw, axis=1) / (raw.shape[1] + 1)).astype('float32')
    return data['energy_xy'][mask], percentiles.mean(axis=0)


def scores(data, raw, mask=None):
    use = data['evaluated'] if mask is None else (data['evaluated'] & mask)
    y, z = data['reference'][use], raw[use]
    return (adjusted_rand_score(y, z),
            normalized_mutual_info_score(y, z, average_method='arithmetic'))


def cortical_section(data, section):
    """Recover the map and verify each section-specific score before color matching."""
    mask = (data['section'] == section) & data['evaluated']
    part = data.copy()
    for key in ('xy', 'section', 'obs_name', 'reference', 'evaluated'):
        part[key] = data[key][mask]
    for key in ('raw', 'mapped', 'raw_by_run'):
        part[key] = data[key][..., mask]
    k = len(np.unique(part['reference']))
    roster = pd.read_csv(DATA / 'cortical_runs.csv')
    rows = roster[roster.section == section].set_index(['method', 'seed'])
    dataset, = rows.dataset.unique()
    scores_by_run = pd.read_csv(DATA.parents[2] / 'metrics/source_data/benchmark_seed_axes.csv')
    reported = scores_by_run[scores_by_run.dataset == dataset]
    expected = pd.MultiIndex.from_frame(reported[['method', 'seed']])
    pd.testing.assert_index_equal(rows.index.sort_values(), expected.sort_values())
    np.testing.assert_array_equal(rows['K'].unique(), [k])
    np.testing.assert_array_equal(rows.n_evaluated.unique(), [mask.sum()])
    shown = rows[rows.shown]
    seed, = shown.index.get_level_values('seed').unique()
    np.testing.assert_equal(len(shown), len(data['methods']))
    np.testing.assert_array_equal(part['raw'], part['raw_by_run'][seed])
    means = {}
    for i, method in enumerate(data['methods']):
        valid = []
        for index, raw in enumerate(part['raw_by_run'][:, i]):
            if (method, index) not in rows.index:
                np.testing.assert_equal(raw, -1)
                continue
            row = rows.loc[(method, index)]
            np.testing.assert_array_equal(np.unique(raw), np.arange(k))
            values = scores(part, raw)
            np.testing.assert_allclose(values, [row.ARI, row.NMI], rtol=0, atol=1e-12)
            valid.append(values)
        if section == EXAMPLES['MTG']:
            np.testing.assert_equal(len(valid), 10)
        means[method] = np.mean(valid, axis=0)
    return part, means


def _scatter(ax, xy, colors, size, invert=True, **kwargs):
    order = np.random.default_rng(330).permutation(len(xy))
    points = ax.scatter(*xy[order].T, c=colors[order], s=size, rasterized=True,
                        linewidths=0, **kwargs)
    ax.set_aspect('equal', adjustable='datalim')
    if invert:
        ax.invert_yaxis()
    ax.axis('off')
    return points


def main_energy():
    xy, values = energy(load('MTG'), EXAMPLES['MTG'])
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    points = _scatter(ax, xy, values, 9, cmap='magma', vmin=0, vmax=1)
    ax.set_title('Cell-wise energy · MTG replicate 3')
    fig.colorbar(points, ax=ax, fraction=.035, pad=.04, label='Energy percentile', ticks=[0, .5, 1])
    fig.tight_layout()
    return fig


def _key(data, dataset, main):
    labels = data['reference_names']
    if main:
        mapping = pd.read_csv(DATA / 'Figure3_cluster_display_numbers.csv')
        by_name = mapping[mapping.dataset == dataset].drop_duplicates('matched_reference')
        lookup = by_name.set_index('matched_reference')['display_number']
        labels = [f'{lookup[label]}   {label}' for label in labels]
    pairs = list(zip(data['colors'], labels))
    if not main and dataset in ('MTG', 'STG'):
        present = set(np.unique(data['reference']).tolist())
        pairs = [pairs[idx] for idx in range(len(pairs)) if idx in present]
    return [Patch(color=color, label=label) for color, label in pairs]


def matched_colors(data, dataset):
    if dataset == 'CRC':
        cohort = pd.read_csv(DATA / 'CRC_full_cohort_counts.csv')
    mapped = []
    for method, raw in zip(data['methods'], data['raw']):
        if dataset in ('MTG', 'STG'):
            # Match only layers present in this section, retaining the common L1–L6 palette.
            layers, compact = np.unique(data['reference'], return_inverse=True)
            counts = np.zeros((len(layers), len(layers)), dtype=int)
            np.add.at(counts, (raw, compact), 1)
            _, columns = linear_sum_assignment(-counts)
            mapped.append(layers[columns][raw])
            continue
        if dataset == 'CRC':
            rows = cohort[cohort.method == method].sort_values('raw_cluster')
            counts = rows[list(data['reference_names'])].to_numpy().T
            np.testing.assert_equal(counts.sum(), 253819)
        else:
            use = data.get('evaluated', np.ones(len(raw), dtype=bool))
            counts = np.zeros((len(data['colors']), raw.max() + 1), dtype=int)
            np.add.at(counts, (data['reference'][use], raw[use]), 1)
        rows, columns = linear_sum_assignment(-counts)
        lookup = counts.argmax(axis=0)
        lookup[columns] = rows
        mapped.append(lookup[raw])
    np.testing.assert_array_equal(mapped, data['mapped'])
    return mapped


def partition(dataset, section, main=False):
    d = load(dataset)
    cortical = dataset in ('MTG', 'STG')
    if cortical:
        d, means = cortical_section(d, section)
    methods = (MAIN if main else METHODS) + (['STARLING'] if dataset == 'CRC' else [])
    available = list(d['methods'])
    matched = matched_colors(d, dataset)
    selected = d['section'] == section
    xy = d['xy'][selected]
    colors = to_rgba_array(d['colors'])
    size = {'CRC': 3.2, 'CosMx': .6, 'STG': 2.5, 'MTG': 3}.get(dataset, .55)
    label = {'MTG': 'MTG replicate ' + section[-1], 'STG': 'STG replicate ' + section[-1],
             'CRC': 'CRC CODEX · ' + section, 'CosMx': 'CosMx lymph node'}.get(dataset, section)
    fig, axes = plt.subplots(4, 4, figsize=(13, 8.2 if dataset == 'CosMx' else 11))
    fig.subplots_adjust(left=.025, right=.975, bottom=.11, top=.9, hspace=.49, wspace=.1)
    for ax in axes.flat:
        ax.axis('off')
    if main:
        metrics = pd.read_csv(DATA / 'Figure3_all_method_metrics.csv')
        metrics = metrics[metrics.dataset == dataset].set_index('method')
        np.testing.assert_array_equal(sorted(available), sorted(metrics.index))
    for j, method in enumerate(['Reference', *methods]):
        ax = axes.flat[j]
        prefix = '' if main else ascii_lowercase[j] + '   '
        ax.set_title(prefix + method, fontsize=11, loc='left' if prefix else 'center')
        if j and method not in available:
            ax.text(.5, .5, 'N/A', color='.45', ha='center', transform=ax.transAxes)
            continue
        if j == 0:
            indices = d['reference']
        else:
            i = available.index(method)
            indices = matched[i]
            if main:
                row = metrics.loc[method]
                if cortical:
                    np.testing.assert_equal((row.K, row.n_fit), (len(np.unique(d['reference'])), selected.sum()))
                ari, nmi = scores(d, d['raw'][i], selected)
                n_eval = int((selected & d['evaluated']).sum())
                np.testing.assert_equal((selected.sum(), n_eval),
                                        (row.n_displayed, row.n_evaluated))
                np.testing.assert_allclose([ari, nmi], [row.ARI, row.NMI], rtol=0, atol=1e-12)
                label_scores = f'{ari:.2f} / {nmi:.2f}'.replace('-0.00', '0.00')
                ax.text(.5, -.045, label_scores, ha='center', transform=ax.transAxes)
        _scatter(ax, xy, colors[indices[selected]], size, invert=not (main and dataset == 'CRC'))
    if cortical:
        label += f"   ·   K = {len(np.unique(d['reference']))}"
    if main:
        n_eval = int((selected & d['evaluated']).sum())
        label += f"   ·   ARI / NMI across {n_eval:,} cells"
    else:
        ax = axes.flat[len(methods) + 1]
        coords, values = energy(d, section)
        ax.set_title(ascii_lowercase[len(methods) + 1] + '   Energy', fontsize=11, loc='left')
        points = _scatter(ax, coords, values, size, cmap='magma', vmin=0, vmax=1)
        cax = axes.flat[-1].inset_axes([.06, .48, .85, .08])
        fig.colorbar(points, cax=cax, orientation='horizontal', label='Energy', ticks=[0, .5, 1])
    if not dataset.startswith('WB'):
        handles = _key(d, dataset, main)
        fig.legend(handles=handles, frameon=False, loc='lower center',
                   ncol=3 if dataset == 'CRC' else len(handles), fontsize=10)
    fig.suptitle(label, y=.98, fontsize=15)
    return fig


def main_partition(dataset):
    return partition(dataset, EXAMPLES[dataset], main=True)


def umap_page(page):
    d = load('MTG_umaps')
    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    fig.subplots_adjust(left=.17, right=.98, top=.95, bottom=.15, hspace=.14, wspace=.12)
    for j, field in enumerate(['cell_type', 'batch', 'niche']):
        axes[0, j].set_title(['Cell type', 'Batch', 'Cortical layer'][j])
        palette = d[field + '_colors']
        point_colors = to_rgba_array(palette)[d[field]]
        for i in range(4):
            idx = page * 4 + i
            name = METHODS[idx]
            key = name.replace('+', '_')
            role = 'context' if j == 2 and key + '__context' in d else 'intrinsic'
            xy = d[key + '__' + role]
            ax = axes[i, j]
            _scatter(ax, xy, point_colors, 1.6, invert=False)
            if j == 0:
                ax.text(-.05, .5, ascii_lowercase[idx] + '   ' + name.replace('+', '+\n'),
                        ha='right', va='center', transform=ax.transAxes)
        entries = [Patch(color=c, label=k) for c, k in zip(palette, d[field + '_names'])]
        axes[-1, j].legend(handles=entries, loc='upper center', bbox_to_anchor=(.5, -.08),
                           ncol=1 if field == 'batch' else 2, frameon=False, fontsize=9)
    return fig
