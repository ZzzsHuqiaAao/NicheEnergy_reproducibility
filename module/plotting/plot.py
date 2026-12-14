"""Figure 2: benchmark means and standard errors across valid technical runs."""
from __future__ import annotations

import argparse
from pathlib import Path

from model.benchmarking.common import SOURCE_DATA
from .summarize import finite, summarize, validate


def plot_benchmark(source=SOURCE_DATA, dataset=None):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    validate(source)
    rows, _, reference = summarize(source)
    plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'font.family': 'DejaVu Sans', 'font.size': 9})
    datasets = [dataset] if dataset else ['MTG', 'STG', 'WB', 'CosMx', 'CRC']
    names = {'MTG': 'MTG', 'STG': 'STG', 'WB': 'Whole brain',
             'CosMx': 'CosMx lymph node', 'CRC': 'CRC CODEX'}
    labels = {'Batch': 'Batch', 'CT': 'Cell type', 'Niche': 'Niche', 'Total': 'Total'}
    methods = ['Harmony', 'scVI', 'NSF', 'GraphST', 'GraphST+Harmony',
               'STAGATE', 'STAGATE+Harmony', 'CellCharter', 'SpiceMix',
               'DECIPHER', 'SIMVI', 'STARLING', 'NicheEnergy']
    if {row['method'] for row in rows} != set(methods):
        raise ValueError('Benchmark methods differ from the Figure 2 roster.')
    colours = {row['method']: row['color'] for row in reference}
    if dataset:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        axes = [ax]
    else:
        fig, grid = plt.subplots(2, 3, figsize=(13, 8))
        axes = grid.ravel()
    for panel, ds in enumerate(datasets):
        ax = axes[panel]
        subset = [row for row in rows if row['dataset'] == ds]
        available = {row['method'] for row in subset}
        order = [m for m in methods if m in available]
        metrics = ['CT', 'Niche', 'Total'] if ds == 'CosMx' else ['Batch', 'CT', 'Niche', 'Total']
        width = .80 / len(order)
        keyed = {(row['method'], row['axis']): row for row in subset}
        for j, metric in enumerate(metrics):
            for i, method in enumerate(order):
                row = keyed[method, metric]
                x = j - .4 + (i + .5) * width
                if finite(row['mean']):
                    error = float(row['sem']) if metric != 'Total' and finite(row['sem']) else None
                    ax.bar(x, float(row['mean']), width=width * .92, yerr=error,
                           color=colours[method], linewidth=0,
                           error_kw={'elinewidth': .45, 'capsize': .8, 'capthick': .45})
                else:
                    ax.text(x, .012, 'N/A', rotation=90, ha='center', va='bottom', fontsize=5)
        ax.axvline(len(metrics) - 1.5, color='#bdbdbd', linestyle=':', linewidth=.7)
        ax.set(xticks=np.arange(len(metrics)), xticklabels=[labels[m] for m in metrics],
               ylim=(0, 1.07), yticks=[0, .5, 1], ylabel='Score', xlim=(-.55, len(metrics) - .45))
        ax.spines[['top', 'right']].set_visible(False)
        ax.text(.5, 1.035, names[ds], ha='center', transform=ax.transAxes, fontsize=11)
        if not dataset:
            ax.text(-.14, 1.10, chr(ord('a') + panel), transform=ax.transAxes,
                    fontsize=14, fontweight='bold')
    handles = [Patch(color=colours[m], label='STARLING (spatial proteomics)' if m == 'STARLING' else m)
               for m in methods if any(r['method'] == m and r['dataset'] in datasets for r in rows)]
    if dataset:
        axes[0].legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1),
                       frameon=False, fontsize=8)
        fig.tight_layout()
    else:
        axes[-1].axis('off')
        axes[-1].legend(handles=handles, loc='center left', frameon=False, fontsize=10)
        fig.subplots_adjust(left=.06, right=.99, bottom=.07, top=.94, wspace=.32, hspace=.40)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE_DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=['MTG', 'STG', 'WB', 'CosMx', 'CRC'])
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plot_benchmark(args.source, args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ['pdf', 'svg', 'png']:
        fig.savefig(args.output.with_suffix('.' + suffix), dpi=120, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
