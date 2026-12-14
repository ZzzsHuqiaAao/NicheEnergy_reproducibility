from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

DATA = Path(__file__).parent / 'source_data' / 'spatial' / 'MTG_main_umaps.npz'
CELL_COLORS = {'EXC': '#4C78A8', 'INC': '#F58518', 'lASC': '#54A24B',
               'lMGC': '#E45756', 'lOGC': '#7654A2', 'lOPC': '#8C564B',
               'oENDO': '#E377C2', 'oMURAL': '#7F7F7F'}


def load_data(path=DATA):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _legend(ax, palette, title, **kwargs):
    handles = [Line2D([], [], marker='s', linestyle='', color=c, markersize=6, label=k)
               for k, c in palette.items()]
    ax.legend(handles=handles, title=title, frameon=False, **kwargs)


def plot_umap(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    layers = dict(zip(data['layer_names'], data['layer_colors']))
    for ax, xy, labels, palette, title, key, order_seed in [
        (axes[0], data['z_umap'], data['cell_type'], CELL_COLORS, 'Intrinsic state z', 'Cell type', 100),
        (axes[1], data['s_umap'], data['layer'], layers, 'Niche state s', 'Layers', 102),
    ]:
        order = np.random.default_rng(order_seed).permutation(len(xy))
        colors = np.array([palette.get(label, '#B8BEC6') for label in labels])
        ax.scatter(xy[order, 0], xy[order, 1], c=colors[order], s=2.1,
                   linewidths=0, alpha=.88, rasterized=True)
        ax.set(title=title, xlabel='UMAP1', ylabel='UMAP2', xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color('#B8B8B8')
        legend = {k.replace('N', 'L') if key == 'Layers' else k: c for k, c in palette.items()}
        _legend(ax, legend, key, loc='center left', bbox_to_anchor=(1.01, .5), fontsize=9)
    fig.subplots_adjust(left=.06, right=.88, bottom=.14, top=.88, wspace=.7)
    return fig
