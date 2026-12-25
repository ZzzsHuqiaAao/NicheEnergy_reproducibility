from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

DATA = Path(__file__).parent / 'source_data' / 'wholebrain' / 'main_figure5.npz'
BACKGROUND = '#E5E9ED'
EXPRESSION_CMAP = LinearSegmentedColormap.from_list('measured_expression', ['#ECEFF2', '#FFD0BD', '#FF8466', '#DF3740', '#8E001C'])


def load_data(path=DATA):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _map(ax, xy):
    ax.scatter(*xy.T, c=BACKGROUND, s=.75, linewidths=0, alpha=.78, rasterized=True)
    ax.set_xlim(xy[:, 0].min()-max(np.ptp(xy[:, 0])*.012, 1), xy[:, 0].max()+max(np.ptp(xy[:, 0])*.012, 1))
    ax.set_ylim(xy[:, 1].max()+max(np.ptp(xy[:, 1])*.012, 1), xy[:, 1].min()-max(np.ptp(xy[:, 1])*.012, 1))
    ax.set_aspect('equal'); ax.axis('off')


def plot_markers(data):
    xy = data['xy']; fig, axes = plt.subplots(2, 3, figsize=(9, 7.3))
    for j, (niche, gene, color) in enumerate([('N10', 'Cldn11', '#B88A70'), ('N04', 'C1ql2', '#F235AF'), ('N27', 'Rorb', '#547EB6')]):
        inside = data['niche'] == niche
        expr = data['expression'][:, list(data['genes']).index(gene)]
        for ax in axes[:, j]: _map(ax, xy)
        axes[0, j].scatter(*xy[inside].T, c=color, s=1.8, linewidths=0, rasterized=True)
        axes[0, j].set_title(f'Niche {int(niche[1:])}')
        pos = np.argsort(expr, kind='stable'); pos = pos[expr[pos] > 0]
        axes[1, j].scatter(*xy[pos].T, c=expr[pos], s=1.5, cmap=EXPRESSION_CMAP, vmin=0, vmax=np.quantile(expr[pos], .98), linewidths=0, rasterized=True)
        axes[1, j].set_title(gene, fontstyle='italic')
        axes[1, j].text(.5, -.05, f'{100*np.mean(expr[inside]>0):.0f}% vs {100*np.mean(expr[~inside]>0):.0f}% detected', ha='center', transform=axes[1, j].transAxes)
    fig.subplots_adjust(left=.02, right=.88, bottom=.07, top=.95, wspace=.1, hspace=.13)
    cax = fig.add_axes([.91, .17, .018, .25])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=EXPRESSION_CMAP), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(['0', 'high']); cb.set_label('Measured expression')
    return fig


def plot_thbs4(data):
    xy = data['xy']; same = data['subclass'] == 'Astro-TE NN'
    inside = same & (data['niche'] == 'N26'); outside = same & (data['niche'] != 'N26')
    expr = data['expression'][:, list(data['genes']).index('Thbs4')]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={'width_ratios': [1, 1, 1.1]})
    for ax in axes[:2]: _map(ax, xy)
    axes[0].scatter(*xy[same].T, c='#B7BEC8', s=1.2, linewidths=0, rasterized=True)
    axes[0].scatter(*xy[inside].T, c='#7A49A5', s=2.2, linewidths=0, rasterized=True)
    axes[0].set_title('Niche 26')
    pos = np.flatnonzero(same); pos = pos[np.argsort(expr[pos], kind='stable')]; pos = pos[expr[pos] > 0]
    axes[1].scatter(*xy[pos].T, c=expr[pos], s=2, cmap=EXPRESSION_CMAP, vmin=0, vmax=np.quantile(expr[pos], .98), linewidths=0, rasterized=True)
    axes[1].set_title('Thbs4', fontstyle='italic')
    values = [100*np.mean(expr[inside]>0), 100*np.mean(expr[outside]>0)]
    bars = axes[2].bar([0, 1], values, color=['#7A49A5', '#B8BEC6'], width=.62)
    axes[2].set(ylim=(0, 100), ylabel=r'$\it{Thbs4}^{+}$ cells (%)', xticks=[0, 1], xticklabels=['Niche 26', 'Other niches'])
    axes[2].spines[['top', 'right']].set_visible(False)
    for bar, value in zip(bars, values):
        axes[2].text(bar.get_x()+bar.get_width()/2, value+3, f'{value:.1f}%', ha='center')
    # Keep the panel positions independent of mathtext's extra line padding.
    title = fig.suptitle(r'$\it{Thbs4}$ in telencephalic astrocytes', y=.98, parse_math=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    title.set_parse_math(True)
    return fig
