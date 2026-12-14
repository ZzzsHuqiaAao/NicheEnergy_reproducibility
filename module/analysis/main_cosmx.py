from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / 'source_data' / 'cosmx'
NICHES = ['N00', 'N01', 'N02', 'N03']
COLORS = ['#2ca02c', '#d62728', '#1f77b4', '#9467bd']
BACKGROUND = '#E5E9ED'


def load_data(directory=DATA):
    with np.load(Path(directory) / 'main_figure5.npz', allow_pickle=False) as data:
        return {'molecular': dict(data)}


def _clean(ax, xy):
    ax.set_xlim(xy[:, 0].min() - max(np.ptp(xy[:, 0]) * .012, 1), xy[:, 0].max() + max(np.ptp(xy[:, 0]) * .012, 1))
    ax.set_ylim(xy[:, 1].max() + max(np.ptp(xy[:, 1]) * .012, 1), xy[:, 1].min() - max(np.ptp(xy[:, 1]) * .012, 1))
    ax.set_aspect('equal'); ax.axis('off')


def plot_markers(data):
    d = data['molecular']; xy = d['xy']
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.0))
    for j, gene in enumerate(['IFIT2', 'CCL21', 'MS4A1', 'IGHG1/2']):
        inside = d['niche'] == NICHES[j]
        expr = d['expression'][:, list(d['genes']).index(gene)]
        for ax in axes[:, j]:
            ax.scatter(*xy.T, c=BACKGROUND, s=1.5, linewidths=0, alpha=.78, rasterized=True)
            _clean(ax, xy)
        axes[0, j].scatter(*xy[inside].T, c=COLORS[j], s=2.4, linewidths=0, rasterized=True)
        axes[0, j].set_title(f'Niche {j+1}')
        order = np.argsort(expr, kind='stable'); order = order[expr[order] > 0]
        axes[1, j].scatter(*xy[order].T, c=expr[order], cmap='magma', vmin=0,
                           vmax=np.quantile(expr[order], .99), s=2.1, linewidths=0, rasterized=True)
        axes[1, j].set_title(gene, fontstyle='italic')
        axes[1, j].text(.5, -.13, f'{100*np.mean(expr[inside]>0):.0f}% vs {100*np.mean(expr[~inside]>0):.0f}% detected', ha='center', transform=axes[1, j].transAxes)
    fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.15, hspace=.35, wspace=.12)
    cax = fig.add_axes([.42, .035, .20, .025])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap='magma'), cax=cax, orientation='horizontal', ticks=[0, 1])
    bar.ax.set_xticklabels(['low', 'high']); bar.ax.set_title('Measured expression', fontsize=9)
    zero = fig.add_axes([.38, .035, .025, .025]); zero.set_facecolor(BACKGROUND)
    zero.set(xticks=[], yticks=[]); zero.spines[:].set_visible(False)
    zero.text(.5, -.6, '0', ha='center', va='top', transform=zero.transAxes, fontsize=9)
    return fig


def plot_composition(data):
    d = data['molecular']
    counts = pd.crosstab(d['niche'], d['cell_type'])
    fractions = counts.div(counts.sum(axis=1), axis=0).loc[NICHES]
    keep = fractions.mean(axis=0).sort_values(ascending=False, kind='stable').head(8).index
    comp = fractions[keep].copy(); comp['Other'] = 1 - comp.sum(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.8)); bottom = np.zeros(4)
    colors = [plt.get_cmap('tab20')(j) for j in range(8)] + ['#C8CDD2']
    for name, color in zip(comp.columns, colors):
        ax.bar(np.arange(4), comp[name], bottom=bottom, color=color, width=.78, label=name)
        bottom += comp[name].to_numpy()
    ax.set(xticks=range(4), xticklabels=[f'Niche {j+1}' for j in range(4)], ylabel='Cell fraction', ylim=(0, 1))
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    fig.tight_layout(); return fig


def plot_marker_profiles(data):
    d = data['molecular']; expression = d['expression'].astype(float)
    means = np.array([expression[d['niche'] == n].mean(axis=0) for n in NICHES])
    fractions = np.array([(expression[d['niche'] == n] > 0).mean(axis=0) for n in NICHES])
    z = (means - means.mean(axis=0)) / np.maximum(means.std(axis=0), 1e-8)
    fig, ax = plt.subplots(figsize=(6.1, 7.1))
    for j, gene in enumerate(d['genes']):
        ax.scatter(np.arange(4), np.repeat(j, 4), c=z[:, j], s=16 + 130 * fractions[:, j], cmap='RdBu_r', vmin=-2, vmax=2, edgecolors='none')
    ax.set(xticks=range(4), xticklabels=[f'Niche {j+1}' for j in range(4)], yticks=range(len(d['genes'])), yticklabels=d['genes'], ylim=(len(d['genes'])-.5, -.5), xlim=(-.5, 3.5))
    ax.grid(axis='y', color='#DDE3E9', linewidth=.4); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-2, 2), cmap='RdBu_r'), ax=ax, fraction=.04, pad=.05, label='Relative mean', ticks=[-2, 0, 2])
    handles = [ax.scatter([], [], s=16+130*v, color='#999999', label=f'{int(100*v)}%') for v in [0, .5, 1]]
    ax.legend(handles=handles, title='Detected cells', frameon=False, bbox_to_anchor=(1.15, -.07), ncol=3, fontsize=9)
    fig.tight_layout(); return fig


def plot_ifit2(data):
    d = data['molecular']; positive = d['expression'][:, list(d['genes']).index('IFIT2')] > 0
    inside, outside = [], []
    for identity in d['receivers']:
        same = d['cell_type'] == identity
        inside.append(100 * np.mean(positive[same & (d['niche'] == 'N00')]))
        outside.append(100 * np.mean(positive[same & (d['niche'] != 'N00')]))
    y = np.arange(len(inside)); fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(y-.17, inside, height=.30, color='#2878B5', label='Niche 1')
    ax.barh(y+.17, outside, height=.30, color='#B8BEC6', label='Other niches')
    ax.set(yticks=y, yticklabels=d['receivers'], xlim=(0, 100), xlabel=r'$\it{IFIT2}^{+}$ cells (%)')
    ax.invert_yaxis(); ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', color='#DDE3E9', linewidth=.4); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower right'); fig.tight_layout(); return fig
