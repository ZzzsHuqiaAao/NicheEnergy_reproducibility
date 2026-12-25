from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SOURCE = Path(__file__).parent / 'source_data' / 'xenium'
TUMOR_COLORS = ['#009E73', '#E69F00', '#0072B2']
TOP_FRACTION = 0.20
LESIONS = ['Rep_1_L058', 'Rep_1_L038']


def load_spatial():
    with np.load(SOURCE / 'main_figure_spatial.npz', allow_pickle=False) as values:
        data = dict(values)
    check_tumor_partition(data)
    return data


def check_tumor_partition(data):
    classes, counts = np.unique(data['niche'], return_counts=True)
    if len(data['niche']) != len(data['tumor_xy']) or not np.array_equal(classes, np.arange(3)) or (counts < 50).any():
        raise ValueError('Invalid malignant-cell niche partition')


def _frame(ax, xy, invert=True):
    lo, hi = np.min(xy, axis=0), np.max(xy, axis=0)
    center = (lo + hi) / 2
    width, height = (hi - lo) * 1.04
    ax.set_xlim(center[0] - width / 2, center[0] + width / 2)
    ax.set_ylim(center[1] + height / 2, center[1] - height / 2)
    if not invert:
        ax.invert_yaxis()
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')


def _legend(ax, labels, colors, columns=3):
    handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                      label=label) for label, color in zip(labels, colors)]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.02),
              ncol=columns, frameon=False, fontsize=9, handlelength=.6,
              columnspacing=1.2)


def plot_cell_types(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = np.array(plt.get_cmap('tab20').colors[:len(data['cell_type_names'])])
    for replicate, ax in enumerate(axes, 1):
        use = data['replicate'] == replicate
        xy = data['cell_xy'][use]
        labels = data['cell_type'][use]
        order = np.random.default_rng(23).permutation(len(xy))
        ax.scatter(*xy[order].T, c=colors[labels[order]], s=.75, linewidths=0)
        _frame(ax, xy)
        ax.set_title(f'Section {replicate}')
    names = {'B_cells': 'B cells', 'CD4+T': 'CD4 T', 'CD8+T': 'CD8 T', 'MØ': 'Macrophage'}
    handles = [Line2D([], [], marker='o', linestyle='', color=c, markersize=5,
                      label=names.get(str(label), str(label)))
               for label, c in zip(data['cell_type_names'], colors)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .01),
               ncol=6, frameon=False, fontsize=9, handlelength=.7)
    fig.subplots_adjust(bottom=.2, top=.9, wspace=.08)
    return fig


def plot_tumor_niches(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    xy = data['tumor_xy']
    colors = np.array(TUMOR_COLORS)
    order = np.random.default_rng(23).permutation(len(xy))
    for ax, key, title, labels in zip(
            axes, ['annotated_tumor', 'niche'],
            ['Annotated tumor populations', 'NicheEnergy'],
            [['DCIS 1', 'DCIS 2', 'Invasive'], ['Niche 1', 'Niche 2', 'Niche 3']]):
        ax.scatter(*xy[order].T, c=colors[data[key][order]], s=1.7, linewidths=0)
        _frame(ax, data['boundary_xy'])
        ax.set_title(title)
        _legend(ax, labels, colors)
    fig.subplots_adjust(bottom=.17, top=.9, wspace=.08)
    return fig


def plot_interfaces(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    xy = data['boundary_xy']
    for ax, key, title in zip(axes, ['reference_interface', 'predicted_interface'],
                              ['Annotated interface', 'NicheEnergy interface']):
        selected = data[key]
        ax.scatter(*xy.T, c='#E4E8EC', s=.6, linewidths=0)
        ax.scatter(*xy[selected].T, c='#B2182B', s=1.8, linewidths=0)
        _frame(ax, xy)
        ax.set_title(title)
    fig.subplots_adjust(left=.02, right=.98, bottom=.04, top=.9, wspace=.08)
    return fig


def plot_interface_metrics(metrics):
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.5))
    names = metrics.display_label.to_list()
    specs = [('tumour_f1', 'Tumor F1 ↑', 1.02, 3),
             ('tumour_iou', 'Tumor IoU ↑', 1.02, 3),
             ('interface_f1_20um', 'Tumor-side interface\nF1 ↑', 1.02, 3),
             ('assd_um', 'ASSD (µm) ↓', 16.5, 1),
             ('hd95_um', 'HD95 (µm) ↓', 76, 1)]
    for index, (ax, (key, title, limit, digits)) in enumerate(zip(axes, specs)):
        values = metrics[key].to_numpy()
        ax.barh(range(len(metrics)), values, color=metrics.colour.to_list(), height=.65)
        ax.set(ylim=(5.5, -.5), xlim=(0, limit), title=title)
        ax.set_yticks(range(len(metrics)), names if index == 0 else [])
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color='#E0E5E9', linewidth=.6)
        ax.set_axisbelow(True)
        for row, value in enumerate(values):
            ax.text(limit * 1.035, row, f'{value:.{digits}f}' if np.isfinite(value) else 'N/A', va='center', fontsize=9,
                    clip_on=False)
    fig.subplots_adjust(left=.095, right=.96, bottom=.14, top=.82, wspace=.75)
    return fig


def plot_energy(data, *, label='Energy percentile'):
    fig, ax = plt.subplots(figsize=(8, 5.3))
    xy = data['energy_xy']
    scatter = ax.scatter(*xy.T, c=data['energy_percentile'], s=1.3, linewidths=0,
                         cmap='magma', vmin=0, vmax=1)
    _frame(ax, data['boundary_xy'])
    ax.set_title('Dirichlet energy')
    colorbar = fig.colorbar(scatter, ax=ax, orientation='horizontal', shrink=.5, pad=.02,
                           fraction=.04, ticks=[0, .5, 1])
    colorbar.set_label(label)
    fig.subplots_adjust(left=.02, right=.98, top=.92, bottom=.13)
    return fig


def plot_regional_energy(summary):
    fig, ax = plt.subplots(figsize=(4.6, 4.5))
    values = summary.median_energy_percentile.to_numpy()
    low = summary.bootstrap_ci_low.to_numpy()
    high = summary.bootstrap_ci_high.to_numpy()
    ax.bar([0, 1], values, color=['#197F83', '#DEAC56'], width=.6)
    ax.errorbar([0, 1], values, yerr=[values-low, high-values], fmt='none',
                color='#30363B', capsize=4, linewidth=1.2)
    ax.set(ylim=(0, 1), ylabel='Energy percentile', title='Invasive tumor cells')
    ax.set_xticks([0, 1], ['Interface\n(0–20 µm)', 'Core\n(50–100 µm)'])
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E0E5E9', linewidth=.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def plot_topology_cells(cells):
    size = cells.groupby('lesion_id')['row'].transform('size')
    selected = cells.energy_rank_desc <= np.ceil(TOP_FRACTION * size)
    np.testing.assert_array_equal(selected, cells.selected_top20)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, lesion in zip(axes, LESIONS):
        part = cells[cells.lesion_id.eq(lesion)]
        chosen = part.loc[selected.loc[part.index]]
        ax.scatter(part.x_norm, part.y_norm, c='#DAE1E8', s=13, linewidths=0)
        scatter = ax.scatter(chosen.x_norm, chosen.y_norm, c=chosen.ensemble_energy_percentile,
                             s=32, cmap='magma', vmin=0, vmax=1, edgecolors='white',
                             linewidths=.3)
        xy = part[['x_norm', 'y_norm']].to_numpy()
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        center = (lo+hi)/2
        side = max(hi-lo)*1.15
        ax.set(xlim=(center[0]-side/2, center[0]+side/2),
               ylim=(center[1]-side/2, center[1]+side/2), aspect='equal',
               title=part.lesion_class.iloc[0])
        ax.axis('off')
        bx, by = center[0]-side*.42, center[1]-side*.435
        ax.plot([bx, bx+.5], [by, by], color='#19324D', linewidth=1.5)
        ax.text(bx+.25, by+side*.025, '0.5 $r_{eq}$', ha='center', va='bottom')
    fig.suptitle('Top 20% energy cells', y=.98)
    fig.subplots_adjust(top=.88, bottom=.15, left=.03, right=.87, wspace=.12)
    cax = fig.add_axes([.9, .23, .02, .5])
    cb = fig.colorbar(scatter, cax=cax, ticks=[0, .5, 1])
    cb.set_label('Energy percentile')
    return fig


def plot_persistence(intervals):
    np.testing.assert_allclose(intervals.top_fraction, TOP_FRACTION)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4))
    for ax, lesion, label, color in zip(axes, LESIONS, ['DCIS', 'Invasive'],
                                       ['#D59126', '#A83E62']):
        part = intervals[intervals.lesion_id.eq(lesion) & np.isfinite(intervals.death_norm)]
        h0, h1 = part[part.dimension.eq(0)], part[part.dimension.eq(1)]
        ax.plot([0, .56], [0, .56], color='#8494A6', linewidth=.8)
        ax.scatter(h0.birth_norm, h0.death_norm, marker='^', c='#A7B5C3', s=24,
                   alpha=.65, edgecolors='none')
        ax.scatter(h1.birth_norm, h1.death_norm, c=color, s=30, alpha=.4,
                   edgecolors='white', linewidths=.25)
        longest = h1.loc[h1.persistence_norm.idxmax()]
        b, d = longest.birth_norm, longest.death_norm
        ax.plot([b, b], [b, d], color=color, linewidth=1.5)
        ax.scatter([b], [d], c=color, s=65, edgecolors='white', linewidths=.5)
        ax.scatter([b], [b], c=color, marker='x', s=40, linewidths=1.1)
        ax.text(.035, .97, f'max H1 = {d-b:.3f}', transform=ax.transAxes, va='top')
        ax.set(xlim=(-.008, .56), ylim=(-.008, .56), aspect='equal',
               xlabel='Birth / $r_{eq}$', ylabel='Death / $r_{eq}$', title=label,
               xticks=[0, .2, .4], yticks=[0, .2, .4])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='#E6EBF0', linewidth=.6)
        ax.set_axisbelow(True)
    fig.suptitle('Top 20% energy cells', y=.99)
    fig.tight_layout(rect=[0, 0, 1, .94])
    return fig


def check_partitions(section1, section2):
    table = pd.read_csv(SOURCE / "tumor_scores.csv")
    with np.load(SOURCE / "tumor_assignments.npz") as assignments:
        for i, data in enumerate([section1, section2], 1):
            section = f"Rep_{i}"
            part = table[table.section == section]
            np.testing.assert_array_equal(np.sort(part.seed), np.arange(5))
            for row in part.itertuples():
                labels = assignments[f"{section}__seed{row.seed}"]
                y = data["annotated_tumor"]
                ari = adjusted_rand_score(y, labels)
                nmi = normalized_mutual_info_score(y, labels)
                np.testing.assert_allclose([ari, nmi], [row.k3_ari, row.k3_nmi], atol=1e-10)
    return table


def regional_summary():
    regions = pd.read_csv(SOURCE / "interface_core_paired_regions.csv")
    paired = regions.query("replicate == 'Rep_2'").pivot(
        index="spatial_block_500um", columns="region_group", values="block_median_energy_percentile")
    result = pd.read_csv(SOURCE / "main_energy_region_summary.csv")
    paired = paired[result.region_group]
    if paired.isna().any().any() or not result.n_paired_spatial_regions.eq(len(paired)).all():
        raise ValueError("Incomplete regional pairs")
    diff = paired.iloc[:, 0] - paired.iloc[:, 1]
    np.testing.assert_allclose(result.median_energy_percentile, paired.median())
    np.testing.assert_allclose(result.median_paired_interface_minus_core, diff.median())
    result["positive_pairs"] = (diff > 0).sum()
    result["two_sided_sign_p"] = binomtest((diff > 0).sum(), (diff != 0).sum()).pvalue
    return result


def umaps():
    with np.load(SOURCE / "section_umap.npz") as source:
        d = dict(source)
    if not np.array_equal(d["obs_name"][d["section"] == 1], d["section1_obs_name"]):
        raise ValueError("Section 1 cell order mismatch")

    types = dict(zip(sorted(set(d["cell_type"])), plt.get_cmap("tab20").colors))
    sections = {1: "#4477AA", 2: "#EE6677"}
    tumor = {"DCIS 1": "#009E73", "DCIS 2": "#E69F00",
             "Invasive carcinoma": "#0072B2", "Other cells": "#d3d3d3"}
    names = {1: "Section 1", 2: "Section 2", "B_cells": "B cells", "CD4+T": "CD4 T",
             "CD8+T": "CD8 T", "MØ": "Macrophage", "Invasive carcinoma": "Invasive"}
    panels = [("z", "cell_type", types, "Cell type", 2),
              ("z", "section", sections, "Section (batch)", 1),
              ("section1_s", "section1_tumour_class", tumor, "Tumor subtype", 1)]
    fig = plt.figure(figsize=(180 / 25.4, 98 / 25.4))
    for left, right, title in [(2, 118, "Intrinsic representation ($z$)"),
                               (122, 178, "Niche representation ($s$)")]:
        fig.text((left + right) / 360, 93 / 98, title, ha="center", va="center", fontsize=8.5)
        fig.add_artist(Line2D([left / 180, right / 180], [89 / 98] * 2,
                              transform=fig.transFigure, linewidth=.6, color="#77818B"))
    order = np.random.default_rng(20261101).permutation(len(d["z"]))
    for i, (state, key, colors, title, columns) in enumerate(panels):
        left = 2 + 60 * i
        center = (left + 28) / 180
        ax = fig.add_axes([left / 180, 25 / 98, 56 / 180, 56 / 98])
        xy, labels = d[state], d[key]
        if set(labels) != set(colors) or xy.shape != (len(labels), 2):
            raise ValueError(f"Invalid {key} annotations or coordinates")
        rows = order
        if state == "section1_s":
            rows = np.random.default_rng(20261101).permutation(len(labels))
            rows = rows[np.argsort(labels[rows] != "Other cells", kind="stable")]
        codes = pd.Categorical(labels, categories=list(colors)).codes
        rgb = np.array([to_rgb(c) for c in colors.values()])
        ax.scatter(*xy[rows].T, c=rgb[codes[rows]], s=.11 if state == "z" else .15,
                   linewidths=0, alpha=.82, rasterized=True)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        x, y = (lo + hi) / 2
        r = .525 * (hi - lo).max()
        ax.set(xlim=(x - r, x + r), ylim=(y - r, y + r), aspect="equal")
        ax.set_axis_off()
        fig.text(left / 180, 85 / 98, "abc"[i], fontsize=10, weight="bold", va="center")
        fig.text(center, 85 / 98, title, fontsize=8.5, ha="center", va="center")
        handles = [Line2D([], [], marker="o", color=c, markersize=4, markeredgewidth=0,
                          linestyle="", label=names.get(k, k)) for k, c in colors.items()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(center, 24 / 98),
                   borderaxespad=0, borderpad=0, frameon=False, ncol=columns, fontsize=7.5,
                   handletextpad=.45, handlelength=.8, columnspacing=1.1, labelspacing=.42)
    return fig


def scale_bar(fig, n):
    for ax in fig.axes[:n]:
        left, right = ax.get_xlim()
        bottom, top = ax.get_ylim()
        x0 = left + (right - left) * .03
        y0 = bottom - (top - bottom) * .035
        ax.plot([x0, x0 + 500], [y0, y0], color="black", lw=1.5, clip_on=False)
        ax.text(x0 + 250, y0 - (top - bottom)*.015, "500 µm", ha="center", va="top", fontsize=8)
    return fig


def interface_metrics(section):
    name = "section1_plot_metrics.csv" if section == 1 else "main_interface_metrics.csv"
    table = pd.read_csv(SOURCE / name).sort_values("method_order")
    np.testing.assert_allclose(table.tumour_f1, 2*table.tp/(2*table.tp + table.fp + table.fn))
    np.testing.assert_allclose(table.tumour_iou, table.tp/(table.tp + table.fp + table.fn))
    return table
