"""Plots for Figure 6 and Supplementary Figure S26."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .crc_statistics import CATS, PRIMARY, PROTEINS, analyze, read


PURPLE = '#822D91'
GRAY = '#8997A2'
GROUP_COLORS = ['#8FB8D2', '#EABD8B']


def _clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)


def _spatial(fig, slot, data):
    cells = read("a_spatial_cells.csv.gz")
    colors = read("a_cell_type_palette.csv").drop_duplicates("display_group").set_index("display_group").colour
    colors = colors.reindex(["B / plasma", "T / NK", "Granulocytes", "Macrophages",
                             "Tumor", "Smooth muscle / stroma", "Other"])
    palette = read("a_cellular_neighborhood_palette.csv").set_index("reference_label").colour_hex
    panels = [("Cell type", "display_group", colors), ("Cellular neighborhood", "reference_niche", palette)]
    grid = slot.subgridspec(2, 3, width_ratios=[1, 1, 1.95], hspace=.08, wspace=.12)
    for i, (group, core) in enumerate(data["cores"].items()):
        rows = cells[cells.core.eq(core)]
        assert len(rows) and rows.group.eq(group).all()
        for j, (title, field, color) in enumerate(panels):
            ax = fig.add_subplot(grid[i, j])
            ax.scatter(rows.x_um, rows.y_um, c=rows[field].map(color), s=2.6, lw=0, rasterized=True)
            ax.set(xlim=(0, 1920 * .377442), ylim=(1440 * .377442, 0),
                   aspect="equal", xticks=[], yticks=[], frame_on=False)
            if not i:
                ax.set_title(title, fontsize=10)
            if not j:
                ax.set_ylabel(group, labelpad=8)
    for row, (title, field, color) in enumerate(panels):
        ax = fig.add_subplot(grid[row, 2])
        ax.axis("off")
        handles = [Line2D([], [], ls="", marker="o", color=c, ms=5, label=name) for name, c in color.items()]
        legend = ax.legend(handles=handles, loc="upper left", ncol=2, frameon=False,
                           title=title, columnspacing=1, handlelength=.6, handletextpad=.5)
        legend.set_alignment("left")
        legend.get_title().set_weight("bold")


def _roc(fig, slot, data):
    ax = fig.add_subplot(slot)
    ax.plot([0, 1], [0, 1], lw=.8, ls="--", color="#AAAAAA")
    for method, color in (("NicheEnergy", PURPLE), ("TrimNN", "#DE6703"), ("Functional CN", "#009F76")):
        x, y = data["curves"][method]
        mean = method == "NicheEnergy"
        area = data["metrics"].query("method == @method").AUROC.mean()
        label = f"{method}{' mean' if mean else ''} ({area:.3f})"
        ax.plot(x, y, ls="--" if mean else "-", color=color, lw=2 if mean else 1.4, label=label)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xticks=[0, .5, 1], yticks=[0, .5, 1],
           xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right", fontsize=8, frameon=False, handletextpad=.35, handlelength=1.5)
    _clean(ax)


def _violin(ax, position, values, color, interval=None):
    violin = ax.violinplot(values, positions=[position], widths=.68, showextrema=False)
    violin["bodies"][0].set(facecolor=color, edgecolor="#565656", alpha=.9, linewidth=.6)
    offsets = np.random.default_rng(20261010 + position).uniform(-.15, .15, len(values))
    ax.scatter(position + offsets, values, s=8, alpha=.52, lw=0, c="#272727", zorder=2)
    low, center, high = np.quantile(values, [.25, .5, .75]) if interval is None else interval
    ax.plot([position, position], [low, high], color="#111111", lw=1.1, zorder=3)
    ax.scatter(position, center, marker="o", c="white", edgecolor="black", s=16, lw=.9, zorder=4)


def _composition(fig, slot, data):
    grid = slot.subgridspec(1, 5, wspace=.62)
    order = ["B cells", "CD68+ macrophages", "CD11b+CD68+ macrophages", "adipocytes", "lymphatics"]
    tests = data["composition"]
    displayed = tests[(tests.top_percent == PRIMARY) & (tests.p < .05)]
    assert set(order) == set(displayed.label)
    for i, label in enumerate(order):
        ax = fig.add_subplot(grid[0, i])
        for group, color in enumerate(GROUP_COLORS):
            values = data["fractions"].loc[data["y"] == group, label] * 100
            _violin(ax, group, values, color)
        title = label.replace(" macrophages", "\nmacrophages")
        ax.set_title(title[0].upper() + title[1:], fontsize=8)
        upper = [10, 5, 5, 25, 1.5][i]
        assert data["fractions"][label].max() * 100 < upper
        ax.set(xticks=[0, 1], xticklabels=["CLR", "DII"], ylim=(-.04 * upper, upper))
        if i == 0:
            ax.set_ylabel("Fraction of selected cells (%)")
        ax.tick_params(axis="both", labelsize=8)
        _clean(ax)


def _umap(fig, slot, data):
    cells = data["umap"]
    mask = cells.state.eq("S1")
    ax = fig.add_subplot(slot)
    for keep, color in ((~mask, "#CDD3D8"), (mask, PURPLE)):
        ax.scatter(cells.loc[keep, "UMAP1"], cells.loc[keep, "UMAP2"], s=1.4,
                   color=color, lw=0, rasterized=True, alpha=.82)
    ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2", aspect="equal")
    ax.margins(.08)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=color, ms=5, label=label)
                       for label, color in (("S1", PURPLE), ("Other states", GRAY))],
              frameon=False, ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.03),
              handlelength=.6, columnspacing=.7, handletextpad=.3)
    _clean(ax)


def _abundance(fig, slot, data):
    ax = fig.add_subplot(slot)
    patients = data["abundance"]
    for i, row in data["abundance_summary"].iterrows():
        _violin(ax, i, patients.loc[patients.group.eq(row.group), "S1"] * 100, GROUP_COLORS[i],
                (row.ci_low, row["mean"], row.ci_high))
    ax.plot([0, 0, 1, 1], [94, 96, 96, 94], lw=.8, color="black")
    q = data["states"].loc["S1", "q"]
    ax.text(.5, 97, f"$q$ = {q:.4f}", ha="center", va="bottom")
    ax.set(xticks=[0, 1], xticklabels=["CLR", "DII"], xlim=(-.55, 1.55), ylim=(-2, 110),
           yticks=[0, 50, 100], ylabel="S1 fraction (%)")
    _clean(ax)


def _differences(fig, slot, values, q, labels, ylabel, limits):
    ax = fig.add_subplot(slot)
    ax.axhline(0, ls="--", color="#999999", lw=.7)
    assert values.shape[0] == 25 and values.min().min() > limits[0] and values.max().max() < limits[1]
    for i, col in enumerate(values):
        _violin(ax, i, values[col], "#B5A0C6")
        symbol = "***" if q[col] < .001 else "**" if q[col] < .01 else "*" if q[col] < .05 else "n.s."
        ax.text(i, .99, symbol, ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.set(xlim=(-.55, len(labels) - .45), ylim=limits, xticks=np.arange(len(labels)),
           xticklabels=labels, ylabel=ylabel, title="S1 − non-S1")
    plt.setp(ax.get_xticklabels(), rotation=36, ha="right", rotation_mode="anchor")
    _clean(ax)


def _neighbors(fig, slot, data):
    _differences(fig, slot, data["neighbors"][CATS], data["neighbor_tests"].set_index("feature").q_family,
                 ["B / plasma", "T / NK", "Granulocytes", "Macrophages", "Tumor", "Smooth muscle /\nstroma",
                  "Other"], "Neighbor fraction\ndifference", (-.9, .74))


def _proteins(fig, slot, data):
    _differences(fig, slot, data["proteins"][PROTEINS], data["protein_tests"].set_index("feature").q,
                 ["PD-L1", "Ki67", "EGFR", "β-catenin"], "Protein intensity\ndifference", (-3.15, 2.9))


PANELS = {"a": (_spatial, 10), "b": (_roc, 4.8), "c": (_composition, 8.6), "d": (_umap, 4),
          "e": (_abundance, 3.8), "f": (_neighbors, 7), "g": (_proteins, 4.5)}


def plot_panel(data, letter):
    plot, width = PANELS[letter]
    with plt.rc_context({"font.size": 9, "axes.linewidth": .65}):
        fig = plt.figure(figsize=(width, 4), layout="constrained")
        plot(fig, fig.add_gridspec(1, 1)[0], data)
    return fig


def figure6(data):
    with plt.rc_context({"font.size": 9, "axes.linewidth": .65}):
        fig = plt.figure(figsize=(11.8, 11))
        grid = fig.add_gridspec(3, 1, height_ratios=[1.42, 1, .85], hspace=.4,
                                left=.073, right=.982, bottom=.09, top=.965)
        middle = grid[1].subgridspec(1, 3, width_ratios=[1.12, 2.1, .85], wspace=.33)
        bottom = grid[2].subgridspec(1, 3, width_ratios=[1, 2.5, 1.26], wspace=.39)
        for (letter, (draw, _)), slot in zip(PANELS.items(), [grid[0], *middle, *bottom]):
            draw(fig, slot, data)
            bounds = slot.get_position(fig)
            fig.text(bounds.x0 - .06, bounds.y1 + .025, letter, weight="bold", fontsize=14)
    return fig


def figure_s26(data):
    states = data["states"]
    rows = np.arange(len(states))
    clr, dii = "#147D8B", "#D66B39"
    fig, axes = plt.subplots(1, 3, figsize=(12, 11), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.25, 1]})
    for letter, ax in zip("abc", axes):
        ax.set_title(letter, loc="left", fontsize=16, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", lw=.5, color="#E2E7EB")
        ax.set_axisbelow(True)
        ax.set_ylim(len(states) - .4, -.6)
    a, b, c = axes
    a.hlines(rows, states.mean0 * 100, states.mean1 * 100, color="#ACBACC", lw=.8)
    a.scatter(states.mean0 * 100, rows - .10, color=clr, s=32, label="CLR")
    a.scatter(states.mean1 * 100, rows + .10, color=dii, s=36, marker="^", label="DII")
    a.set(yticks=rows, yticklabels=[f"{name}  ({row.n_cells:,})" for name, row in states.iterrows()],
          xlabel="Mean tumor-state fraction (%)", ylabel="State (sampled cells)")
    a.legend(loc="lower right", frameon=False)
    b.axvline(0, ls="--", lw=.75, c=GRAY)
    for i, (_, row) in enumerate(states.iterrows()):
        significant = row.q < .05
        color = PURPLE if significant else GRAY
        b.hlines(i, -row.ci_high * 100, -row.ci_low * 100, color=color)
        b.scatter(-row.effect * 100, i, marker="D", s=27, edgecolors=color,
                  facecolors=color if significant else "white", zorder=3)
        if significant:
            b.text(-row.ci_low * 100 + .6, i, f"$q$ = {row.q:.4f}", color=color, va="center", fontsize=9)
            a.get_yticklabels()[i].set_color(color)
    b.set(xlabel="CLR − DII difference (pp)\n95% patient-bootstrap interval", xlim=(-15, 55))
    b.legend(handles=[Line2D([], [], color=color, mfc=fill, marker="D", ls="", label=label)
                      for color, fill, label in [(PURPLE, PURPLE, "BH q < 0.05"), (GRAY, "white", "BH q ≥ 0.05")]],
             loc="lower right", fontsize=9, frameon=False)
    c.barh(rows, states.n_CLR, height=.62, color=clr)
    c.barh(rows, states.n_DII, left=states.n_CLR, height=.62, color=dii)
    for i, n in enumerate(states.n_CLR + states.n_DII):
        c.text(n + .5, i, str(n), va="center", fontsize=9)
    c.set(xlabel="Patients with ≥ 1\nsampled tumor cell", xlim=(0, 39))
    return fig
