"""Patient-level plots for Figure 6 and Supplementary Figure 23."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .crc_statistics import CATS, PRIMARY, PROTEINS, analyze, read


PURPLE = "#822D91"
GRAY = "#84929C"
GROUP_COLORS = ["#8FB8D2", "#EABD8B"]
STYLE = {
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.family": "sans-serif", "font.size": 6.5, "axes.titlesize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .45,
    "xtick.major.width": .45, "ytick.major.width": .45,
    "xtick.major.size": 2, "ytick.major.size": 2,
}


class _Canvas:
    """Use the same coordinates in the full figure and notebook panel views.

    Bounds and positions are in millimetres, measured from the upper left.
    """
    def __init__(self, bounds, dpi):
        self.left, self.top, self.width, self.height = bounds
        self.fig = plt.figure(figsize=(self.width / 25.4, self.height / 25.4), dpi=dpi)

    def axes(self, x, y, w, h):
        return self.fig.add_axes([(x - self.left) / self.width,
                                  1 - (y + h - self.top) / self.height,
                                  w / self.width, h / self.height])

    def text(self, x, y, label, **kw):
        kw.setdefault("va", "top")
        self.fig.text((x - self.left) / self.width, 1 - (y - self.top) / self.height, label, **kw)


def _spatial(canvas, data):
    cells = read("a_spatial_cells.csv.gz")
    colors = read("a_cell_type_palette.csv").drop_duplicates("display_group").set_index("display_group").colour
    colors = colors.reindex(["B / plasma", "T / NK", "Granulocytes", "Macrophages",
                             "Tumor", "Smooth muscle / stroma", "Other"])
    palette = read("a_cellular_neighborhood_palette.csv").set_index("reference_label").colour_hex
    canvas.text(26, 1, "Cell type", ha="center")
    canvas.text(65, 1, "Cellular neighborhood", ha="center")
    for i, group in enumerate(["CLR", "DII"]):
        rows = cells[cells.core.eq(data["cores"][group])]
        assert len(rows) and rows.group.eq(group).all()
        canvas.text(1, 18 + i * 29, group, rotation=90, va="center")
        for j, (field, color) in enumerate([("display_group", colors), ("reference_niche", palette)]):
            ax = canvas.axes(8 + j * 39, 5 + i * 29, 36, 26)
            ax.scatter(rows.x_um, rows.y_um, c=rows[field].map(color), s=2.15, lw=0, rasterized=True)
            ax.set(xlim=(0, 1920 * .377442), ylim=(1440 * .377442, 0),
                   aspect="equal", xticks=[], yticks=[], frame_on=False)
    for title, top, key in [("Cell types", 3, colors), ("Cellular neighborhoods", 30, palette)]:
        canvas.text(87, top, title, weight="bold", fontsize=7)
        ax = canvas.axes(86, top + 4, 79, 19)
        ax.set_axis_off()
        for k, (name, color) in enumerate(key.items()):
            col, row = divmod(k, (len(key) + 1) // 2)
            x, y = 1 + col * 36.8, 17.5 - row * 3.8
            ax.scatter(x, y, s=13, color=color, lw=0)
            ax.text(x + 2.2, y, name, fontsize=7, ha="left", va="center")
        ax.set(xlim=(0, 79), ylim=(0, 19))


def _roc(canvas, data):
    ax = canvas.axes(10, 67, 36, 36)
    for method, color in (("NicheEnergy", "#703A8C"), ("TrimNN", "#D55E00"), ("Functional CN", "#009E73")):
        x, y = data["curves"][method]
        mean = method == "NicheEnergy"
        area = data["metrics"].query("method == @method").AUROC.mean()
        label = f"{method}{' mean' if mean else ''} ({area:.3f})"
        ax.plot(x, y, ls=(0, (2.8, 1.5)) if mean else "-", color=color, lw=1.5 if mean else 1,
                zorder=6 if mean else 2, label=label)
    ax.plot([0, 1], [0, 1], lw=.6, ls=(0, (3, 3)), color="#AAAAAA", zorder=-1)
    ax.set(xlim=(-.018, 1.018), ylim=(-.018, 1.018), aspect="equal",
           xlabel="False positive rate", ylabel="True positive rate")
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_ticks([0, .25, .5, .75, 1], ["0", "", "0.5", "", "1"])
        axis.labelpad = 2
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, .012), fontsize=5.0, frameon=False, borderpad=.18,
              handletextpad=.32, handlelength=1.8, borderaxespad=0, labelspacing=.15)


def _violin(ax, position, values, color, seed, composition=False, interval=None):
    """Plot every patient, jittering only the horizontal position."""
    values = np.asarray(values)
    width = .74 if composition else .65 if interval is not None else .66
    violin = ax.violinplot(values, positions=[position], widths=width, points=160, showextrema=False)
    violin["bodies"][0].set(facecolor=color, edgecolor="#646464", alpha=1, linewidth=.4)
    radius = .17 if composition else .26 * width
    offsets = np.random.default_rng(seed).uniform(-radius, radius, len(values))
    zeros = np.flatnonzero(values == 0)
    if composition and len(zeros) > 1:
        offsets[zeros] = np.linspace(-.34, .34, len(zeros))
    ax.scatter(position + offsets, values, s=4.6 if composition else 3, alpha=.6, lw=0, c="black", zorder=3)
    if interval is None:
        low, center, high = np.quantile(values, [.25, .5, .75])
        ax.plot([position, position], [low, high], lw=1.25, color="#383838", solid_capstyle="butt", zorder=4)
        ax.scatter(position, center, c="white", edgecolor="black", s=6, lw=.4, zorder=5)
    else:
        low, center, high = interval
        ax.errorbar(position, center, yerr=[[center - low], [high - center]], fmt="o", ms=2.4,
                    color="black", mfc="white", mew=.55, elinewidth=.85, capsize=1.5, capthick=.6, zorder=6)


def _composition(canvas, data):
    order = ["B cells", "CD68+ macrophages", "CD11b+CD68+ macrophages", "adipocytes", "lymphatics"]
    tests = data["composition"]
    displayed = tests[(tests.top_percent == PRIMARY) & (tests.p < .05)]
    assert set(order) == set(displayed.label)
    for i, label in enumerate(order):
        ax = canvas.axes(59.5 + 21.75 * i, 71, 17.5, 32)
        for group, color in enumerate(GROUP_COLORS):
            values = data["fractions"].loc[data["y"] == group, label].sort_index() * 100
            _violin(ax, group, values, color, 101 + 2 * i + group, composition=True)
        title = label.replace("+", r"$^{+}$").replace(" macrophages", "\nmacrophages")
        ax.set_title(title[0].upper() + title[1:], fontsize=6.15, pad=4, linespacing=1.15)
        upper = [10, 5, 5, 25, 1.5][i]
        assert data["fractions"][label].max() * 100 <= upper
        ax.set(xlim=(-.52, 1.52), xticks=[0, 1], xticklabels=["CLR", "DII"],
               ylim=(-.055 * upper, 1.02 * upper), yticks=np.linspace(0, upper, 4 if i == 4 else 6))
        if i == 0:
            ax.set_ylabel("Fraction of selected cells (%)", labelpad=1.8)
        ax.tick_params(axis="x", length=0, pad=2, labelsize=6)
        ax.tick_params(axis="y", pad=1.4, labelsize=6)


def _stars(q):
    assert 0 <= q <= 1
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."


def _abundance(canvas, data):
    ax = canvas.axes(10, 121, 25, 27)
    patients = data["abundance"].sort_index(key=lambda i: i.astype(int))
    summary = data["abundance_summary"].set_index("group")
    for i, group in enumerate(["CLR", "DII"]):
        row = summary.loc[group]
        _violin(ax, i, patients.loc[patients.group.eq(group), "S1"] * 100, GROUP_COLORS[i], 211 + i,
                interval=(row.ci_low, row["mean"], row.ci_high))
    ax.plot([0, 0, 1, 1], [94, 96, 96, 94], lw=.4, color="black")
    ax.text(.5, 96, _stars(data["states"].loc["S1", "q"]), ha="center", va="bottom")
    ax.set(xticks=[0, 1], xticklabels=["CLR", "DII"], xlim=(-.6, 1.6), ylim=(-2, 104),
           yticks=[0, 50, 100], ylabel="S1 fraction (%)")
    ax.yaxis.labelpad = 2
    ax.tick_params(axis="x", length=0, pad=3)


def _differences(ax, values, q, labels, ylabel, limits, ticks, annotation_y, angle, seed):
    ax.axhline(0, ls=(0, (3, 2)), color="#999999", lw=.45, zorder=0)
    values = values.sort_index(key=lambda i: i.astype(int))
    assert values.shape[0] == 32 and values.min().min() > limits[0] and values.max().max() < annotation_y
    for i, col in enumerate(values):
        _violin(ax, i, values[col], "#B9A3CA", seed + i)
        ax.text(i, annotation_y, _stars(q[col]), ha="center", va="center")
    ax.set(xlim=(-.6, len(labels) - .4), ylim=limits, yticks=ticks, xticks=np.arange(len(labels)),
           xticklabels=labels, ylabel=ylabel)
    ax.yaxis.labelpad = 2
    plt.setp(ax.get_xticklabels(), rotation=angle, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, labelsize=6.1, pad=3)
    ax.text(0, 1.07, "S1 − non-S1", transform=ax.transAxes, ha="left", va="bottom")


def _neighbors(canvas, data):
    _differences(canvas.axes(52, 121, 64, 27), data["neighbors"][CATS],
                 data["neighbor_tests"].set_index("feature").q_family,
                 ["B / plasma", "T / NK", "Granulocytes", "Macrophages", "Tumor", "Smooth muscle /\nstroma",
                  "Other"], "Neighbor fraction\ndifference", (-.9, .66), [-.8, -.4, 0, .4], .57, 34, 310)


def _proteins(canvas, data):
    _differences(canvas.axes(133, 121, 31, 27), data["proteins"][PROTEINS],
                 data["protein_tests"].set_index("feature").q,
                 ["PD-L1", "Ki67", "EGFR", "β-catenin"], "Protein intensity\ndifference",
                 (-3.6, 2.8), [-3, -2, -1, 0, 1, 2], 2.48, 30, 410)


PANELS = {"a": (_spatial, (0, 0, 165.1, 61)), "b": (_roc, (0, 61, 50, 51)),
          "c": (_composition, (51, 61, 114.1, 51)), "d": (_abundance, (0, 113, 37, 49)),
          "e": (_neighbors, (39, 113, 79, 49)), "f": (_proteins, (120, 113, 45.1, 49))}


def plot_panel(data, letter):
    plot, bounds = PANELS[letter]
    with plt.rc_context(STYLE):
        canvas = _Canvas(bounds, dpi=180 if letter == "a" else 220)
        plot(canvas, data)
    return canvas.fig


def figure6(data):
    with plt.rc_context(STYLE):
        canvas = _Canvas((0, 0, 165.1, 162), dpi=160)
        for letter, (plot, (x, y, _, _)) in PANELS.items():
            canvas.text(x + 1, y + 1, letter, weight="bold", fontsize=10)
            plot(canvas, data)
    return canvas.fig


def figure_s23(data):
    """Compare all 34 states with CLR minus DII effects in percentage points."""
    states = data["states"]
    rows = np.arange(len(states))
    clr, dii = "#147D8B", "#D66B39"
    with plt.rc_context({**STYLE, "font.size": 7.2, "xtick.labelsize": 6.76, "ytick.labelsize": 6.76}):
        fig = plt.figure(figsize=(180 / 25.4, 508.4328 / 72), dpi=145)
        axes = []
        for letter, (left, right, offset) in zip("abc", [(61.8, 180, 17.42), (213.6, 355.4, 208.097),
                                                        (388.9, 506.9, 384.177)]):
            ax = fig.add_axes([left / 510.2362, 40.1 / 508.4328, (right - left) / 510.2362, 1 - 69.7 / 508.4328])
            axes.append(ax)
            fig.text(offset / 510.2362, 1 - 23.9412 / 508.4328, letter, weight="bold", fontsize=12)
            ax.set(yticks=rows, ylim=(len(states) - .4, -.6))
            if letter != "a":
                ax.tick_params(axis="y", left=False, labelleft=False)
            if letter != "b":
                ax.grid(axis="x", lw=.43, color="#E4E9EE")
            ax.set_axisbelow(True)
        a, b, c = axes
        a.hlines(rows, states.mean0 * 100, states.mean1 * 100, color="#C7D0D6", lw=.68)
        a.scatter(states.mean0 * 100, rows - .19, color=clr, s=16, lw=.65, label="CLR", zorder=3)
        a.scatter(states.mean1 * 100, rows + .19, color=dii, s=16, lw=.65, marker="^", label="DII", zorder=3)
        a.set(yticklabels=[f"{name}  ({n:,})" for name, n in states.n_cells.items()],
              xlim=(-2, 62), xticks=np.arange(0, 61, 10),
              xlabel="Mean tumor-state fraction (%)", ylabel="State (tumor cells)")
        a.legend(loc="lower right", frameon=False, handletextpad=.4)
        for tick in [-20, -10, 10, 20, 30, 40, 50, 60]:
            b.axvline(tick, ymin=.062 if tick >= 30 else 0, ymax=.971 if tick >= 40 else 1,
                      color="#E4E9EE", lw=.43, zorder=0)
        b.axvline(0, ls="--", lw=.68, c=GRAY)
        # The permutation-test output uses DII minus CLR. Reverse both limits with the sign.
        for i, row in enumerate(states.itertuples()):
            significant = row.q < .05
            color = PURPLE if significant else GRAY
            low, high = -100 * row.ci_high, -100 * row.ci_low
            assert -20 < low <= high < 62
            b.hlines(i, low, high, color=color, lw=.93)
            b.scatter(-row.effect * 100, i, marker="D", s=17.2, edgecolors=color, lw=.83,
                      facecolors=color if significant else "white", zorder=3)
            if significant:
                b.text(high + 1.15, i, f"q = {row.q:.4f}", color=color, va="center", fontsize=6.34)
                a.get_yticklabels()[i].set_color(color)
                a.get_yticklabels()[i].set_weight("bold")
        b.set(xlabel="CLR − DII difference (pp)\n95% patient-bootstrap interval",
              xlim=(-20, 62), xticks=np.arange(-20, 61, 10))
        b.legend(handles=[Line2D([], [], color=color, mfc=fill, marker="D", ms=3.5, ls="", label=label)
                          for color, fill, label in [(PURPLE, PURPLE, "BH q < 0.05"), (GRAY, "white", "BH q ≥ 0.05")]],
                 loc="lower right", fontsize=6.2, frameon=False, handletextpad=.3)
        c.barh(rows, states.n_CLR, height=.62, color=clr, alpha=.9)
        c.barh(rows, states.n_DII, left=states.n_CLR, height=.62, color=dii, alpha=.9)
        for i, n in enumerate(states.n_CLR + states.n_DII):
            c.text(n + .5, i, str(n), va="center", fontsize=6.34)
        c.set(xlabel="Patients with ≥1\ntumor cell", xlim=(0, 39), xticks=[0, 10, 20, 30, 35])
    return fig
