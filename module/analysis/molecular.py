"""Figure 5 and Supplementary Figure 25."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.special import logsumexp

from module.analysis import main_wholebrain as brain


def compare(positive, inside, eligible):
    a = int((positive & inside & eligible).sum())
    b = int((~positive & inside & eligible).sum())
    c = int((positive & ~inside & eligible).sum())
    d = int((~positive & ~inside & eligible).sum())
    return dict(in_positive=a, in_total=a+b, out_positive=c, out_total=c+d,
                in_fraction=a/(a+b), out_fraction=c/(c+d))


def ifit2(data):
    d = data["molecular"]
    inside = d["niche"] == "N00"
    detected = d["expression"][:, list(d["genes"]).index("IFIT2")] > 0
    rows = []
    for label in ["All cells", *d["receivers"]]:
        eligible = np.ones(len(inside), bool) if label == "All cells" else d["cell_type"] == label
        counts = compare(detected, inside, eligible)
        a, c = counts["in_positive"], counts["out_positive"]
        n, m = counts["in_total"], counts["out_total"]
        support = np.arange(max(0, a+c-m), min(a+c, n)+1)
        log_mass = hypergeom.logpmf(support, n+m, a+c, n)
        log_p = logsumexp(log_mass[log_mass <= log_mass[support == a][0] + 1e-12])
        rows.append(dict(cell_type=label, **counts, log10_p=min(0., log_p/np.log(10))))
    tests = pd.DataFrame(rows)
    order = np.argsort(tests.log10_p.to_numpy())
    adjusted = tests.log10_p.to_numpy()[order] + np.log10(len(tests) / np.arange(1, len(tests)+1))
    tests.loc[order, "log10_q"] = np.minimum(0., np.minimum.accumulate(adjusted[::-1])[::-1])
    for key in ["p", "q"]:
        tests[key] = tests["log10_" + key].map(lambda v: "<1e-300" if v < -300 else f"{10**v:.12g}")
    excluded = compare(detected, inside, d["cell_type"] != "interferon-stimulated cell")
    return tests, excluded


def thbs4(data):
    detected = data["expression"][:, list(data["genes"]).index("Thbs4")] > 0
    return compare(detected, data["niche"] == "N26", data["subclass"] == "Astro-TE NN")


def additional(data):
    with np.load(brain.DATA.parent / "additional_markers.npz") as source:
        np.testing.assert_array_equal(data["cell_id"], source["cell_id"])
        genes, niches, expression = source["genes"], source["niches"], source["expression"]
    fig, axes = plt.subplots(4, 4, figsize=(12, 13.8))
    colors = ["#75479E", "#43A95B", "#EF811E", "#AC4979", "#C03A95", "#2878B5", "#12ABB4", "#3388A6"]
    xy = data["xy"]
    rows = []
    for i, (niche, gene, values) in enumerate(zip(niches, genes, expression.T)):
        row, col = divmod(i, 4)
        top, bottom = axes[2*row:2*row+2, col]
        inside = data["niche"] == niche
        stats = compare(values > 0, inside, np.ones(len(inside), bool))
        rows.append(dict(niche=niche, gene=gene, **stats))
        for ax in (top, bottom):
            brain._map(ax, xy)
        top.scatter(*xy[inside].T, c=colors[i], s=1.7, lw=0, rasterized=True)
        top.set_title(f"Niche {int(niche[1:])}")
        pos = np.argsort(values, kind="stable")
        pos = pos[values[pos] > 0]
        bottom.scatter(*xy[pos].T, c=values[pos], s=1.5, lw=0, cmap=brain.EXPRESSION_CMAP,
                       vmin=0, vmax=np.quantile(values[pos], .98), rasterized=True)
        bottom.set_title(gene, fontstyle="italic")
        label = (f"{stats['in_fraction']:.1%} vs {stats['out_fraction']:.1%}\n"
                 f"n = {stats['in_total']:,} / {stats['out_total']:,}")
        bottom.text(.5, -.035, label, transform=bottom.transAxes, ha="center", va="top", color="#19324D")
    fig.subplots_adjust(left=.035, right=.985, top=.97, bottom=.103, wspace=.08, hspace=.39)
    legend = fig.add_axes([.75, .025, .18, .012])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(cmap=brain.EXPRESSION_CMAP), cax=legend,
                            orientation="horizontal", ticks=[0, 1])
    colorbar.ax.set_xticklabels(["0", "high"])
    colorbar.ax.set_title("Expression", fontsize=10)
    return fig, pd.DataFrame(rows)
