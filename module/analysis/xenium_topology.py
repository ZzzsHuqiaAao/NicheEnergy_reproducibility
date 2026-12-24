"""Optional regeneration of alpha complexes for Fig. 4i,j and Supplementary Fig. 21."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection, LineCollection, PolyCollection
from matplotlib.patches import Circle

from module.analysis.main_xenium import SOURCE, TOP_FRACTION


def reconstruct(output):
    import gudhi

    points = pd.read_csv(SOURCE / "lesion_points.csv.gz", float_precision="round_trip")
    metrics = pd.read_csv(SOURCE / "alpha_observed_metrics.csv")
    intervals = pd.concat([pd.read_csv(SOURCE / f) for f in
                           ["main_topology_intervals.csv.gz", "section2_topology_intervals.csv"]])
    cells = pd.concat([pd.read_csv(SOURCE / "main_topology_cells.csv.gz").query("selected_top20"),
                       pd.read_csv(SOURCE / "section2_topology_cells.csv")])
    arrays = {}
    for lesion, group in points.groupby("lesion_id"):
        row = metrics.query("lesion_id == @lesion and technical_run == 'ensemble' and top_fraction == @TOP_FRACTION").iloc[0]
        radius = row.equivalent_radius_um
        raw = group[["x", "y"]].to_numpy()
        digest = hashlib.sha256(f"jitter::{lesion}".encode()).digest()
        seed = (int.from_bytes(digest[:8], "little") + 20260914) % (2**32 - 1)
        jittered = raw + np.random.default_rng(seed).normal(0, 1e-6, raw.shape)
        n = max(4, int(np.ceil(TOP_FRACTION * len(group))))
        idx = np.argsort(group.energy.to_numpy(), kind="stable")[-n:]
        np.testing.assert_array_equal(np.sort(group.iloc[idx].row), np.sort(cells[cells.lesion_id == lesion].row))
        tree = gudhi.AlphaComplex(points=jittered[idx]).create_simplex_tree()
        tree.compute_persistence()
        arrays[lesion + "_points"] = (jittered[idx] - raw.mean(axis=0)) / radius
        for dim in (0, 1):
            observed = tree.persistence_intervals_in_dimension(dim)
            observed = np.sqrt(np.maximum(observed[np.isfinite(observed).all(axis=1)], 0)) / radius
            part = intervals[(intervals.lesion_id == lesion) & (intervals.dimension == dim)]
            ref = part.loc[np.isfinite(part.death_norm), ["birth_norm", "death_norm"]].to_numpy()
            def ordered(pairs):
                return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
            np.testing.assert_allclose(ordered(observed), ordered(ref), rtol=0, atol=1e-7)
            arrays[f"{lesion}_H{dim}"] = observed
        for size, key in [(2, "edges"), (3, "triangles")]:
            simplices = [(s, v) for s, v in tree.get_filtration() if len(s) == size]
            arrays[f"{lesion}_{key}"] = np.array([s for s, v in simplices])
            arrays[f"{lesion}_{key}_r"] = np.sqrt([max(v, 0) for s, v in simplices]) / radius
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "alpha_complexes.npz", **arrays)


def plot_filtration(source=SOURCE):
    rows = pd.read_csv(source / "section2_topology_source.csv")
    np.testing.assert_allclose(rows.top_fraction, TOP_FRACTION)
    with np.load(source / "alpha_complexes.npz") as data:
        arrays = dict(data)
    fig = plt.figure(figsize=(9, 11))
    groups = fig.subfigures(2, 1)
    for i, (panel, row) in enumerate(zip(groups, rows.itertuples())):
        key = row.lesion_id + "_"
        xy = arrays[key + "points"]
        color = ["#D59126", "#A83E62"][i]
        title = "ab"[i] + "    " + row.lesion_class
        panel.suptitle(title, x=.04, ha="left", weight="bold")
        grid = panel.add_gridspec(4, 4, height_ratios=[3, .62, .67, .85],
                                 left=.08, right=.97, top=.89, bottom=.13, hspace=.16, wspace=.08)
        scales = np.array([row.stage_1, row.stage_2, row.stage_3, row.stage_4])
        margin = scales.max() + .05
        lo, hi = xy.min(0) - margin, xy.max(0) + margin
        for j, r in enumerate(scales):
            ax = panel.add_subplot(grid[0, j])
            edges = arrays[key + "edges"][arrays[key + "edges_r"] <= r]
            triangles = arrays[key + "triangles"][arrays[key + "triangles_r"] <= r]
            ax.add_collection(PatchCollection([Circle(p, r) for p in xy], facecolor="#FAF0CB",
                                             edgecolor="#D4C68F", linewidth=.2))
            ax.add_collection(PolyCollection(xy[triangles], facecolor="#8595AA", alpha=.4, edgecolor="none"))
            ax.add_collection(LineCollection(xy[edges], colors="#7E8798", linewidths=.28))
            ax.scatter(*xy.T, s=4, color="#19324D", lw=.1, edgecolors="white", zorder=4)
            ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]), aspect="equal", title=str(j + 1))
            ax.set_axis_off()
            ax.text(.5, -.08, rf"$\varepsilon/r_{{\rm eq}}={r:.3f}$", transform=ax.transAxes,
                    ha="center", color=color, fontsize=9)
        for dim in (0, 1):
            ax = panel.add_subplot(grid[dim+2, :])
            pairs = arrays[key + f"H{dim}"]
            pairs = pairs[np.argsort(pairs[:, 0] - pairs[:, 1])]
            ax.set(xlim=(-.006, .58), ylim=(len(pairs)+2, -max(3, len(pairs)*.07)),
                   yticks=[], ylabel=f"H{dim}")
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.grid(axis="x", color="#E6EBF0", lw=.5)
            ax.hlines(np.arange(len(pairs)) + (1-dim), *pairs.T, color=color if dim else "#8497AB",
                      alpha=.5, lw=.55)
            if dim == 0:
                ax.annotate("", xy=(.576, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#667585"))
                ax.tick_params(axis="x", bottom=False, labelbottom=False)
            else:
                ax.hlines(0, *pairs[0], color=color, lw=2)
                ax.set_xlabel(r"Spatial scale $\varepsilon/r_{\rm eq}$")
            for j, r in enumerate(scales):
                ax.axvline(r, ls="--", lw=.6, c="#71839A")
                if dim == 0:
                    ax.text(r, 1.08, str(j+1), transform=ax.get_xaxis_transform(),
                            color=color, ha="center", fontsize=8)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    reconstruct(parser.parse_args().output)
