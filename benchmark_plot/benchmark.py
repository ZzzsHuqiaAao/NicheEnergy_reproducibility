"""Regenerate Figure 2 and Supplementary Figures 1–5 from recorded measurements."""
from pathlib import Path
import argparse
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import StrMethodFormatter

from model.benchmarking.common import SOURCE_DATA
from module.metrics.score import verify_components
from module.plotting.plot import plot_benchmark

DATA = Path(__file__).resolve().parents[1] / "module" / "plotting" / "source_data"
AXES = {"batch_score": "Batch correction", "cell_type_score": "Cell-type preservation",
        "niche_score": "Niche preservation"}
METHODS = ["NicheEnergy", "SIMVI", "DECIPHER", "scVI", "Harmony", "GraphST", "GraphST+Harmony",
           "STAGATE", "STAGATE+Harmony", "CellCharter", "SpiceMix", "NSF", "STARLING"]
NAMES = {"MTG": "MTG", "STG": "STG", "CosMx": "CosMx", "WB": "Whole brain", "CRC": "CRC CODEX"}


def check_runs(data, key, groups, n):
    if data[key].nunique() != groups or not np.isfinite(data[list(AXES)]).all().all():
        raise ValueError(f"Unexpected set of {key} or incomplete scores")
    for run, rows in data.groupby(key):
        if sorted(rows.seed) != list(range(n)):
            raise ValueError(f"{run} should have one record per seed from 0 to {n-1}")


def ablation():
    data = pd.read_csv(SOURCE_DATA / "Fig02_ablation_seed_axes.csv")
    check_runs(data, "arm_id", 3, 10)
    arms = {"full": "NicheEnergy", "no_dirichlet": "No Dirichlet", "daca_to_gat": "DACA→GATv2"}
    colors = ["#e31a1c", "#fdb863", "#8da0cb"]
    limits = [(.36, .70), (.65, .83), (.79, .86)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, letter, metric, (low, high) in zip(axes, "abc", reversed(AXES), limits):
        for i, (arm, color) in enumerate(zip(arms, colors)):
            values = data.loc[data.arm_id == arm].sort_values("seed")[metric]
            ax.scatter(i + np.linspace(-.11, .11, len(values)), values, color=color, s=10, alpha=.7)
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="o", ms=8,
                        color=color, markeredgecolor="white", capsize=3, lw=1.25)
        ax.set(xticks=range(3), xlim=(-.5, 2.5), ylabel="Score", title=AXES[metric])
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(min(low, ymin), max(high, ymax))
        ax.set_xticklabels(arms.values(), rotation=17, ha="right")
        ax.text(-.12, 1.07, letter, transform=ax.transAxes, fontsize=14, fontweight="bold")
    return fig


def sensitivity(dataset):
    data = pd.read_csv(DATA / "sensitivity.csv")
    data = data.loc[data.dataset == dataset]
    n = {"MTG": 5, "STG": 3}[dataset]
    check_runs(data, "run_id", 23, n)
    columns = data[["panel_column", "run_id", "label"]].drop_duplicates()
    shown = columns.sort_values("panel_column")
    if (shown.panel_column.tolist() != list(range(1, 23 + 1))
            or shown.run_id.iloc[-1] != "canonical_full"):
        raise ValueError(f"{dataset}: inconsistent panel assignments")
    runs = data.groupby("run_id")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.1, 4.05))
    fig.subplots_adjust(left=.115, right=.985, bottom=.325, top=.945, hspace=.28)
    positions = np.arange(len(shown), dtype=float)
    positions[-1] += .55
    colors = plt.cm.viridis(np.linspace(.035, .95, len(shown)))
    for ax, letter, metric in zip(axes, "abc", AXES):
        scores = runs[metric].agg(["mean", "std"]).loc[shown.run_id]
        ax.bar(positions, scores["mean"], yerr=scores["std"], width=.64,
               color=colors, edgecolor="none",
               error_kw={"elinewidth": .55, "capsize": 1.3, "capthick": .55, "ecolor": "#222222"})
        ax.axvline(positions[-2:].mean(), color="#8c8c8c", lw=.55, ls=(0, (3, 3)))
        ax.set(xlim=(-.65, positions[-1]+.65), ylim=(0, 1),
               ylabel=AXES[metric].replace(" ", "\n"))
        ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
        ax.tick_params(axis="y", length=2.5, width=.5, labelsize=8)
        ax.tick_params(axis="x", length=2.5, width=.5, labelsize=7.6)
        for side in ["left", "bottom"]:
            ax.spines[side].set_linewidth(.55)
        ax.text(-.11, 1.01, letter, transform=ax.transAxes, fontsize=12,
                fontweight="bold", va="bottom")
    axes[-1].set_xticks(positions, shown.label, rotation=90, ha="center", va="top")
    return fig


def resource_table(fig, ax, data, value, order, palette, limits, scale_label):
    matrix = data.pivot(index="method", columns="dataset", values=value).loc[METHODS, order]
    labels = data.pivot(index="method", columns="dataset", values="text").loc[METHODS, order]
    if matrix.size != len(data):
        raise ValueError("Unexpected method–dataset pairs")
    cmap = plt.get_cmap(palette).copy()
    cmap.set_bad("#eeeeee")
    norm = Normalize(*limits)
    grid = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(order)), [NAMES[k] for k in order])
    ax.set_yticks(range(len(METHODS)), METHODS)
    ax.tick_params(axis="both", length=0)
    ax.xaxis.tick_top()
    for (i, j), val in np.ndenumerate(matrix.to_numpy()):
        intensity = np.dot(cmap(norm(val))[:3], [.299, .587, .114])
        ax.text(j, i, labels.iloc[i, j], ha="center", va="center",
                color="white" if intensity < .50 else "black", fontsize=9)
    for edge in np.arange(.5, len(METHODS), 1):
        ax.axhline(edge, color="white", lw=.55)
    for edge in np.arange(.5, len(order), 1):
        ax.axvline(edge, color="white", lw=.55)
    ax.set_frame_on(False)
    fig.colorbar(grid, ax=ax, label=scale_label, fraction=.035, pad=.03, shrink=.9)


def runtime():
    data = pd.read_csv(DATA / "runtime.csv")
    measured = data.loc[data.source_status == "complete"].copy()
    if (len(measured) != 59 or not (measured.seconds > 0).all()
            or not measured.seed.eq(0).all() or data.seconds.count() != len(measured)):
        raise ValueError("Inconsistent runtime measurements")
    data["log_seconds"] = np.log10(data.seconds)
    data["text"] = data.display.fillna("N/A")
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), height_ratios=(.85, 1.15),
                             layout="constrained")
    ax = axes[0]
    groups = measured.groupby(["method", "device"], sort=False)
    for i, ((method, device), rows) in enumerate(groups):
        rows = rows.sort_values("n_cells")
        label = method
        if method in ("Harmony", "NSF"):
            label = f"{method} ({device})"
        if method == "CellCharter":
            label += " (hybrid)"
        ax.loglog(rows.n_cells, rows.seconds, marker="osd^v"[i % 5], ms=4,
                  ls="-" if method == "NicheEnergy" else ":", lw=1.6 if i == 0 else .95,
                  color=plt.cm.tab20(i), label=label)
    ax.set(xlabel="Number of cells", ylabel="Runtime (seconds)", xlim=(8300, 310000),
           ylim=(1, 100000), xticks=[10000, 20000, 50000, 100000, 250000],
           yticks=[1, 10, 100, 1000, 10000, 100000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.minorticks_off()
    for minutes in [1, 10, 30, 60]:
        ax.axhline(minutes*60, color=".75", lw=.6, ls="--", zorder=0)
        ax.text(1.01, minutes*60, f"{minutes} min", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=4, fontsize=8,
              frameon=False, columnspacing=1.2, handletextpad=.45)
    resource_table(fig, axes[1], data, "log_seconds", list(NAMES), "viridis", (0, 5),
                   "log10 runtime (s)")
    for ax, letter in zip(axes, "ab"):
        ax.text(-.22, 1.07, letter, transform=ax.transAxes, fontsize=14, fontweight="bold")
    return fig


def memory():
    data = pd.read_csv(DATA / "gpu_memory.csv")
    profiled = data.status.isin(["profiled", "profiled_gpu_stages"])
    if profiled.sum() != 58 or not (data.loc[profiled, "peak_process_mib"] > 0).all():
        raise ValueError("Inconsistent GPU measurements")
    data["gib"] = data.peak_process_mib.where(profiled) / 1024
    data["text"] = data.gib.map(lambda v: f"{v:.1f}" if np.isfinite(v) else "N/A")
    data.loc[data.status == "cpu", "text"] = "CPU"
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    resource_table(fig, ax, data, "gib", list(NAMES),
                   "Blues", (0, 20), "GPU memory (GiB)")
    return fig


def benchmark_runs(output):
    ROOT = Path(__file__).resolve().parents[1]
    axes = pd.read_csv(ROOT / "module/metrics/source_data/benchmark_seed_axes.csv")
    ne = axes.loc[axes.method == "NicheEnergy"].copy()
    if set(ne.dataset) != {"MTG", "STG", "WB", "CosMx", "CRC"}:
        raise ValueError("Expected five NicheEnergy datasets")
    for dataset, rows in ne.groupby("dataset"):
        params = json.loads((ROOT / f"model/benchmarking/configs/{dataset}.json").read_text())
        for observed in [sorted(rows.seed), params["seeds"], params["historical_valid_seeds"]]:
            if observed != list(range(10)):
                raise ValueError(f"Missing or duplicated NicheEnergy seeds for {dataset}")
        axes_used = ["CT", "Niche"] if dataset == "CosMx" else ["Batch", "CT", "Niche"]
        if dataset == "CosMx" and rows["Batch"].notna().any():
            raise ValueError("CosMx has one batch, so batch correction is undefined")
        if not np.isfinite(rows[axes_used].to_numpy()).all():
            raise ValueError(f"Incomplete NicheEnergy scores for {dataset}")
    ne.sort_values(["dataset", "seed"]).to_csv(output / "Figure2_NicheEnergy_50_runs.csv", index=False)
    print(ne.groupby("dataset").seed.agg(["count", list]).to_string(), flush=True)


def render(output):
    verify_components()
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    benchmark_runs(output)
    panels = {"Figure2": plot_benchmark, "FigureS1": ablation,
              "FigureS2": lambda: sensitivity("MTG"), "FigureS3": lambda: sensitivity("STG"),
              "FigureS4": runtime, "FigureS5": memory}
    with mpl.rc_context({"pdf.fonttype": 42, "font.size": 9, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False}):
        for name, draw in panels.items():
            fig = draw()
            fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
