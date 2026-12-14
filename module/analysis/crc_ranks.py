"""Rebuild Figure 6b,c energy ranks from ten aligned, full-cohort NPZ exports.

Each input has obs_names (cell IDs or cell_<ID>), z and s. Pass seeds 0–9 in order.
Use --verify for the study embeddings. Recomputed training runs may differ.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

from .crc_statistics import DATA, SEEDS, read


def graph(cells):
    with np.load(DATA / "pixel_coordinates.npz") as positions:
        np.testing.assert_array_equal(positions["cell_id"], cells.cell_id)
        xy = positions["xy"].astype(float) * .377442
    neighbors = np.empty((len(cells), 30), np.int32)
    distance = np.empty_like(neighbors, dtype=np.float32)
    for rows in cells.groupby("core").indices.values():
        model = NearestNeighbors(n_jobs=1).fit(xy[rows])
        d, j = model.kneighbors(None, n_neighbors=30)
        neighbors[rows] = rows[j]
        distance[rows] = d
    assert not (neighbors == np.arange(len(cells))[:, None]).any()
    flat = distance.ravel()
    median = np.partition(flat, (len(flat) - 1) // 2)[(len(flat) - 1) // 2]
    return neighbors, .7 + .3 / (1 + distance / median), median


def cell_energy(z, s, neighbors, attenuation):
    unit_z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    energy = np.empty(len(z), dtype=np.float32)
    for start in range(0, len(z), 4096):
        rows = slice(start, start + 4096)
        adjacent = neighbors[rows]
        delta = s[rows, None].astype(float) - s[adjacent].astype(float)
        squared = np.einsum("ijk,ijk->ij", delta, delta)
        cosine = np.einsum("ik,ijk->ij", unit_z[rows], unit_z[adjacent]).clip(-1, 1)
        weights = attenuation[rows] * ((1 + cosine) / 2)
        energy[rows] = (squared * weights).sum(axis=1) / weights.sum(axis=1)
    assert np.isfinite(energy).all()
    return energy


def aligned(path, cells, seed):
    with np.load(path) as data:
        if "seed" in data and int(data["seed"]) != seed:
            raise ValueError(f"Expected model seed {seed}")
        ids = pd.Index(data["obs_names"].astype(str)).str.replace(r"^cell_", "", regex=True)
        index = ids.get_indexer(cells.cell_id.astype(str))
        if len(ids) != len(cells) or (index < 0).any():
            raise ValueError("The exported cell IDs must match the full cohort")
        z, s = data["z"][index], data["s"][index]
    assert z.shape == s.shape == (len(cells), 20) and z.dtype == s.dtype == np.float32
    return z, s


def rebuild(paths, verify):
    reference = read("sensitivity_cell_ranks.csv.gz")
    cells = reference[["cell_id", "core", "patient", "label"]].copy()
    neighbors, attenuation, median = graph(cells)
    print(f"{neighbors.size} edges, lower median distance {median:.6f} μm")
    cores = cells.groupby("core").indices
    for seed, path in zip(SEEDS, paths, strict=True):
        z, s = aligned(path, cells, seed)
        energy = cell_energy(z, s, neighbors, attenuation)
        ranks = np.empty(len(cells))
        for rows in cores.values():
            ranks[rows] = rankdata(energy[rows], method="average") / (len(rows) + 1)
        column = f"rank_fraction_{seed}"
        cells[column] = ranks
        if verify:
            np.testing.assert_allclose(ranks, reference[column], rtol=0, atol=1e-14)
        print(f"seed {seed}, top 20%: {(ranks >= .8).sum()} cells", flush=True)
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, nargs=10, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rebuild(args.embeddings, args.verify).to_csv(args.output / "sensitivity_cell_ranks.csv.gz", index=False)
