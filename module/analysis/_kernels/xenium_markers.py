"""Measured-expression anchors and intrinsic/context readouts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
import h5py
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
SEEDS=(0,1,2)
SECTIONS=("Rep_1","Rep_2")
LATENT_TAG="nicheenergy_interface"
MODULES = {
    "epithelial_tumour": (
        "CDH1", "EPCAM", "FOXA1", "GATA3", "ERBB2", "ESR1", "AGR3",
        "ABCC11", "KRT8",
    ),
    "immune": (
        "PTPRC", "CD3D", "CD3E", "CD3G", "CD79A", "MS4A1", "CD19", "AIF1",
    ),
    "endothelial": ("PECAM1", "VWF", "KDR"),
    "stromal_mural": (
        "LUM", "ADH1B", "S100A4", "MMP2", "ACTA2", "MYH11", "PDGFRB",
    ),
}


def decode_strings(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "O":
        return np.asarray(
            [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values],
            dtype=str,
        )
    return values.astype(str)


def load_counts_and_metadata(
    path: Path,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read only counts, row IDs, section and spatial coordinates.

    In particular, no cell-state/type-like obs field is traversed.
    """

    with h5py.File(path, "r") as handle:
        obs_names = decode_strings(handle["obs"]["_index"][:])
        cell_ids = np.asarray(handle["obs"]["cell_id"][:], dtype=np.int64)
        group = handle["obs"]["replicates"]
        categories = decode_strings(group["categories"][:])
        codes = np.asarray(group["codes"][:], dtype=np.int16)
        sections = categories[codes]
        xy = np.asarray(handle["obsm"]["spatial"][:], dtype=np.float64)
        genes = decode_strings(handle["var"]["_index"][:])
        layer = handle["layers"]["counts"]
        shape = tuple(int(x) for x in layer.attrs["shape"])
        counts = sparse.csr_matrix(
            (
                np.asarray(layer["data"][:], dtype=np.float32),
                np.asarray(layer["indices"][:], dtype=np.int32),
                np.asarray(layer["indptr"][:], dtype=np.int64),
            ),
            shape=shape,
        )
    if counts.shape != (len(obs_names), len(genes)):
        raise RuntimeError("count matrix shape mismatch")
    if counts.shape != (282_363, 313):
        raise RuntimeError(f"unexpected Xenium dimensions: {counts.shape}")
    if not np.array_equal(np.unique(sections), np.asarray(SECTIONS)):
        raise RuntimeError(f"unexpected sections: {np.unique(sections).tolist()}")
    if np.any(counts.data < 0) or not np.isfinite(counts.data).all():
        raise RuntimeError("counts are negative or non-finite")
    return counts, genes, obs_names, cell_ids, sections, xy


def cp10k_log1p(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    if np.any(totals <= 0):
        raise RuntimeError("zero-library cell")
    result = counts.multiply((10_000.0 / totals)[:, None]).tocsr()
    result.data = np.log1p(result.data)
    return result


def robust_standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    if scale <= 1e-8:
        scale = max(float(np.std(values)), 1.0)
    return (values - median) / scale


def fixed_marker_scores(
    lognorm: sparse.csr_matrix,
    genes: np.ndarray,
    sections: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, object]]:
    first = {str(gene): i for i, gene in enumerate(genes)}
    for name, members in MODULES.items():
        missing = [gene for gene in members if gene not in first]
        if missing:
            raise RuntimeError(f"frozen module {name} missing genes: {missing}")

    raw: dict[str, np.ndarray] = {}
    for name, members in MODULES.items():
        columns = [first[gene] for gene in members]
        raw[name] = np.asarray(lognorm[:, columns].mean(axis=1)).ravel()

    data: dict[str, np.ndarray] = {}
    positive_anchor = np.zeros(len(sections), dtype=bool)
    negative_anchor = np.zeros(len(sections), dtype=bool)
    p_marker = np.zeros(len(sections), dtype=np.float32)
    diagnostics: dict[str, object] = {"modules": {k: list(v) for k, v in MODULES.items()}}
    for name, values in raw.items():
        data[f"module_raw__{name}"] = values.astype(np.float32)
        data[f"module_z__{name}"] = np.zeros(len(values), dtype=np.float32)

    contrast_all = np.zeros(len(sections), dtype=np.float32)
    section_diag: dict[str, object] = {}
    for section in SECTIONS:
        mask = sections == section
        standardized: dict[str, np.ndarray] = {}
        for name, values in raw.items():
            standardized[name] = robust_standardize(values[mask])
            data[f"module_z__{name}"][mask] = standardized[name].astype(np.float32)
        exterior = np.maximum.reduce(
            [standardized["immune"], standardized["endothelial"], standardized["stromal_mural"]]
        )
        contrast = standardized["epithelial_tumour"] - exterior
        contrast_all[mask] = contrast.astype(np.float32)
        low, high = np.quantile(contrast, [0.10, 0.90])
        pos_local = (contrast >= high) & (standardized["epithelial_tumour"] >= 0.0)
        neg_local = (contrast <= low) & (exterior >= 0.0)
        if int(pos_local.sum()) < 1_000 or int(neg_local.sum()) < 1_000:
            raise RuntimeError(f"too few frozen expression anchors in {section}")
        rows = np.flatnonzero(mask)
        positive_anchor[rows[pos_local]] = True
        negative_anchor[rows[neg_local]] = True

        gmm = GaussianMixture(
            n_components=2,
            n_init=20,
            random_state=20260825,
        ).fit(contrast.reshape(-1, 1))
        high_component = int(np.argmax(gmm.means_.ravel()))
        p_marker[mask] = gmm.predict_proba(contrast.reshape(-1, 1))[:, high_component]
        section_diag[section] = {
            "n_cells": int(mask.sum()),
            "contrast_q10": float(low),
            "contrast_q90": float(high),
            "n_positive_anchor": int(pos_local.sum()),
            "n_negative_anchor": int(neg_local.sum()),
            "gmm_means": gmm.means_.ravel().astype(float).tolist(),
            "gmm_weights": gmm.weights_.astype(float).tolist(),
            "gmm_high_component": high_component,
            "p_marker_ge_0p5": int(np.sum(p_marker[mask] >= 0.5)),
        }
    if np.any(positive_anchor & negative_anchor):
        raise RuntimeError("positive and negative anchors overlap")
    data["marker_contrast"] = contrast_all
    data["positive_anchor"] = positive_anchor
    data["negative_anchor"] = negative_anchor
    data["p_marker"] = p_marker
    diagnostics["section"] = section_diag
    return pd.DataFrame(data), diagnostics


def marker_to_z_probabilities(
    latent_dir: Path,
    obs_names: np.ndarray,
    sections: np.ndarray,
    positive_anchor: np.ndarray,
    negative_anchor: np.ndarray,
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray], list[Path], list[dict[str, object]]]:
    names_path = latent_dir / "obs_names.npy"
    bundle_names = np.load(names_path, allow_pickle=False).astype(str)
    if not np.array_equal(bundle_names, obs_names):
        raise RuntimeError("latent and h5ad row order differ")
    p_by_seed = {seed: np.zeros(len(obs_names), dtype=np.float32) for seed in SEEDS}
    model_payload: dict[str, np.ndarray] = {}
    diagnostics: list[dict[str, object]] = []
    paths = [names_path]
    for seed in SEEDS:
        z_path = latent_dir / f"{LATENT_TAG}_z_seed{seed}.npy"
        z = np.load(z_path, allow_pickle=False, mmap_mode="r")
        if z.shape != (len(obs_names), 20):
            raise RuntimeError(f"unexpected z shape seed {seed}: {z.shape}")
        paths.append(z_path)
        for section in SECTIONS:
            sec = sections == section
            train = sec & (positive_anchor | negative_anchor)
            y = positive_anchor[train].astype(np.int8)
            scaler = StandardScaler().fit(np.asarray(z[sec], dtype=np.float64))
            model = LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=20260825,
            ).fit(scaler.transform(np.asarray(z[train], dtype=np.float64)), y)
            p = model.predict_proba(
                scaler.transform(np.asarray(z[sec], dtype=np.float64))
            )[:, 1]
            p_by_seed[seed][sec] = p.astype(np.float32)
            key = f"seed{seed}__{section}"
            model_payload[f"{key}__scaler_mean"] = scaler.mean_.astype(np.float64)
            model_payload[f"{key}__scaler_scale"] = scaler.scale_.astype(np.float64)
            model_payload[f"{key}__coef"] = model.coef_.astype(np.float64)
            model_payload[f"{key}__intercept"] = model.intercept_.astype(np.float64)
            diagnostics.append(
                {
                    "seed": seed,
                    "section": section,
                    "n_train": int(train.sum()),
                    "n_positive": int(y.sum()),
                    "n_negative": int(len(y) - y.sum()),
                    "n_iter": int(model.n_iter_[0]),
                    "p_ge_0p5": int(np.sum(p >= 0.5)),
                }
            )
    for seed, p in p_by_seed.items():
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise RuntimeError(f"invalid marker-to-z probability seed {seed}")
    return p_by_seed, model_payload, paths, diagnostics


def load_s_edge_ranks(base, latent_dir, obs_names, sections, edges, edge_slices, chunk_size):
    ranks: list[np.ndarray] = []
    paths: list[Path] = []
    seed_ranks: dict[int, np.ndarray] = {}
    for seed in SEEDS:
        path = latent_dir / f"{LATENT_TAG}_s_seed{seed}.npy"
        values = np.load(path, allow_pickle=False, mmap_mode="r")
        if values.shape != (len(obs_names), 20):
            raise RuntimeError(f"unexpected s shape seed {seed}: {values.shape}")
        standardized = base.robust_standardize_s(values, sections)
        edge_rank = base.edge_rank_from_s(standardized, edges, edge_slices, chunk_size)
        seed_ranks[seed] = edge_rank
        ranks.append(edge_rank)
        paths.append(path)
    return np.mean(np.column_stack(ranks), axis=1).astype(np.float32), seed_ranks, paths
