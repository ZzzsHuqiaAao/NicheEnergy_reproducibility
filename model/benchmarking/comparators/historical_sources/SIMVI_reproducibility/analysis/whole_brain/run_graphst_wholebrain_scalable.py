#!/usr/bin/env python3
"""Train GraphST on the three-section whole-brain MERFISH subset.

The released GraphST 1.1.1 implementation materialises dense ``n x n``
adjacency/readout masks and is not feasible for 122,564 cells.  This runner
uses the same encoder, decoder, corruption, discriminator, losses and default
``Slide`` 3-NN graph, but stores the graph/readout as sparse tensors.  Spatial
neighbours are constructed separately within each brain section.

Allen CCF labels are never read by this script.  They are used only by the
separate downstream comparison script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn
import torch.nn.functional as F


ROOT = Path("@WORKSPACE@")
H5AD = (
    ROOT
    / "SIMVI_reproducibility/datasets/whole_brain_merfish/"
    "MERFISH_animal2_subset_fig25_35_37_sif_full.h5ad"
)
OUT = ROOT / "results/wholebrain_fine_ccf_20260824/graphst"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values],
        dtype=object,
    )


def read_cat(group: h5py.Group, key: str) -> np.ndarray:
    obj = group[key]
    if isinstance(obj, h5py.Group) and {"categories", "codes"}.issubset(obj.keys()):
        categories = decode(np.asarray(obj["categories"]))
        codes = np.asarray(obj["codes"], dtype=np.int64)
        out = np.full(codes.size, "nan", dtype=object)
        valid = codes >= 0
        out[valid] = categories[codes[valid]]
        return out
    return decode(np.asarray(obj))


def read_csr(group: h5py.Group) -> sp.csr_matrix:
    shape = tuple(int(x) for x in group.attrs["shape"])
    return sp.csr_matrix(
        (
            np.asarray(group["data"], dtype=np.float32),
            np.asarray(group["indices"], dtype=np.int32),
            np.asarray(group["indptr"], dtype=np.int64),
        ),
        shape=shape,
    )


def load_data() -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(H5AD, "r") as handle:
        obs_names = decode(np.asarray(handle["obs"]["_index"]))
        sections = read_cat(handle["obs"], "brain_section_label")
        var_names = decode(np.asarray(handle["var"]["_index"]))
        coords = np.asarray(handle["obsm"]["spatial"], dtype=np.float32)
        counts = read_csr(handle["layers"]["counts"])
    if counts.shape != (122_564, 1_120):
        raise ValueError(f"Unexpected whole-brain matrix shape: {counts.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite coordinates")
    if np.unique(sections).size != 3:
        raise ValueError(f"Expected three sections, found {np.unique(sections)}")
    return counts, coords, obs_names, sections, var_names


def preprocess_features(
    counts: sp.csr_matrix, obs_names: np.ndarray, var_names: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    adata = sc.AnnData(
        X=counts,
        obs=pd.DataFrame(index=pd.Index(obs_names.astype(str), name="obs_name")),
        var=pd.DataFrame(index=pd.Index(var_names.astype(str), name="gene")),
    )
    # Exact preprocessing of the repository's historical whole-brain runner.
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=1000)
    keep = adata.var["highly_variable"].to_numpy(bool)
    x = adata[:, keep].X
    if sp.issparse(x):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32, order="C")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite GraphST input features")
    return x, var_names[keep]


def scipy_to_torch_sparse(matrix: sp.spmatrix, device: torch.device) -> torch.Tensor:
    coo = matrix.tocoo().astype(np.float32)
    indices = torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
    values = torch.as_tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, coo.shape, device=device).coalesce()


def build_graph(
    coords: np.ndarray, sections: np.ndarray, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    n = coords.shape[0]
    all_rows: list[np.ndarray] = []
    all_cols: list[np.ndarray] = []
    third_distances: list[np.ndarray] = []
    section_rows: list[dict] = []
    for section in sorted(np.unique(sections)):
        idx = np.flatnonzero(sections == section)
        model = NearestNeighbors(n_neighbors=k + 1, n_jobs=8).fit(coords[idx])
        distances, neighbours = model.kneighbors(coords[idx], return_distance=True)
        rows = np.repeat(idx, k)
        cols = idx[neighbours[:, 1:].reshape(-1)]
        all_rows.append(rows.astype(np.int32))
        all_cols.append(cols.astype(np.int32))
        third_distances.append(distances[:, -1])
        section_rows.append(
            {
                "section": str(section),
                "n_cells": int(idx.size),
                "median_kth_neighbour_distance": float(np.median(distances[:, -1])),
            }
        )
    rows = np.concatenate(all_rows)
    cols = np.concatenate(all_cols)
    directed = sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n, n)
    )
    directed.eliminate_zeros()

    # AvgReadout mask: directed KNN plus self, row-normalised.
    readout = directed + sp.eye(n, dtype=np.float32, format="csr")
    readout = sp.diags(1.0 / np.asarray(readout.sum(axis=1)).ravel()) @ readout

    # GraphST convolution: binary symmetrisation, self-loop, D^-1/2 A D^-1/2.
    adjacency = directed.maximum(directed.T)
    adjacency = adjacency + sp.eye(n, dtype=np.float32, format="csr")
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(degree, dtype=np.float32)
    positive = degree > 0
    inv_sqrt[positive] = degree[positive] ** -0.5
    adjacency = sp.diags(inv_sqrt) @ adjacency @ sp.diags(inv_sqrt)

    audit = {
        "n_cells": int(n),
        "k_directed": int(k),
        "directed_edges": int(directed.nnz),
        "symmetric_edges_including_self": int(adjacency.nnz),
        "cross_section_directed_edges": int(np.sum(sections[rows] != sections[cols])),
        "median_kth_neighbour_distance": float(np.median(np.concatenate(third_distances))),
        "readout_row_sum_min": float(np.asarray(readout.sum(axis=1)).min()),
        "readout_row_sum_max": float(np.asarray(readout.sum(axis=1)).max()),
        "sections": section_rows,
    }
    return scipy_to_torch_sparse(adjacency, device), scipy_to_torch_sparse(readout, device), audit


class Discriminator(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.bilinear = nn.Bilinear(hidden, hidden, 1)
        nn.init.xavier_uniform_(self.bilinear.weight)
        nn.init.zeros_(self.bilinear.bias)

    def forward(
        self, summary: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor
    ) -> torch.Tensor:
        expanded = summary.expand_as(positive)
        return torch.cat(
            [self.bilinear(positive, expanded), self.bilinear(negative, expanded)], dim=1
        )


class SparseGraphST(nn.Module):
    def __init__(self, n_features: int, hidden: int, readout: torch.Tensor):
        super().__init__()
        self.weight1 = nn.Parameter(torch.empty(n_features, hidden))
        self.weight2 = nn.Parameter(torch.empty(hidden, n_features))
        nn.init.xavier_uniform_(self.weight1)
        nn.init.xavier_uniform_(self.weight2)
        self.discriminator = Discriminator(hidden)
        self.readout = readout

    def encode(
        self, features: torch.Tensor, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = torch.sparse.mm(adjacency, features @ self.weight1)
        reconstructed = torch.sparse.mm(adjacency, hidden @ self.weight2)
        return hidden, reconstructed

    def summary(self, embedding: torch.Tensor) -> torch.Tensor:
        local_mean = torch.sparse.mm(self.readout, embedding)
        return torch.sigmoid(F.normalize(local_mean, p=2, dim=1))

    def forward(
        self, features: torch.Tensor, augmented: torch.Tensor, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden, reconstructed = self.encode(features, adjacency)
        hidden_aug, _ = self.encode(augmented, adjacency)
        embedding = F.relu(hidden)
        embedding_aug = F.relu(hidden_aug)
        logits = self.discriminator(self.summary(embedding), embedding, embedding_aug)
        logits_aug = self.discriminator(
            self.summary(embedding_aug), embedding_aug, embedding
        )
        return hidden, reconstructed, logits, logits_aug


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def train_one(
    features_np: np.ndarray,
    adjacency: torch.Tensor,
    readout: torch.Tensor,
    seed: int,
    epochs: int,
    device: torch.device,
) -> dict:
    set_seed(seed)
    features = torch.as_tensor(features_np, dtype=torch.float32, device=device)
    labels = torch.cat(
        [
            torch.ones(features.shape[0], 1, device=device),
            torch.zeros(features.shape[0], 1, device=device),
        ],
        dim=1,
    )
    model = SparseGraphST(features.shape[1], hidden=64, readout=readout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss()
    loss_rows: list[dict] = []
    start = time.time()
    model.train()
    for epoch in range(epochs):
        permutation = torch.randperm(features.shape[0], device=device)
        augmented = features[permutation]
        hidden, reconstructed, logits, logits_aug = model(features, augmented, adjacency)
        feature_loss = F.mse_loss(features, reconstructed)
        contrastive_loss = bce(logits, labels) + bce(logits_aug, labels)
        loss = 10.0 * feature_loss + contrastive_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            row = {
                "seed": seed,
                "epoch": epoch + 1,
                "loss": float(loss.detach().cpu()),
                "feature_loss": float(feature_loss.detach().cpu()),
                "contrastive_loss": float(contrastive_loss.detach().cpu()),
            }
            loss_rows.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    with torch.no_grad():
        hidden, reconstructed = model.encode(features, adjacency)
        official = F.normalize(reconstructed, p=2, dim=1)
        hidden_np = hidden.detach().cpu().numpy().astype(np.float32)
        official_np = official.detach().cpu().numpy().astype(np.float32)

    hidden_path = OUT / f"graphst_wholebrain_hidden64_seed{seed}.npy"
    official_path = OUT / f"graphst_wholebrain_emb_seed{seed}.npy"
    loss_path = OUT / f"graphst_wholebrain_loss_seed{seed}.csv"
    np.save(hidden_path, hidden_np)
    np.save(official_path, official_np)
    pd.DataFrame(loss_rows).to_csv(loss_path, index=False)
    return {
        "seed": seed,
        "epochs": epochs,
        "elapsed_seconds": time.time() - start,
        "hidden_file": str(hidden_path),
        "hidden_shape": list(hidden_np.shape),
        "hidden_sha256": sha256(hidden_path),
        "official_embedding_file": str(official_path),
        "official_embedding_shape": list(official_np.shape),
        "official_embedding_sha256": sha256(official_path),
        "loss_file": str(loss_path),
        "loss_sha256": sha256(loss_path),
        "final_loss": loss_rows[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--knn", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("The full whole-brain GraphST run requires CUDA")
    device = torch.device("cuda")
    print(f"device={torch.cuda.get_device_name(0)}", flush=True)
    counts, coords, obs_names, sections, var_names = load_data()
    print(f"loaded counts={counts.shape}, nnz={counts.nnz:,}", flush=True)
    features, feature_names = preprocess_features(counts, obs_names, var_names)
    print(f"preprocessed features={features.shape}", flush=True)
    adjacency, readout, graph_audit = build_graph(coords, sections, args.knn, device)
    print(json.dumps(graph_audit, indent=2), flush=True)

    metadata_path = OUT / "graphst_wholebrain_row_metadata.npz"
    np.savez_compressed(
        metadata_path,
        obs_name=obs_names,
        section=sections,
        x=coords[:, 0],
        y=coords[:, 1],
        feature_name=feature_names,
    )

    runs = []
    for seed in args.seeds:
        official = OUT / f"graphst_wholebrain_emb_seed{seed}.npy"
        hidden = OUT / f"graphst_wholebrain_hidden64_seed{seed}.npy"
        if official.exists() and hidden.exists():
            print(f"seed {seed}: existing complete arrays found; refusing to overwrite", flush=True)
            continue
        runs.append(train_one(features, adjacency, readout, seed, args.epochs, device))
        torch.cuda.empty_cache()

    prior_runs: list[dict] = []
    manifest_path = OUT / "graphst_wholebrain_manifest.json"
    if manifest_path.exists():
        prior_runs = json.loads(manifest_path.read_text(encoding="utf-8")).get("runs", [])
    by_seed = {int(row["seed"]): row for row in prior_runs + runs}
    manifest = {
        "method": "GraphST 1.1.1 objective with sparse-equivalent adjacency/readout implementation",
        "source_runner": str(Path(__file__).resolve()),
        "source_runner_sha256": sha256(Path(__file__).resolve()),
        "input_h5ad": str(H5AD),
        "input_h5ad_sha256": sha256(H5AD),
        "n_cells": int(features.shape[0]),
        "n_features": int(features.shape[1]),
        "preprocessing": "counts; scanpy normalize_total(default target), log1p, highly_variable_genes(n_top=1000)",
        "datatype": "Slide",
        "graph": graph_audit,
        "model": {
            "hidden_dim": 64,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "alpha_feature": 10.0,
            "beta_contrastive": 1.0,
            "epochs": args.epochs,
        },
        "row_metadata_file": str(metadata_path),
        "row_metadata_sha256": sha256(metadata_path),
        "runs": [by_seed[k] for k in sorted(by_seed)],
        "labels_used_during_training": [],
        "scientific_scope": "unsupervised three-section representation; Allen labels unused during training",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
