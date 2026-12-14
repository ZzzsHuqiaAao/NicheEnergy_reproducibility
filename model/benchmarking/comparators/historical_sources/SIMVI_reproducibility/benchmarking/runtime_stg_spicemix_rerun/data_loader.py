"""Canonical input loader shared by all five-dataset runtime runners."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from benchmark_definitions import dataset_spec


def index_sha256(index: Any) -> str:
    """Match the array hash convention used by the frozen benchmark receipts."""
    value = np.asarray(index.astype(str), dtype=str)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def _categorical(adata: Any, columns: tuple[str, ...]) -> None:
    for column in columns:
        if column in adata.obs:
            adata.obs[column] = adata.obs[column].astype(str).astype("category")


def load_dataset(dataset: str) -> Any:
    """Load exactly the cells/features used in the frozen final benchmark.

    The returned object is in a method-neutral state.  Runners choose the
    registered layer and apply only their own frozen preprocessing afterward.
    """
    import scanpy as sc
    from scipy.sparse import issparse

    spec = dataset_spec(dataset)
    if dataset == "MTG":
        parts = []
        for index, path in enumerate(spec["inputs"], start=1):
            part = sc.read_h5ad(path)
            part.obs["batch"] = f"rep{index}"
            parts.append(part)
        # Preserve the exact unified_grid.py row construction.  In particular,
        # do not pass index_unique here: that changes the frozen obs identity.
        adata = sc.concat(parts)
        adata.obs_names_make_unique()
    else:
        adata = sc.read_h5ad(spec["inputs"][0])

    if dataset == "CosMx":
        if adata.raw is None:
            raise ValueError("CosMx frozen loader requires adata.raw counts")
        raw = adata.raw.to_adata()[:, adata.var_names].copy()
        adata.X = raw.X
        adata = adata[:, np.asarray(adata.var["highly_variable"], dtype=bool)].copy()
        if issparse(adata.X):
            adata.X = adata.X.toarray()
        adata.X = np.asarray(adata.X, dtype=np.float32)
        adata.obs["batch"] = "lymph_node"
    elif dataset == "CRC":
        adata.obs["patient_spot"] = (
            adata.obs["patients"].astype(str) + "_" + adata.obs["spots"].astype(str)
        )

    _categorical(
        adata,
        ("batch", "patient_spot", "cell_type", "cluster_L1", "niche"),
    )
    expected = tuple(spec["expected_shape"])
    if adata.shape != expected:
        raise ValueError(f"{dataset}: loader produced {adata.shape}, expected {expected}")
    obs_hash = index_sha256(adata.obs_names)
    var_hash = index_sha256(adata.var_names)
    if obs_hash != spec["obs_names_sha256"]:
        raise ValueError(f"{dataset}: frozen row identity changed ({obs_hash})")
    if var_hash != spec["var_names_sha256"]:
        raise ValueError(f"{dataset}: frozen feature identity changed ({var_hash})")
    if "spatial" not in adata.obsm or adata.obsm["spatial"].shape[1] < 2:
        raise ValueError(f"{dataset}: missing two-dimensional obsm['spatial']")
    for key in (spec["batch_key"], spec["graph_batch_key"]):
        if key not in adata.obs:
            raise ValueError(f"{dataset}: missing obs[{key!r}]")
    if spec["count_layer"] is not None and spec["count_layer"] not in adata.layers:
        raise ValueError(f"{dataset}: missing layer {spec['count_layer']!r}")
    return adata


def count_source(adata: Any, dataset: str) -> Any:
    """Return the frozen count matrix without mutating ``adata``."""
    layer = dataset_spec(dataset)["count_layer"]
    return adata.layers[layer] if layer else adata.X


def describe_loaded(adata: Any, dataset: str) -> dict[str, Any]:
    spec = dataset_spec(dataset)
    return {
        "dataset": dataset,
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "batch_key": spec["batch_key"],
        "batch_levels": int(adata.obs[spec["batch_key"]].nunique()),
        "graph_batch_key": spec["graph_batch_key"],
        "graph_batch_levels": int(adata.obs[spec["graph_batch_key"]].nunique()),
        "count_layer": spec["count_layer"],
        "spatial_shape": list(adata.obsm["spatial"].shape),
        "obs_names_sha256": index_sha256(adata.obs_names),
        "var_names_sha256": index_sha256(adata.var_names),
    }
