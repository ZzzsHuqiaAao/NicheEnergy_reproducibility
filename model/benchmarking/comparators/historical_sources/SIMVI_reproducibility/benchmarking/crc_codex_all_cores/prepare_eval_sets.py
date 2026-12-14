from __future__ import annotations

import time

import numpy as np
import scanpy as sc

from common import DATA_H5AD, MANIFEST_DIR, atomic_json, sha256_array


def main() -> None:
    adata = sc.read_h5ad(DATA_H5AD, backed="r")
    groups = adata.obs["graph_batch"].astype(str).to_numpy()

    rng = np.random.RandomState(20260914)
    primary_parts = []
    per_core = {}
    for group in sorted(set(groups)):
        available = np.flatnonzero(groups == group)
        chosen = available if len(available) <= 200 else np.sort(rng.choice(available, 200, replace=False))
        primary_parts.append(chosen)
        per_core[group] = {"available": int(len(available)), "selected": int(len(chosen))}
    primary = np.sort(np.concatenate(primary_parts)).astype(np.int64)

    rng = np.random.RandomState(20260603)
    sensitivity = np.sort(rng.choice(adata.n_obs, size=20000, replace=False)).astype(np.int64)

    paths = {
        "core_balanced_cap200": MANIFEST_DIR / "eval_idx_core_balanced_cap200_seed20260914.npy",
        "cell_weighted_20k": MANIFEST_DIR / "eval_idx_cell_weighted_20k_seed20260603.npy",
    }
    np.save(paths["core_balanced_cap200"], primary)
    np.save(paths["cell_weighted_20k"], sensitivity)
    manifest = {
        "status": "complete",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "primary": {
            "name": "core_balanced_cap200",
            "seed": 20260914,
            "path": str(paths["core_balanced_cap200"]),
            "n_cells": int(len(primary)),
            "n_cores": int(len(set(groups[primary]))),
            "n_patients": int(adata.obs.iloc[primary]["batch"].nunique()),
            "n_cell_types": int(adata.obs.iloc[primary]["cell_type"].nunique()),
            "n_niches": int(adata.obs.iloc[primary]["niche"].nunique()),
            "index_sha256": sha256_array(primary),
            "obs_names_sha256": sha256_array(np.asarray(adata.obs_names[primary].astype(str), dtype="U")),
            "per_core": per_core,
        },
        "sensitivity": {
            "name": "cell_weighted_20k",
            "seed": 20260603,
            "path": str(paths["cell_weighted_20k"]),
            "n_cells": int(len(sensitivity)),
            "n_cores": int(len(set(groups[sensitivity]))),
            "n_patients": int(adata.obs.iloc[sensitivity]["batch"].nunique()),
            "n_cell_types": int(adata.obs.iloc[sensitivity]["cell_type"].nunique()),
            "n_niches": int(adata.obs.iloc[sensitivity]["niche"].nunique()),
            "index_sha256": sha256_array(sensitivity),
            "obs_names_sha256": sha256_array(np.asarray(adata.obs_names[sensitivity].astype(str), dtype="U")),
        },
    }
    atomic_json(MANIFEST_DIR / "evaluation_sets_manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()

