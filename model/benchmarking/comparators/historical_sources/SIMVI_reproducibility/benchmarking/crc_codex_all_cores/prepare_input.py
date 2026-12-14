from __future__ import annotations

import json
import time

import anndata as ad
import numpy as np
import pandas as pd

from common import (
    DATA_H5AD,
    MANIFEST_DIR,
    OLD_H5AD,
    RAW_H5AD,
    atomic_json,
    sha256_array,
    sha256_file,
)


SELECTED = ["18_36_A", "4_8_B", "9_17_B"]


def main() -> None:
    started = time.perf_counter()
    source = ad.read_h5ad(RAW_H5AD)
    source.obs["patient"] = source.obs["patients"].astype(str)
    source.obs["spot"] = source.obs["spots"].astype(str)
    source.obs["patient_spot"] = source.obs["patient"] + "_" + source.obs["spot"]
    source.obs["graph_batch"] = source.obs["patient_spot"]
    if not np.array_equal(source.obs["batch"].astype(str), source.obs["patient"]):
        raise RuntimeError("source batch is not identical to patient")
    niche_text = source.obs["niche"].astype(str).str.strip().str.lower()
    valid = source.obs["niche"].notna() & ~niche_text.isin({"", "nan", "na", "none"})
    data = source[valid].copy()
    for column in (
        "batch",
        "graph_batch",
        "patient",
        "spot",
        "patient_spot",
        "cell_type",
        "niche",
        "niche_id",
        "groups",
    ):
        data.obs[column] = data.obs[column].astype(str).astype("category")

    assert data.shape == (253819, 56), data.shape
    assert data.obs["patient"].nunique() == 35
    assert data.obs["graph_batch"].nunique() == 140
    assert data.obs["niche"].nunique() == 9
    assert "nan" not in set(data.obs["niche"].astype(str).str.lower())
    assert np.array_equal(np.asarray(data.obsm["spatial"]), data.obs[["x", "y"]].to_numpy())

    core_table = (
        source.obs.assign(valid_niche=valid.to_numpy())
        .groupby(["patient_spot", "patient", "spot", "groups"], observed=True)
        .agg(n_cells=("valid_niche", "size"), n_valid_niche=("valid_niche", "sum"))
        .reset_index()
        .sort_values(["n_valid_niche", "patient_spot"], ascending=[False, True])
        .reset_index(drop=True)
    )
    core_table["valid_cell_count_rank"] = np.arange(1, len(core_table) + 1)
    core_table["historical_selected"] = core_table["patient_spot"].isin(SELECTED)
    core_table.to_csv(MANIFEST_DIR / "all_core_inventory.csv", index=False)

    # The historical selected file must be an exact row/value subset, allowing
    # its three-core concatenation order to differ from source order.
    old = ad.read_h5ad(OLD_H5AD)
    selected = data[data.obs["patient_spot"].astype(str).isin(SELECTED)].copy()
    old_names = pd.Index(old.obs_names.astype(str))
    selected_names = pd.Index(selected.obs_names.astype(str))
    same_name_set = len(old_names) == len(selected_names) and set(old_names) == set(selected_names)
    values_match = False
    if same_name_set:
        selected = selected[old_names].copy()
        values_match = np.allclose(np.asarray(selected.X), np.asarray(old.X), equal_nan=True)
    if not (same_name_set and values_match):
        raise RuntimeError("historical selected h5ad is not an exact source subset")

    data.write_h5ad(DATA_H5AD, compression="gzip")
    obs_hash = sha256_array(np.asarray(data.obs_names.astype(str), dtype="U"))
    xy_hash = sha256_array(np.asarray(data.obsm["spatial"], dtype=np.float32))
    manifest = {
        "status": "complete",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": str(RAW_H5AD),
            "sha256": sha256_file(RAW_H5AD),
            "shape": list(source.shape),
        },
        "output": {
            "path": str(DATA_H5AD),
            "sha256": sha256_file(DATA_H5AD),
            "shape": list(data.shape),
            "obs_names_array_sha256": obs_hash,
            "spatial_array_sha256": xy_hash,
        },
        "filter": "named niche only, matching the historical preprocessing order",
        "n_removed_unnamed_niche": int((~valid).sum()),
        "n_patients": int(data.obs["patient"].nunique()),
        "n_cores": int(data.obs["graph_batch"].nunique()),
        "n_named_niches": int(data.obs["niche"].nunique()),
        "n_cell_types": int(data.obs["cell_type"].nunique()),
        "groups": data.obs.groupby("groups", observed=True).agg(
            cells=("patient", "size"), patients=("patient", "nunique"), cores=("graph_batch", "nunique")
        ).to_dict(orient="index"),
        "historical_selection": {
            "cores": SELECTED,
            "exact_source_subset": True,
            "table_rows": core_table.loc[
                core_table["historical_selected"],
                ["patient_spot", "groups", "n_cells", "n_valid_niche", "valid_cell_count_rank"],
            ].to_dict(orient="records"),
            "selection_provenance": "explicit hard-coded list; no auditable random draw or seed",
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(MANIFEST_DIR / "input_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

