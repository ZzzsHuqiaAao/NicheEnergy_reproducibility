"""Prepare CRC CODEX cells with named neighborhoods from all 140 tissue cores."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from model.benchmarking.data.inputs import check_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    path = check_source(args.input_dir / "CRC_clusters_neighborhoods_markers.csv")
    df = pd.read_csv(path)
    niche = df["neighborhood name"].str.strip().str.lower()
    df = df[niche.notna() & ~niche.isin(["", "nan", "na", "none"])]
    markers = [c for c in df if ":Cyc_" in c and not c.startswith(("HOECHST1:", "DRAQ5:"))]
    intensity = df[markers].to_numpy(dtype=np.float32)
    intensity[~np.isfinite(intensity)] = 0
    var = pd.DataFrame({"marker": [c.split(":")[0] for c in markers]}, index=markers)

    labels = {"CellID": "cell_id", "ClusterName": "cell_type", "neighborhood name": "niche",
              "neighborhood number final": "niche_id", "patients": "batch"}
    obs = df[list(labels)].rename(columns=labels).astype(str)
    metadata = ["ClusterID", "EventID", "File Name", "Region", "TMA_AB", "TMA_12",
                "groups", "patients", "spots", "neighborhood10", "ClusterSize",
                "size:size", "Profile_Homogeneity:Fiter1"]
    obs[metadata] = df[metadata].astype(str)
    obs[["x", "y"]] = df[["X:X", "Y:Y"]].astype(float)
    obs["patient"] = obs["patients"]
    obs["spot"] = obs["spots"]
    obs["patient_spot"] = obs["patient"] + "_" + obs["spot"]
    obs["graph_batch"] = obs["patient_spot"]
    obs.index = "cell_" + df.index.astype(str)
    for key in ("batch", "graph_batch", "patient", "spot", "patient_spot",
                "cell_type", "niche", "niche_id", "groups"):
        obs[key] = obs[key].astype("category")

    data = ad.AnnData(np.arcsinh(intensity / 5), obs=obs, var=var)
    data.layers["raw_intensity"] = intensity
    data.obsm["spatial"] = obs[["x", "y"]].to_numpy(dtype=np.float32)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_dir / "CRC_codex_valid_niche_all_140_cores.h5ad", compression="gzip")


if __name__ == "__main__":
    main()
