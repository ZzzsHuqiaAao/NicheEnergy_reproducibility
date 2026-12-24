"""Build STG MERFISH from Dryad 10.5061/dryad.x3ffbg7mw using SIMVI layer thresholds."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from model.benchmarking.data.inputs import check_source


def cortical_layers(x, y, rep):
    if rep == 1:
        r = np.sqrt((x + 3500) ** 2 + (y - 2000) ** 2)
        masks = [r > 7900, r > 7000, r > 5600, r > 4700, r > 3500]
    elif rep == 2:
        a = 5000 - ((x + 3500) + 0.4 * (y - 2000))
        b = 5000 - ((x + 3500) + 0.3 * (y - 2000))
        masks = [a > 5600, a > 5200, b > 3400, b > 3000, a > 1800]
    else:
        masks = [y > 4400, y > 4000, y > 2500]
    names = ["N1", "N2", "N3", "N4", "N5"]
    return pd.Categorical(np.select(masks, names[-len(masks):], default="N6"))


def read_section(directory, rep):
    def read_csv(kind):
        path = directory / f"H20.30.001.STG.4000.expand.rep{rep}.{kind}.csv"
        return pd.read_csv(check_source(path))

    genes = read_csv("genes")["name"].astype(str).tolist()
    obs = read_csv("features")
    obs.index = obs["name"].astype(str).rename(None)
    matrix = read_csv("matrix")
    # Dryad stores one-based gene rows and cell columns.
    counts = csr_matrix(
        (matrix["val"].to_numpy(np.float32), (matrix["col"] - 1, matrix["row"] - 1)),
        shape=(len(obs), len(genes)),
    )
    data = ad.AnnData(X=counts, obs=obs)
    data.var_names = genes
    data.var_names_make_unique()
    data.obsm["spatial"] = obs[["adjusted.x", "adjusted.y"]].to_numpy(float)
    for key in ("cluster_L1", "cluster_L2", "cluster_L3"):
        data.obs[key] = data.obs[key].astype(str)
    data.obs["batch"] = f"H20.30.001.STG.4000.rep{rep}"
    data.obs["niche"] = cortical_layers(*data.obsm["spatial"].T, rep)
    data.strings_to_categoricals()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    data = ad.concat([read_section(args.input_dir, rep) for rep in (1, 2, 3)])
    data.obs_names_make_unique()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_dir / "stg_concat.h5ad")


if __name__ == "__main__":
    main()
