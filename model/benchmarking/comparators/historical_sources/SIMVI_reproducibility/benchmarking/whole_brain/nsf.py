import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import sys
sys.path.append("@WORKSPACE@/nsf-paper")
sys.path.append("@WORKSPACE@/SIMVI_reproducibility/benchmarking")

import gc
from pathlib import Path

from nsf_run import nsf_getfactors

import scanpy as sc
import numpy as np
import tensorflow as tf


def main():
    # ----------------------------------
    # 1. Read whole-brain MERFISH subset
    # ----------------------------------
    adata = sc.read_h5ad(
        "@WORKSPACE@/SIMVI_reproducibility/datasets/whole_brain_merfish/MERFISH_animal2_subset_fig25_35_37.h5ad"
    )

    assert "spatial" in adata.obsm, "Missing adata.obsm['spatial']"
    assert adata.obsm["spatial"].shape[1] >= 2, "adata.obsm['spatial'] must have at least 2 columns"
    assert "batch" in adata.obs.columns, "Missing adata.obs['batch']"
    assert "cell_type" in adata.obs.columns, "Missing adata.obs['cell_type']"
    assert "niche" in adata.obs.columns, "Missing adata.obs['niche']"
    assert "counts" in adata.layers, "Missing adata.layers['counts']"

    adata.obs["cell_type"] = adata.obs["cell_type"].astype("category")
    adata.obs["niche"] = adata.obs["niche"].astype("category")
    adata.obs["batch"] = adata.obs["batch"].astype("category")

    print(adata)
    print("obs columns:", list(adata.obs.columns))
    print("obsm keys:", list(adata.obsm.keys()))
    print("layers keys:", list(adata.layers.keys()))
    print("batch counts:")
    print(adata.obs["batch"].value_counts())

    # ----------------------------------
    # 2. Use counts layer as input
    # ----------------------------------
    adata.X = adata.layers["counts"].copy()

    # ----------------------------------
    # 3. Preprocess
    # ----------------------------------
    sc.experimental.pp.recipe_pearson_residuals(
        adata,
        inplace=True,
        batch_key="batch",
        n_comps=49,
    )

    # additionally filtering accelerate the speed
    adata = adata[:, adata.var["highly_variable"]].copy()
    adata = adata[:, np.argsort(adata.var["highly_variable_rank"])].copy()

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)

    print("after HVG filtering:", adata)
    print("number of HVGs:", adata.n_vars)

    # ----------------------------------
    # 4. Output directory
    # ----------------------------------
    emb_dir = Path(
        "@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/whole_brain/fig25_35_37/embeddings"
    )
    emb_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # 5. Run NSF
    # ----------------------------------
    success_seeds = []
    failed_seeds = []

    for i in range(5):
        print(f"\n===== NSF seed {i} =====")
        tf.random.set_seed(i)

        try:
            z_emb, s_emb = nsf_getfactors(
                adata,
                num_epochs=200,
                lik="gau",
                inducing_pts=50
            )

            adata.obsm[f"nsf_z{i}"] = z_emb
            adata.obsm[f"nsf_s{i}"] = s_emb

            np.save(emb_dir / f"nsf_z{i}.npy", z_emb)
            np.save(emb_dir / f"nsf_s{i}.npy", s_emb)

            success_seeds.append(i)
            print(f"seed {i} finished and saved.")

            del z_emb, s_emb

        except Exception as e:
            failed_seeds.append(i)
            print(f"seed {i} failed and was skipped.")
            print(repr(e))

        gc.collect()

    print("success_seeds =", success_seeds)
    print("failed_seeds =", failed_seeds)
    print("All done.")


if __name__ == "__main__":
    main()