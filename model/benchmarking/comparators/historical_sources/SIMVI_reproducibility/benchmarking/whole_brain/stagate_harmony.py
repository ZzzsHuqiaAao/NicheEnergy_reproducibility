import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import gc
from pathlib import Path

import scanpy as sc
import numpy as np
import torch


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
    # 2. Use counts as input and preprocess
    # ----------------------------------
    adata.X = adata.layers["counts"].copy()

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)

    # ----------------------------------
    # 3. Output directory
    # ----------------------------------
    emb_dir = Path(
        "@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/whole_brain/fig25_35_37/embeddings"
    )
    emb_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # 4. STAGATE
    # ----------------------------------
    import STAGATE_pyG

    STAGATE_pyG.Cal_Spatial_Net(adata, k_cutoff=10, model="KNN")

    for i in range(5):
        print(f"\n===== STAGATE seed {i} =====")
        try:
            adata = STAGATE_pyG.train_STAGATE(
                adata,
                key_added=f"STAGATE_{i}",
                random_seed=i
            )

            np.save(
                emb_dir / f"STAGATE{i}.npy",
                adata.obsm[f"STAGATE_{i}"]
            )
            print(f"Saved STAGATE{i}.npy")

        except Exception as e:
            print(f"[STAGATE seed {i}] failed with error: {e}")

        gc.collect()
        torch.cuda.empty_cache()

    # ----------------------------------
    # 5. Harmony on STAGATE embeddings
    # ----------------------------------
    import harmonypy as hm

    meta_data = adata.obs
    vars_use = ["batch"]

    for i in range(5):
        key_in = f"STAGATE_{i}"
        key_out = f"STAGATE_harmony_{i}"

        if key_in not in adata.obsm:
            print(f"Skip {key_out}: missing {key_in}")
            continue

        print(f"\n===== STAGATE Harmony seed {i} =====")
        try:
            data_mat = adata.obsm[key_in]
            ho = hm.run_harmony(data_mat, meta_data, vars_use, random_state=i)
            adata.obsm[key_out] = ho.Z_corr

            np.save(
                emb_dir / f"STAGATE_harmony{i}.npy",
                adata.obsm[key_out]
            )
            print(f"Saved STAGATE_harmony{i}.npy")

        except Exception as e:
            print(f"[STAGATE Harmony seed {i}] failed with error: {e}")

        gc.collect()
        torch.cuda.empty_cache()

    # ----------------------------------
    # 6. Harmony on PCA embeddings
    # ----------------------------------
    sc.pp.pca(adata)

    for i in range(5):
        print(f"\n===== PCA Harmony seed {i} =====")
        try:
            data_mat = adata.obsm["X_pca"]
            ho = hm.run_harmony(data_mat, meta_data, vars_use, random_state=i)
            adata.obsm[f"harmony_{i}"] = ho.Z_corr

            np.save(
                emb_dir / f"harmony{i}.npy",
                adata.obsm[f"harmony_{i}"]
            )
            print(f"Saved harmony{i}.npy")

        except Exception as e:
            print(f"[PCA Harmony seed {i}] failed with error: {e}")

        gc.collect()
        torch.cuda.empty_cache()

    print("All done.")


if __name__ == "__main__":
    main()