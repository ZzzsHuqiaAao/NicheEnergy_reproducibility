import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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
    # 2. Preprocess for GraphST
    # ----------------------------------
    # Use raw counts as input
    adata.X = adata.layers["counts"]
    del adata.layers["counts"]
    gc.collect()

    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=1000)

    print("number of HVGs:", int(adata.var["highly_variable"].sum()))
    
    adata = adata[:, adata.var["highly_variable"]].copy()
    gc.collect()
    
    print("after HVG subset:", adata)

    # ----------------------------------
    # 3. Output directory
    # ----------------------------------
    emb_dir = Path(
        "@WORKSPACE@/SIMVI_reproducibility/Benchmarking_results/whole_brain/fig25_35_37/embeddings"
    )
    emb_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------
    # 4. Run GraphST
    # ----------------------------------
    from GraphST.GraphST import GraphST

    for i in range(1):
        print(f"\n===== GraphST seed {i} =====")

        try:
            model = GraphST(
                adata,
                device="cuda",
                random_seed=i,
                datatype="Slide",
            )
            adata_out = model.train()
            adata.obsm[f"GraphST{i}"] = adata_out.obsm["emb"]

            np.save(
                emb_dir / f"GraphST{i}.npy",
                adata.obsm[f"GraphST{i}"]
            )
            print(f"Saved GraphST{i}.npy")

            del model, adata_out

        except Exception as e:
            print(f"[GraphST seed {i}] failed with error: {e}")

        gc.collect()
        torch.cuda.empty_cache()

    print("All done.")


if __name__ == "__main__":
    main()